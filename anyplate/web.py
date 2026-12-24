"""A window you drag files onto, for people who do not use a terminal.

`anyplate app` starts a small server on this computer and opens a page in the
browser. Drag the file the instrument gave you onto it, drag the plate map
next to it, press Analyse, and the report appears.

Nothing is uploaded. The server listens only on this machine, the files are
read from where they already are, and the whole thing stops when you close
the terminal window. It is a local program that happens to use a browser for
its buttons, not a website.
"""

from __future__ import annotations

import html
import json
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import __version__
from .fit import fit_dose_response, normalise
from .layout import apply_layout, read_layout
from .qc import check_all
from .read import PlateReadError, read_plate
from .report import write_report
from .synergy import score_all

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>anyplate</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
 :root{--paper:#FBF9F5;--ink:#24211D;--muted:#7A736A;--line:#E3DDD3;
       --terra:#8A4F33;--green:#4E6B5F;--amber:#B07C2A;--red:#A8453A}
 *{box-sizing:border-box}
 body{background:var(--paper);color:var(--ink);margin:0;
      font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
 main{max-width:860px;margin:0 auto;padding:48px 24px 80px}
 h1{font-size:30px;margin:0 0 4px} .sub{color:var(--muted);margin:0 0 36px}
 .drops{display:grid;grid-template-columns:1fr 1fr;gap:18px}
 @media(max-width:700px){.drops{grid-template-columns:1fr}}
 .drop{border:2px dashed var(--line);border-radius:14px;padding:28px 20px;text-align:center;
       background:#fff;cursor:pointer;transition:.15s}
 .drop:hover{border-color:var(--terra)}
 .drop.over{border-color:var(--terra);background:#FBF2EC}
 .drop.has{border-style:solid;border-color:var(--green);background:#F2F7F3}
 .drop h2{font-size:16px;margin:0 0 6px} .drop p{color:var(--muted);font-size:13px;margin:0}
 .drop .name{color:var(--green);font-weight:600;font-size:14px;word-break:break-all}
 .opts{margin:26px 0 0;padding:18px 20px;border:1px solid var(--line);border-radius:12px;background:#fff}
 .opts label{display:flex;gap:10px;align-items:flex-start;cursor:pointer;font-size:14px}
 .opts small{color:var(--muted);display:block}
 button{margin-top:22px;width:100%;padding:16px;border:0;border-radius:12px;background:var(--terra);
        color:#fff;font:600 17px/1 inherit;cursor:pointer}
 button:disabled{background:#D6CFC5;cursor:not-allowed}
 #msg{margin-top:20px;padding:16px 18px;border-radius:12px;display:none;font-size:15px}
 #msg.err{display:block;background:#FBEBEA;color:var(--red);border:1px solid #EBD3D1}
 #msg.ok{display:block;background:#EFF4F0;color:var(--green);border:1px solid #D7E3DA}
 #msg.busy{display:block;background:#FFF;color:var(--muted);border:1px solid var(--line)}
 iframe{width:100%;height:78vh;border:1px solid var(--line);border-radius:12px;
        margin-top:26px;background:#fff;display:none}
 .foot{margin-top:40px;color:var(--muted);font-size:13px;border-top:1px solid var(--line);padding-top:16px}
 input[type=file]{display:none}
</style></head><body><main>
<h1>anyplate</h1>
<p class="sub">Drag your files on. Everything stays on this computer.</p>

<div class="drops">
  <div class="drop" id="dataDrop">
    <h2>1. The reading</h2>
    <p id="dataHint">Whatever the plate reader exported.<br>CSV, TXT, TSV or Excel.</p>
    <input type="file" id="dataFile" accept=".csv,.txt,.tsv,.xlsx,.xls,.xlsm">
  </div>
  <div class="drop" id="mapDrop">
    <h2>2. The plate map <span style="color:var(--muted);font-weight:400">(optional)</span></h2>
    <p id="mapHint">What was in each well.<br>Without it, only the checks run.</p>
    <input type="file" id="mapFile" accept=".csv,.txt,.tsv,.xlsx,.xls,.xlsm">
  </div>
</div>

<div class="opts">
  <label><input type="checkbox" id="excl">
    <span>Leave flagged wells out of the curves
      <small>Off by default. Look at the warnings first, then decide.</small></span></label>
</div>

<button id="go" disabled>Analyse</button>
<div id="msg"></div>
<iframe id="out" title="Report"></iframe>

<p class="foot">anyplate VERSION &middot; running on this computer.
Close the Terminal window to stop it.</p>
</main>
<script>
const picked = {data:null, map:null};

function wire(kind, dropId, inputId, hintId){
  const drop = document.getElementById(dropId);
  const input = document.getElementById(inputId);
  const hint = document.getElementById(hintId);
  drop.onclick = () => input.click();
  input.onchange = () => input.files[0] && take(input.files[0]);
  ['dragenter','dragover'].forEach(e => drop.addEventListener(e, ev => {
    ev.preventDefault(); drop.classList.add('over');
  }));
  ['dragleave','drop'].forEach(e => drop.addEventListener(e, ev => {
    ev.preventDefault(); drop.classList.remove('over');
  }));
  drop.addEventListener('drop', ev => {
    const f = ev.dataTransfer.files[0]; if (f) take(f);
  });
  function take(file){
    picked[kind] = file;
    drop.classList.add('has');
    hint.innerHTML = '<span class="name">' + file.name + '</span>';
    document.getElementById('go').disabled = !picked.data;
  }
}
wire('data','dataDrop','dataFile','dataHint');
wire('map','mapDrop','mapFile','mapHint');

document.getElementById('go').onclick = async () => {
  const msg = document.getElementById('msg');
  const out = document.getElementById('out');
  const go = document.getElementById('go');
  go.disabled = true; out.style.display = 'none';
  msg.className = 'busy'; msg.textContent = 'Reading the file and fitting curves...';

  const body = new FormData();
  body.append('data', picked.data);
  if (picked.map) body.append('map', picked.map);
  body.append('exclude', document.getElementById('excl').checked ? '1' : '0');

  try {
    const res = await fetch('/analyse', {method:'POST', body});
    const got = await res.json();
    if (!got.ok) { msg.className='err'; msg.textContent = got.error; }
    else {
      msg.className = 'ok';
      msg.innerHTML = got.summary +
        ' &nbsp;<a href="' + got.report + '" download="anyplate_report.html">Download the report</a>';
      out.src = got.report; out.style.display = 'block';
      out.scrollIntoView({behavior:'smooth', block:'start'});
    }
  } catch (e) {
    msg.className='err'; msg.textContent = 'Something went wrong: ' + e;
  }
  go.disabled = false;
};
</script></body></html>"""


def _part_files(body: bytes, boundary: bytes):
    """Pull the uploaded files out of a multipart form, without extra libraries."""
    fields, files = {}, {}
    for chunk in body.split(b"--" + boundary):
        if b"\r\n\r\n" not in chunk:
            continue
        head, _, payload = chunk.partition(b"\r\n\r\n")
        head_text = head.decode("utf-8", "replace")
        if 'name="' not in head_text:
            continue
        name = head_text.split('name="', 1)[1].split('"', 1)[0]
        payload = payload.rstrip(b"\r\n-")
        if 'filename="' in head_text:
            filename = head_text.split('filename="', 1)[1].split('"', 1)[0]
            if filename:
                files[name] = (filename, payload)
        else:
            fields[name] = payload.decode("utf-8", "replace").strip()
    return fields, files


class Handler(BaseHTTPRequestHandler):
    workspace: Path = Path(tempfile.gettempdir())

    def log_message(self, *args):          # keep the terminal quiet
        pass

    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            page = PAGE.replace("VERSION", html.escape(__version__))
            return self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")

        if path.startswith("/report/"):
            wanted = (self.workspace / path[len("/report/"):]).resolve()
            if self.workspace.resolve() in wanted.parents and wanted.is_file():
                return self._send(200, wanted.read_bytes(), "text/html; charset=utf-8")
        self._send(404, b"Not found", "text/plain")

    def do_POST(self):
        if urlparse(self.path).path != "/analyse":
            return self._send(404, b"Not found", "text/plain")

        kind = self.headers.get("Content-Type", "")
        if "boundary=" not in kind:
            return self._json({"ok": False, "error": "The form did not arrive properly."})
        boundary = kind.split("boundary=", 1)[1].strip('"').encode()
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        fields, files = _part_files(body, boundary)

        if "data" not in files:
            return self._json({"ok": False, "error": "No reading file was given."})

        folder = Path(tempfile.mkdtemp(prefix="anyplate_", dir=self.workspace))
        try:
            answer = self._analyse(folder, files, fields.get("exclude") == "1")
        except PlateReadError as error:
            answer = {"ok": False, "error": str(error)}
        except Exception as error:                              # noqa: BLE001
            answer = {"ok": False,
                      "error": f"{type(error).__name__}: {error}"}
        self._json(answer)

    def _analyse(self, folder: Path, files: dict, exclude: bool) -> dict:
        name, raw = files["data"]
        data_path = folder / Path(name).name
        data_path.write_bytes(raw)

        plate = read_plate(data_path)
        wells = plate.data
        map_path = None
        if "map" in files:
            map_name, map_raw = files["map"]
            map_path = folder / Path(map_name).name
            map_path.write_bytes(map_raw)
            wells = apply_layout(wells, read_layout(map_path))

        checks = check_all(wells)
        fits = None
        if "dose" in wells.columns:
            wells = normalise(wells)
            try:
                fits = fit_dose_response(wells, exclude_outliers=exclude)
            except ValueError:
                fits = None

        synergies = []
        if fits is not None and "effect_percent" in wells.columns:
            try:
                synergies = score_all(wells)
            except Exception:
                synergies = []

        settings = {
            "anyplate version": __version__,
            "data file": name,
            "file read as": plate.layout,
            "plate map": map_path.name if map_path else "none",
            "plate size": plate.plate_size or "not recognised",
            "normalised": "yes, to each plate's own controls" if fits is not None else "no",
            "curve model": "four-parameter logistic",
            "flagged wells excluded from fit": "yes" if exclude else "no",
            "run on": "this computer, offline",
        }
        report = folder / "report.html"
        write_report(report, wells=wells, source=name, checks=checks,
                     fits=fits, settings=settings, synergies=synergies)

        worst = "pass"
        for one in checks:
            if one.verdict == "fail":
                worst = "fail"
                break
            if one.verdict == "warn":
                worst = "warn"
        verdict = {"pass": "All checks passed.",
                   "warn": "Passed with warnings - read them below.",
                   "fail": "A check failed - do not use these numbers."}[worst]
        curves = f" {len(fits)} curve(s) fitted." if fits is not None and len(fits) else ""
        if synergies:
            best = ", ".join(
                f"{one.label}: Bliss {one.score.get('Bliss', float('nan')):+.1f}"
                for one in synergies)
            curves += f" Combination synergy scored ({best})." 

        return {"ok": True,
                "summary": f"{len(wells)} wells read. {verdict}{curves}",
                "report": f"/report/{folder.name}/report.html"}

    def _json(self, payload: dict) -> None:
        self._send(200, json.dumps(payload).encode("utf-8"), "application/json")


def serve(port: int = 8765, open_browser: bool = True) -> None:
    """Start the local page and open it."""
    Handler.workspace = Path(tempfile.mkdtemp(prefix="anyplate_session_"))
    # 127.0.0.1, not 0.0.0.0: reachable from this computer and nowhere else.
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    address = f"http://127.0.0.1:{port}"

    print(f"anyplate {__version__} is running at {address}")
    print("Your files stay on this computer. Nothing is uploaded.")
    print("Press Control-C here to stop it.\n")

    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(address)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
