"""The anyplate app: a local page with projects that stay put.

Runs on this computer only. Nothing is uploaded, and every project is an
ordinary folder you can open in Finder or Explorer.
"""

from __future__ import annotations

import html
import io
import json
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

import pandas as pd

from . import __version__
from .design import (DesignError, build_design, understand,
                     write_destination_design, write_plate_map)
from .fit import compare_readouts, fit_dose_response, normalise
from .layout import apply_layout, read_layout
from .practice import suggest_source_plate, write_practice_reading
from .projects import SECTIONS, Project, ProjectError, Workspace
from .qc import check_all
from .read import PlateReadError, read_plate
from .report import write_report
from .synergy import score_all, sensitivity_table
from .transfer import (TransferError, plan_transfers,
                       read_destination_design, read_source_plate)

STYLE = """
 :root{--paper:#FBF9F5;--ink:#1F2421;--muted:#6E736D;--line:#E4E0D7;
       --accent:#2F5D50;--warm:#8A4F33;--ok:#2F5D50;--warn:#9A6B1E}
 *{box-sizing:border-box}
 body{margin:0;background:var(--paper);color:var(--ink);
   font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
 a{color:var(--accent)}
 .bar{border-bottom:1px solid var(--line);background:#fff}
 .bar .in{max-width:1000px;margin:0 auto;padding:14px 24px;display:flex;
   align-items:center;gap:14px;flex-wrap:wrap}
 .bar strong{font-size:17px}
 .bar .crumb{color:var(--muted)}
 .wrap{max-width:1000px;margin:0 auto;padding:26px 24px 70px}
 h1{font-size:25px;margin:0 0 4px} h2{font-size:17px;margin:30px 0 10px;
   border-bottom:1px solid var(--line);padding-bottom:6px}
 .sub{color:var(--muted);margin:0 0 20px}
 .card{background:#fff;border:1px solid var(--line);border-radius:12px;
   padding:18px;margin-bottom:14px}
 .card h3{margin:0 0 4px;font-size:16px}
 .card p.hint{color:var(--muted);font-size:13.5px;margin:0 0 12px}
 label{display:block;font-size:13px;color:var(--muted);margin:10px 0 4px}
 input[type=text],textarea,select{width:100%;padding:10px 12px;font:inherit;
   border:1px solid var(--line);border-radius:8px;background:var(--paper);
   color:var(--ink)}
 textarea{min-height:130px;resize:vertical;line-height:1.55}
 input[type=file]{font:inherit;font-size:13.5px}
 button{font:inherit;cursor:pointer;background:var(--accent);color:#fff;border:0;
   padding:10px 18px;border-radius:8px;font-weight:600}
 button.ghost{background:transparent;color:var(--ink);border:1px solid var(--line);
   font-weight:500}
 button.danger{background:transparent;color:var(--warm);border:1px solid var(--line);
   font-weight:500}
 .row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
 table{border-collapse:collapse;width:100%;font-size:14px}
 th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);
   vertical-align:top}
 th{color:var(--muted);font-size:11.5px;text-transform:uppercase;letter-spacing:.05em}
 .tabs{display:flex;gap:6px;flex-wrap:wrap;margin:0 0 18px}
 .tabs a{padding:8px 14px;border:1px solid var(--line);border-radius:999px;
   text-decoration:none;color:var(--ink);font-size:14px;background:#fff}
 .tabs a.on{background:var(--accent);border-color:var(--accent);color:#fff}
 .note{background:#fff;border:1px solid var(--line);border-left:3px solid var(--accent);
   border-radius:8px;padding:12px 14px;margin:12px 0;font-size:14px}
 .note.bad{border-left-color:var(--warm)}
 .note ul{margin:6px 0 0;padding-left:18px}
 .files li{margin-bottom:5px}
 .pill{display:inline-block;background:var(--paper);border:1px solid var(--line);
   border-radius:999px;padding:2px 9px;font-size:12px;color:var(--muted)}
 footer{color:var(--muted);font-size:13px;border-top:1px solid var(--line);
   margin-top:36px;padding-top:14px}
 iframe{width:100%;height:78vh;border:1px solid var(--line);border-radius:10px;
   background:#fff}
"""

TABS = (("design", "Design the plate"), ("plates", "Source and destination"),
        ("transfers", "Transfer list"), ("results", "Results"),
        ("analysis", "Analysis"))


def _page(title: str, body: str, crumb: str = "") -> bytes:
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} - anyplate</title><style>{STYLE}</style></head><body>
<div class="bar"><div class="in"><strong>anyplate</strong>
<span class="crumb">{crumb}</span>
<span style="margin-left:auto"><a href="/">All projects</a></span></div></div>
<div class="wrap">{body}
<footer>anyplate {html.escape(__version__)} &middot; running on this computer.
Nothing is uploaded. Your projects are folders you can open yourself.</footer>
</div></body></html>""".encode("utf-8")


def _note(text: str, items: list[str] | None = None, bad: bool = False) -> str:
    inner = html.escape(text)
    if items:
        inner += "<ul>" + "".join(f"<li>{html.escape(i)}</li>" for i in items) + "</ul>"
    return f'<div class="note{" bad" if bad else ""}">{inner}</div>'


def _part_files(body: bytes, boundary: bytes):
    """Pull fields and files out of a multipart form, without extra libraries."""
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


# ----------------------------------------------------------------- pages

def _projects_page(shop: Workspace, message: str = "") -> bytes:
    projects = shop.list()
    rows = ""
    for one in projects:
        counts = one.summary()
        pills = " ".join(f'<span class="pill">{n} {s}</span>'
                         for s, n in counts.items() if n)
        rows += (f'<tr><td><a href="/p/{quote(one.name)}"><strong>'
                 f'{html.escape(one.name)}</strong></a><br>{pills or ""}</td>'
                 f'<td>{html.escape((one.changed or "")[:16].replace("T", " "))}</td>'
                 f'<td><form method="post" action="/delete" '
                 f'onsubmit="return confirm('
                 f'&quot;Delete {html.escape(one.name)} and everything in it? '
                 f'This cannot be undone.&quot;)">'
                 f'<input type="hidden" name="name" value="{html.escape(one.name)}">'
                 f'<button class="danger">Delete</button></form></td></tr>')

    table = (f'<table><tr><th>Project</th><th>Last changed</th><th></th></tr>'
             f'{rows}</table>' if rows else
             '<p class="sub">No projects yet. Make the first one below.</p>')

    body = f"""<h1>Your projects</h1>
<p class="sub">Each one is a folder in {html.escape(str(shop.home))}, kept between
sessions. Open it in Finder whenever you like.</p>
{message}
{table}
<div class="card"><h3>Start a new project</h3>
<p class="hint">Name it after the experiment, the way you would name a folder.</p>
<form method="post" action="/new">
 <label for="name">Name</label>
 <input type="text" id="name" name="name" placeholder="Resistance screen, plate 1" required>
 <label for="note">What is it for (optional)</label>
 <input type="text" id="note" name="note" placeholder="Two drugs, 6 by 6 matrix, 384-well">
 <div class="row" style="margin-top:14px"><button>Create</button></div>
</form></div>"""
    return _page("Projects", body)


def _project_page(project: Project, tab: str, message: str = "") -> bytes:
    tabs = "".join(
        f'<a class="{"on" if key == tab else ""}" '
        f'href="/p/{quote(project.name)}?tab={key}">{html.escape(label)}</a>'
        for key, label in TABS)

    def listing(section: str) -> str:
        files = project.files(section)
        if not files:
            return '<p class="hint">Nothing here yet.</p>'
        items = "".join(
            f'<li><a href="/p/{quote(project.name)}/file?path='
            f'{quote(str(f.relative_to(project.folder)))}">'
            f'{html.escape(f.name)}</a> '
            f'<span class="pill">{f.stat().st_size:,} bytes</span></li>'
            for f in files)
        return f'<ul class="files">{items}</ul>'

    base = f"/p/{quote(project.name)}"
    if tab == "design":
        inner = f"""
<div class="card"><h3>Describe the experiment</h3>
<p class="hint">Write it however you like. Full sentences, shorthand, a list,
spelled-out numbers, whatever comes out. There is no format to learn, and it
will tell you what it understood and what it had to assume before anything is
built. If it reads something wrong, say that bit differently and build again.</p>
<form method="post" action="{base}/design">
<textarea name="text" placeholder="I want to see whether Drug Alpha kills the cells, so a dose range from 30 micromolar down, maybe seven points, three-fold steps. Same for Drug Beta but start at 8. Then cross them to look for synergy. 384 plate, three wells each, DMSO and untreated, and BzCl to kill everything."></textarea>
<div class="row" style="margin-top:12px"><button>Build the plate layout</button></div>
</form></div>
<h2>Files in this section</h2>{listing("design")}"""
    elif tab == "plates":
        inner = f"""
<div class="card"><h3>Work out the stocks this design needs</h3>
<p class="hint">Reads the plate map you built and says what to put on the source
plate: a few strengths of each compound, so every dose in the series can be
reached in whole droplets. A starting point to check against your real stocks,
not a substitute for them.</p>
<form method="post" action="{base}/stocks">
<div class="row"><button class="ghost">Suggest a source plate</button></div>
</form></div>

<div class="card"><h3>Upload a plate design</h3>
<p class="hint">Your own source or destination plate, if you already have one.
A destination design built here is already saved under Design.</p>
<form method="post" action="{base}/upload" enctype="multipart/form-data">
<input type="hidden" name="section" value="plates">
<label>File</label><input type="file" name="file" required>
<div class="row" style="margin-top:12px"><button>Save it</button></div>
</form></div>
<h2>Files in this section</h2>{listing("plates")}"""
    elif tab == "transfers":
        inner = f"""
<div class="card"><h3>Make a dispenser transfer list</h3>
<p class="hint">Volumes in nanolitres, rounded to whole 2.5 nL drops. It checks
that every dose can actually be reached from the source plate and says which
cannot, rather than quietly delivering nothing.</p>
<form method="post" action="{base}/transfer" enctype="multipart/form-data">
<label>Source plate (what is in each source well)</label>
<input type="file" name="source" required>
<label>Destination design (what each well should receive)</label>
<input type="file" name="destination" required>
<div class="row" style="margin-top:12px"><button>Build the transfer list</button></div>
</form></div>
<h2>Files in this section</h2>{listing("transfers")}"""
    elif tab == "results":
        inner = f"""
<div class="card"><h3>Analyse a plate reading</h3>
<p class="hint">Whatever the reader exported: CTG, CTX, luminescence,
absorbance, one file or two readouts in one. The plate map is what was in each
well; without it only the quality checks can run.</p>
<form method="post" action="{base}/analyse" enctype="multipart/form-data">
<label>The reading</label><input type="file" name="data" required>
<label>The plate map (optional, but needed for curves and synergy)</label>
<input type="file" name="map">
<label><input type="checkbox" name="exclude" value="1" style="width:auto">
 Leave flagged wells out of the curves</label>
<div class="row" style="margin-top:12px"><button>Analyse</button></div>
</form></div>
<div class="card"><h3>No instrument file yet?</h3>
<p class="hint">Make a practice reading from the plate you designed, so the
whole analysis can be tried before anything is pipetted. It is invented data
and every file says so on its first line.</p>
<form method="post" action="{base}/practice">
<div class="row"><button class="ghost">Make a practice reading</button></div>
</form></div>
<h2>Readings saved here</h2>{listing("results")}"""
    else:
        reports = [f for f in project.files("analysis") if f.name.endswith(".html")]
        viewer = ""
        if reports:
            newest = reports[0].relative_to(project.folder)
            viewer = (f'<h2>Latest report</h2>'
                      f'<iframe src="{base}/file?path={quote(str(newest))}"></iframe>')
        inner = f"{viewer}<h2>Every file from the analysis</h2>{listing('analysis')}"

    body = f"""<h1>{html.escape(project.name)}</h1>
<p class="sub">{html.escape(project.note or "")}
{"&middot; " if project.note else ""}{html.escape(str(project.folder))}</p>
<div class="tabs">{tabs}</div>
{message}
{inner}"""
    return _page(project.name, body, crumb=html.escape(project.name))


# --------------------------------------------------------------- handler

_FLASH: dict[str, tuple[list[str], bool]] = {}


def _stash(lines: list[str], bad: bool = False) -> str:
    """Keep a message for the next page.

    Held here rather than passed in the URL: the design notes say what was
    assumed about the experiment, and a URL would cut that list off part way
    through the sentence that matters.
    """
    token = f"m{len(_FLASH) + 1}-{id(lines) & 0xffff:x}"
    _FLASH[token] = (lines, bad)
    for old in list(_FLASH)[:-40]:            # keep the last few only
        _FLASH.pop(old, None)
    return token


class Handler(BaseHTTPRequestHandler):
    shop: Workspace = None            # set in serve()

    def log_message(self, *args):     # keep the terminal quiet
        pass

    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _go(self, where: str) -> None:
        self.send_response(303)
        self.send_header("Location", where)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _project(self, name: str) -> Project:
        return self.shop.open(unquote(name))

    # ------------------------------------------------------------ GET
    def do_GET(self):
        parsed = urlparse(self.path)
        path, query = parsed.path, parse_qs(parsed.query)
        try:
            if path in ("/", "/index.html"):
                token = query.get("m", [""])[0]
                lines, bad = _FLASH.get(token, ([], False))
                shown = _note(lines[0], lines[1:], bad) if lines else ""
                return self._send(200, _projects_page(self.shop, shown),
                                  "text/html; charset=utf-8")

            if path.startswith("/p/"):
                rest = path[3:]
                name, _, action = rest.partition("/")
                project = self._project(name)

                if action == "file":
                    wanted = (project.folder / unquote(
                        query.get("path", [""])[0])).resolve()
                    if project.folder.resolve() not in wanted.parents or not wanted.is_file():
                        return self._send(404, b"Not found", "text/plain")
                    kind = ("text/html; charset=utf-8" if wanted.suffix == ".html"
                            else "text/csv; charset=utf-8" if wanted.suffix == ".csv"
                            else "image/png" if wanted.suffix == ".png"
                            else "application/octet-stream")
                    return self._send(200, wanted.read_bytes(), kind)

                tab = query.get("tab", ["design"])[0]
                lines, bad = _FLASH.get(query.get("m", [""])[0], ([], False))
                shown = _note(lines[0], lines[1:], bad) if lines else ""
                return self._send(200, _project_page(
                    project, tab if tab in dict(TABS) else "design", shown),
                    "text/html; charset=utf-8")
        except ProjectError as problem:
            return self._send(404, _page("Not found", _note(str(problem), bad=True)),
                              "text/html; charset=utf-8")
        self._send(404, b"Not found", "text/plain")

    # ------------------------------------------------------------ POST
    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b""
        kind = self.headers.get("Content-Type", "")
        if kind.startswith("multipart/form-data") and "boundary=" in kind:
            fields, files = _part_files(raw, kind.split("boundary=", 1)[1]
                                        .strip('"').encode())
        else:
            flat = parse_qs(raw.decode("utf-8", "replace"))
            fields = {k: v[0] for k, v in flat.items()}
            files = {}

        try:
            if path == "/new":
                project = self.shop.create(fields.get("name", ""),
                                           fields.get("note", ""))
                return self._go(f"/p/{quote(project.name)}?tab=design")
            if path == "/delete":
                self.shop.delete(fields.get("name", ""))
                return self._go("/?m=" + _stash(["Project deleted."]))

            if path.startswith("/p/"):
                name, _, action = path[3:].partition("/")
                project = self._project(name)
                handler = getattr(self, f"_do_{action}", None)
                if handler is None:
                    return self._send(404, b"Not found", "text/plain")
                return handler(project, fields, files)
        except (ProjectError, DesignError, PlateReadError, TransferError) as problem:
            return self._go(self._back(path, str(problem), bad=True))
        except Exception as problem:                      # never 500 at the user
            traceback.print_exc()
            return self._go(self._back(path, f"Something went wrong: {problem}",
                                       bad=True))
        self._send(404, b"Not found", "text/plain")

    def _back(self, path: str, message, tab: str = "design",
              bad: bool = False) -> str:
        lines = [message] if isinstance(message, str) else list(message)
        token = _stash(lines, bad)
        name = path[3:].partition("/")[0] if path.startswith("/p/") else ""
        if not name:
            return "/?m=" + token
        return f"/p/{name}?tab={tab}&m={token}"

    # ------------------------------------------------------- the actions
    def _do_upload(self, project: Project, fields: dict, files: dict):
        section = fields.get("section", "plates")
        if section not in SECTIONS or "file" not in files:
            return self._go(self._back(self.path, "Nothing was uploaded.",
                                       section, bad=True))
        filename, raw = files["file"]
        saved = project.put(section, filename, raw)
        return self._go(self._back(self.path, f"Saved {saved.name}.", section))

    def _do_design(self, project: Project, fields: dict, files: dict):
        plan, notes = understand(fields.get("text", ""))
        design = build_design(plan)
        if not design.used:
            # The plan does not fit. Say why, and write nothing: half a plate
            # layout on disk is worse than none.
            return self._go(self._back(
                self.path,
                ["That plan will not fit on the plate, so nothing was written."]
                + list(design.problems) + notes, "design", bad=True))
        folder = project.section("design")
        write_destination_design(design, folder / "destination_design.csv")
        write_plate_map(design, folder / "plate_map.csv")
        (folder / "what_you_asked_for.txt").write_text(
            fields.get("text", "") + "\n\n" + "\n".join(f"- {n}" for n in notes),
            encoding="utf-8")
        _excel(folder / "plate_layout.xlsx",
               {"Plate map": design.as_grid(), "Every well": design.wells})
        project.touch()
        headline = (f"Built the layout: {design.used} wells used on a "
                    f"{plan.plate}-well plate. Here is exactly what it took "
                    f"from what you wrote, and what it had to assume.")
        return self._go(self._back(self.path, [headline] + notes
                                   + list(design.notes) + list(design.problems),
                                   "design"))

    def _do_stocks(self, project: Project, fields: dict, files: dict):
        map_path = project.folder / "design" / "plate_map.csv"
        if not map_path.exists():
            raise DesignError("Build a plate layout first: the stocks are "
                              "worked out from the doses it uses.")
        plate_map = read_layout(map_path)
        source = suggest_source_plate(plate_map)
        out = project.section("plates") / "suggested_source_plate.csv"
        source.to_csv(out, index=False)
        _excel(project.section("plates") / "suggested_source_plate.xlsx",
               {"Source plate": source})
        compounds = source["Compound"].nunique()
        project.touch()
        return self._go(self._back(
            self.path,
            [f"Suggested a source plate: {len(source)} wells, {compounds} "
             f"compound(s), saved as suggested_source_plate.csv.",
             "Each compound gets a few strengths, because one stock cannot "
             "cover a whole dose series.",
             "Check these against the stocks you actually have before using it."],
            "plates"))

    def _do_practice(self, project: Project, fields: dict, files: dict):
        map_path = project.folder / "design" / "plate_map.csv"
        if not map_path.exists():
            raise DesignError("Build a plate layout first: a practice reading "
                              "is made from the design.")
        plate_map = read_layout(map_path)
        out = project.section("results") / "practice_reading_SIMULATED.csv"
        write_practice_reading(plate_map, out)
        project.touch()
        return self._go(self._back(
            self.path,
            ["Made practice_reading_SIMULATED.csv from your design.",
             "This is invented data, not a measurement. Its first line says so.",
             "Analyse it with design/plate_map.csv as the plate map to try the "
             "whole pipeline."],
            "results"))

    def _do_transfer(self, project: Project, fields: dict, files: dict):
        if "source" not in files or "destination" not in files:
            raise TransferError("Both a source plate and a destination design "
                                "are needed.")
        plates = project.section("plates")
        source_path = project.put("plates", files["source"][0], files["source"][1])
        dest_path = project.put("plates", files["destination"][0],
                                files["destination"][1])
        source = read_source_plate(source_path)
        destination = read_destination_design(dest_path)
        plan = plan_transfers(source, destination)
        out = project.section("transfers")
        plan.transfers.to_csv(out / "transfer_list.csv", index=False)
        plan.doses.to_csv(out / "delivered_doses.csv", index=False)
        _excel(out / "transfer_list.xlsx",
               {"Transfers": plan.transfers, "Requested vs delivered": plan.doses})
        message = ([f"{len(plan.transfers)} transfer(s), "
                    f"{plan.total_nl:,.1f} nL in total."]
                   + list(plan.problems) + list(plan.notes))
        project.touch()
        return self._go(self._back(self.path, message, "transfers"))

    def _do_analyse(self, project: Project, fields: dict, files: dict):
        if "data" not in files:
            raise PlateReadError("No reading file was chosen.")
        data_path = project.put("results", files["data"][0], files["data"][1])
        plate = read_plate(data_path)
        wells = plate.data
        map_name = "none"
        if "map" in files:
            map_path = project.put("results", files["map"][0], files["map"][1])
            map_name = map_path.name
            wells = apply_layout(wells, read_layout(map_path))

        checks = check_all(wells)
        fits = None
        if "dose" in wells.columns:
            wells = normalise(wells)
            try:
                fits = fit_dose_response(
                    wells, exclude_outliers=bool(fields.get("exclude")))
            except ValueError:
                fits = None

        synergies = []
        if fits is not None and "effect_percent" in wells.columns:
            try:
                synergies = score_all(wells)
            except Exception:
                synergies = []

        out = project.section("analysis")
        stamp = pd.Timestamp.now().strftime("%Y-%m-%d %H%M")
        report = out / f"report {stamp}.html"
        write_report(report, wells=wells, source=files["data"][0], checks=checks,
                     fits=fits, synergies=synergies,
                     settings={"anyplate version": __version__,
                               "project": project.name,
                               "data file": files["data"][0],
                               "plate map": map_name,
                               "file read as": plate.layout,
                               "plate size": plate.plate_size or "not recognised",
                               "flagged wells excluded": bool(fields.get("exclude")),
                               "run on": "this computer, offline"})

        sheets: dict[str, pd.DataFrame] = {"Wells": wells}
        wells.to_csv(out / f"wells {stamp}.csv", index=False)
        sheets["Quality checks"] = pd.concat([c.as_table() for c in checks])
        sheets["Quality checks"].to_csv(out / f"quality_checks {stamp}.csv",
                                        index=False)
        if fits is not None and len(fits):
            fits.to_csv(out / f"dose_response {stamp}.csv", index=False)
            sheets["Dose response"] = fits
        if synergies:
            summary = pd.concat([s.summary() for s in synergies])
            summary.to_csv(out / f"synergy {stamp}.csv", index=False)
            sheets["Synergy"] = summary
            frames = []
            for result in synergies:
                for model in result.delta:
                    table = result.matrix_table(model).reset_index()
                    table.insert(0, "model", model)
                    table.insert(0, "combination", result.label)
                    frames.append(table)
            matrices = pd.concat(frames)
            matrices.to_csv(out / f"synergy_matrices {stamp}.csv", index=False)
            sheets["Synergy matrices"] = matrices
            sensitivity = sensitivity_table(wells)
            if len(sensitivity):
                sensitivity.to_csv(out / f"sensitivity_dss {stamp}.csv", index=False)
                sheets["Sensitivity DSS"] = sensitivity
        if fits is not None and "readout" in wells.columns and \
                wells["readout"].nunique() > 1:
            comparison = compare_readouts(wells)
            if len(comparison):
                comparison.to_csv(out / f"survival_vs_death {stamp}.csv", index=False)
                sheets["Survival vs death"] = comparison
        _excel(out / f"analysis {stamp}.xlsx", sheets)

        parts = [f"{len(wells)} wells read from {files['data'][0]}."]
        if fits is not None and len(fits):
            parts.append(f"{len(fits)} curve(s) fitted.")
        for result in synergies:
            scores = "  ".join(f"{m} {v:+.1f}" for m, v in result.score.items()
                               if v == v)
            parts.append(f"{result.label}: {scores}.")
        project.touch()
        return self._go(self._back(self.path, parts, "analysis"))


def _excel(path: Path, sheets: dict) -> None:
    """Write several tables into one workbook, because the bench uses Excel."""
    usable = {name: frame for name, frame in sheets.items()
              if isinstance(frame, pd.DataFrame) and len(frame)}
    if not usable:
        return
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as book:
            for name, frame in usable.items():
                frame.to_excel(book, sheet_name=name[:31],
                               index=frame.index.name is not None)
    except Exception:                       # a missing writer must not lose the CSVs
        pass


def serve(port: int = 8765, open_browser: bool = True,
          home: str | Path | None = None) -> None:
    """Start the local page and open it."""
    Handler.shop = Workspace(home=Path(home).expanduser()) if home else Workspace()
    # 127.0.0.1, not 0.0.0.0: reachable from this computer and nowhere else.
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    address = f"http://127.0.0.1:{port}"

    print(f"anyplate {__version__} is running at {address}")
    print(f"Projects are kept in {Handler.shop.home}")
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
