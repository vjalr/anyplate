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
 :root{
   --paper:#FAF8F4; --card:#FFFFFF; --ink:#15191B; --body:#3C4347;
   --muted:#7B8489; --faint:#A8AFB3; --line:#E7E2D9; --hair:#F0ECE4;
   --accent:#1F4D3F; --accent-soft:#EDF2EF; --bronze:#8A6A45;
   --warn:#946A1C; --warn-soft:#FBF5E8; --bad:#8C4A2F;
   --serif:"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif;
   --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
   --mono:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,monospace;
 }
 *{box-sizing:border-box}
 html{-webkit-font-smoothing:antialiased;-moz-osx-font-smoothing:grayscale}
 body{margin:0;background:var(--paper);color:var(--body);
   font:400 15.5px/1.65 var(--sans);font-feature-settings:"kern" 1,"liga" 1}
 ::selection{background:var(--accent-soft)}
 a{color:var(--accent);text-decoration:none;border-bottom:1px solid transparent;
   transition:border-color .15s}
 a:hover{border-bottom-color:var(--accent)}
 h1,h2,h3{font-family:var(--serif);font-weight:400;color:var(--ink);margin:0;
   letter-spacing:-.012em}

 /* masthead */
 .masthead{background:var(--card);border-bottom:1px solid var(--line)}
 .masthead .in{max-width:1060px;margin:0 auto;padding:0 32px;height:62px;
   display:flex;align-items:center;gap:16px}
 .wordmark{font-family:var(--serif);font-size:20px;color:var(--ink);
   letter-spacing:-.02em;border:0}
 .wordmark:hover{border:0}
 .rule{width:1px;height:20px;background:var(--line)}
 .crumb{font-size:14px;color:var(--muted);letter-spacing:.01em}
 .masthead .right{margin-left:auto;font-size:13.5px}
 .masthead .right a{color:var(--muted)}
 .masthead .right a:hover{color:var(--accent)}

 .sheet{max-width:1060px;margin:0 auto;padding:40px 32px 96px}
 .eyebrow{font:600 10.5px/1 var(--sans);letter-spacing:.17em;text-transform:uppercase;
   color:var(--faint);margin:0 0 14px}

 /* page heads */
 .head h1{font-size:34px;line-height:1.15}
 .head .lede{color:var(--muted);margin:10px 0 0;max-width:62ch;font-size:16px}
 .head .meta{font:12px/1 var(--mono);color:var(--faint);margin:14px 0 0;
   letter-spacing:.01em}
 .divider{height:1px;background:var(--line);margin:34px 0 30px}

 /* the workflow rail */
 .rail{display:flex;gap:0;margin:0 0 34px;border:1px solid var(--line);
   border-radius:12px;overflow:hidden;background:var(--card)}
 .rail a{flex:1;display:block;padding:14px 16px;border:0;border-right:1px solid var(--hair);
   color:var(--muted);transition:background .15s,color .15s;position:relative}
 .rail a:last-child{border-right:0}
 .rail a:hover{background:var(--paper);border-bottom:0}
 .rail a .n{font:600 10.5px/1 var(--mono);letter-spacing:.1em;color:var(--faint);
   display:block;margin-bottom:6px}
 .rail a .t{font-size:13.8px;color:var(--body);display:block;line-height:1.35}
 .rail a.on{background:var(--accent)}
 .rail a.on .n{color:rgba(255,255,255,.55)}
 .rail a.on .t{color:#fff}
 .rail a .tick{position:absolute;top:13px;right:14px;width:14px;height:14px;
   border-radius:50%;background:var(--accent-soft);color:var(--accent);
   font:600 9px/14px var(--sans);text-align:center}
 .rail a.on .tick{background:rgba(255,255,255,.2);color:#fff}
 @media(max-width:820px){.rail{flex-wrap:wrap}.rail a{flex:1 1 45%}}

 /* cards */
 .card{background:var(--card);border:1px solid var(--line);border-radius:12px;
   padding:26px 28px;margin:0 0 16px;
   box-shadow:0 1px 2px rgba(21,25,27,.03),0 8px 24px -16px rgba(21,25,27,.10)}
 .card h3{font-size:19px;margin:0 0 6px}
 .card .hint{color:var(--muted);font-size:14px;margin:0 0 18px;max-width:64ch}
 .card + .card{margin-top:16px}

 label{display:block;font:600 10.5px/1 var(--sans);letter-spacing:.14em;
   text-transform:uppercase;color:var(--faint);margin:0 0 7px}
 label.plain{text-transform:none;letter-spacing:0;font-size:14px;font-weight:400;
   color:var(--body);display:flex;gap:9px;align-items:flex-start}
 .field + .field{margin-top:18px}
 input[type=text],textarea,select{width:100%;padding:12px 14px;font:inherit;
   color:var(--ink);background:var(--paper);border:1px solid var(--line);
   border-radius:9px;transition:border-color .15s,box-shadow .15s}
 input[type=text]:focus,textarea:focus{outline:0;border-color:var(--accent);
   box-shadow:0 0 0 3px var(--accent-soft)}
 textarea{min-height:168px;resize:vertical;line-height:1.7;font-size:15.5px}
 input[type=file]{font:13.5px var(--sans);color:var(--muted);padding:9px 0}
 input[type=file]::file-selector-button{font:inherit;margin-right:12px;
   padding:8px 14px;border:1px solid var(--line);border-radius:7px;
   background:var(--paper);color:var(--ink);cursor:pointer}
 input[type=file]::file-selector-button:hover{border-color:var(--accent);
   color:var(--accent)}

 button{font:600 14.5px var(--sans);cursor:pointer;background:var(--accent);
   color:#fff;border:1px solid var(--accent);padding:11px 22px;border-radius:9px;
   transition:transform .08s,box-shadow .15s,background .15s;
   box-shadow:0 1px 2px rgba(21,25,27,.10)}
 button:hover{box-shadow:0 2px 10px -2px rgba(31,77,63,.4)}
 button:active{transform:translateY(1px)}
 button.quiet{background:var(--card);color:var(--ink);border-color:var(--line);
   font-weight:500}
 button.quiet:hover{border-color:var(--accent);color:var(--accent);box-shadow:none}
 button.plain{background:none;border:0;color:var(--bronze);padding:6px 0;
   font-weight:500;font-size:13.5px;box-shadow:none}
 button.plain:hover{color:var(--bad);box-shadow:none}
 .actions{display:flex;gap:11px;align-items:center;margin-top:22px;flex-wrap:wrap}

 /* messages */
 .note{background:var(--card);border:1px solid var(--line);border-left:2px solid var(--accent);
   border-radius:10px;padding:18px 22px;margin:0 0 24px}
 .note .lead{color:var(--ink);font-size:15px;margin:0}
 .note ul{margin:12px 0 0;padding:0;list-style:none}
 .note li{position:relative;padding:4px 0 4px 18px;font-size:14px;color:var(--body)}
 .note li:before{content:"";position:absolute;left:0;top:13px;width:5px;height:5px;
   border-radius:50%;background:var(--faint)}
 .note.bad{border-left-color:var(--bad)}
 .note.bad .lead{color:var(--bad)}

 /* tables and lists */
 table{border-collapse:collapse;width:100%;font-size:14.5px}
 th{font:600 10.5px/1 var(--sans);letter-spacing:.14em;text-transform:uppercase;
   color:var(--faint);text-align:left;padding:0 0 12px;border-bottom:1px solid var(--line)}
 td{padding:16px 0;border-bottom:1px solid var(--hair);vertical-align:top}
 tr:last-child td{border-bottom:0}
 td .name{font-family:var(--serif);font-size:18px;color:var(--ink)}
 .tally{font:12px var(--mono);color:var(--faint);letter-spacing:.02em;margin-top:5px}
 .stamp{font:12.5px var(--mono);color:var(--muted);white-space:nowrap}

 .files{list-style:none;padding:0;margin:0}
 .files li{display:flex;align-items:baseline;gap:12px;padding:11px 0;
   border-bottom:1px solid var(--hair)}
 .files li:last-child{border-bottom:0}
 .files a{font-size:14.5px}
 .files .size{font:11.5px var(--mono);color:var(--faint);margin-left:auto;
   white-space:nowrap}
 .empty{color:var(--faint);font-size:14px;font-style:italic;margin:0;padding:6px 0}

 h2.section{font-size:13px;font-family:var(--sans);font-weight:600;
   letter-spacing:.14em;text-transform:uppercase;color:var(--faint);
   margin:36px 0 14px}

 iframe{width:100%;height:78vh;border:1px solid var(--line);border-radius:12px;
   background:var(--card)}

 footer{margin-top:64px;padding-top:22px;border-top:1px solid var(--line);
   color:var(--faint);font-size:12.5px;display:flex;gap:10px;flex-wrap:wrap}
 footer .dot{color:var(--line)}
"""

TABS = (("design", "Design the plate"), ("plates", "Source and destination"),
        ("transfers", "Transfer list"), ("results", "Results"),
        ("analysis", "Analysis"))


def _page(title: str, body: str, crumb: str = "") -> bytes:
    trail = (f'<span class="rule"></span><span class="crumb">{crumb}</span>'
             if crumb else "")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} &middot; anyplate</title><style>{STYLE}</style></head>
<body>
<div class="masthead"><div class="in">
  <a class="wordmark" href="/">anyplate</a>{trail}
  <span class="right"><a href="/">All projects</a></span>
</div></div>
<div class="sheet">{body}
<footer><span>anyplate {html.escape(__version__)}</span><span class="dot">&middot;</span>
<span>running on this computer</span><span class="dot">&middot;</span>
<span>nothing is uploaded</span></footer>
</div></body></html>""".encode("utf-8")


def _note(text: str, items: list[str] | None = None, bad: bool = False) -> str:
    inner = f'<p class="lead">{html.escape(text)}</p>'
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
        total = sum(counts.values())
        tally = (" &middot; ".join(f"{n} {s}" for s, n in counts.items() if n)
                 if total else "nothing in it yet")
        when = (one.changed or one.created or "")[:16].replace("T", " at ")
        rows += (
            f'<tr><td><a class="name" href="/p/{quote(one.name)}">'
            f'{html.escape(one.name)}</a>'
            + (f'<div style="color:var(--muted);font-size:14px;margin-top:3px">'
               f'{html.escape(one.note)}</div>' if one.note else "")
            + f'<div class="tally">{tally}</div></td>'
            f'<td class="stamp">{html.escape(when)}</td>'
            f'<td style="text-align:right"><form method="post" action="/delete" '
            f'onsubmit="return confirm('
            f'&quot;Delete {html.escape(one.name)} and everything in it? '
            f'This cannot be undone.&quot;)">'
            f'<input type="hidden" name="name" value="{html.escape(one.name)}">'
            f'<button class="plain">Delete</button></form></td></tr>')

    listing = (f'<table><tr><th>Project</th><th>Last worked on</th><th></th></tr>'
               f'{rows}</table>'
               if rows else
               '<p class="empty">No projects yet. The first one starts below.</p>')

    body = f"""<div class="head">
<p class="eyebrow">Workspace</p>
<h1>Your projects</h1>
<p class="lede">An experiment from the idea to the figure. Each project is an
ordinary folder on this computer, so it can be copied, shared or opened in
Finder without anyplate.</p>
<p class="meta">{html.escape(str(shop.home))}</p>
</div>
<div class="divider"></div>
{message}
{listing}
<h2 class="section">Start something new</h2>
<div class="card">
<form method="post" action="/new">
 <div class="field"><label for="name">Project name</label>
 <input type="text" id="name" name="name"
        placeholder="Resistance screen, plate 1" required></div>
 <div class="field"><label for="note">What it is for &mdash; optional</label>
 <input type="text" id="note" name="note"
        placeholder="Two compounds, 6 by 6 matrix, 384-well"></div>
 <div class="actions"><button>Create project</button></div>
</form></div>"""
    return _page("Projects", body)


def _project_page(project: Project, tab: str, message: str = "") -> bytes:
    counts = project.summary()
    rail = ""
    for number, (key, label) in enumerate(TABS, start=1):
        done = counts.get(key, 0) > 0
        rail += (f'<a class="{"on" if key == tab else ""}" '
                 f'href="/p/{quote(project.name)}?tab={key}">'
                 f'<span class="n">{number:02d}</span>'
                 f'<span class="t">{html.escape(label)}</span>'
                 + ('<span class="tick">&#10003;</span>' if done else "")
                 + '</a>')

    def listing(section: str) -> str:
        files = project.files(section)
        if not files:
            return '<p class="empty">Nothing saved here yet.</p>'
        items = ""
        for one in files:
            size = one.stat().st_size
            shown = (f"{size:,} bytes" if size < 10_000
                     else f"{size / 1024:,.0f} KB")
            items += (f'<li><a href="/p/{quote(project.name)}/file?path='
                      f'{quote(str(one.relative_to(project.folder)))}">'
                      f'{html.escape(one.name)}</a>'
                      f'<span class="size">{shown}</span></li>')
        return f'<ul class="files">{items}</ul>'

    base = f"/p/{quote(project.name)}"
    if tab == "design":
        inner = f"""
<div class="card"><h3>Describe the experiment</h3>
<p class="hint">Write it however it comes out &mdash; full sentences, shorthand,
a list, numbers spelled out. There is no format to learn. Before anything is
built you will be told what was understood and what had to be assumed.</p>
<form method="post" action="{base}/design">
<textarea name="text" placeholder="I want to see whether Drug Alpha kills the cells, so a dose range from 30 micromolar down, maybe seven points, three-fold steps. Same for Drug Beta but start at 8. Then cross them to look for synergy. 384 plate, three wells each, DMSO and untreated, and BzCl to kill everything."></textarea>
<div class="actions"><button>Build the plate layout</button></div>
</form></div>
<h2 class="section">Saved in this stage</h2>{listing("design")}"""

    elif tab == "plates":
        inner = f"""
<div class="card"><h3>Work out the stocks this design needs</h3>
<p class="hint">Reads the layout you built and proposes a source plate: a few
strengths of each compound, because one stock cannot cover a whole dose
series. A starting point to check against the stocks you actually hold.</p>
<form method="post" action="{base}/stocks">
<div class="actions"><button class="quiet">Suggest a source plate</button></div>
</form></div>

<div class="card"><h3>Or bring your own</h3>
<p class="hint">A source or destination plate you already have.</p>
<form method="post" action="{base}/upload" enctype="multipart/form-data">
<input type="hidden" name="section" value="plates">
<div class="field"><label>Plate file</label>
<input type="file" name="file" required></div>
<div class="actions"><button class="quiet">Save it</button></div>
</form></div>
<h2 class="section">Saved in this stage</h2>{listing("plates")}"""

    elif tab == "transfers":
        inner = f"""
<div class="card"><h3>Make a dispenser transfer list</h3>
<p class="hint">Volumes in nanolitres, rounded to whole 2.5 nL drops. Each dose
is drawn from whichever stock can actually deliver it, and anything out of
reach is named rather than quietly delivered short.</p>
<form method="post" action="{base}/transfer" enctype="multipart/form-data">
<div class="field"><label>Source plate &mdash; what is in each source well</label>
<input type="file" name="source" required></div>
<div class="field"><label>Destination design &mdash; what each well should receive</label>
<input type="file" name="destination" required></div>
<div class="actions"><button>Build the transfer list</button></div>
</form></div>
<h2 class="section">Saved in this stage</h2>{listing("transfers")}"""

    elif tab == "results":
        inner = f"""
<div class="card"><h3>Analyse a plate reading</h3>
<p class="hint">Whatever the reader exported &mdash; luminescence, absorbance,
two readouts in one file. The plate map says what was in each well; without it
only the quality checks can run.</p>
<form method="post" action="{base}/analyse" enctype="multipart/form-data">
<div class="field"><label>The reading</label>
<input type="file" name="data" required></div>
<div class="field"><label>The plate map</label>
<input type="file" name="map"></div>
<div class="field"><label class="plain">
 <input type="checkbox" name="exclude" value="1" style="width:auto;margin-top:5px">
 <span>Leave flagged wells out of the curves. Read the warnings first, then
 decide.</span></label></div>
<div class="actions"><button>Analyse</button></div>
</form></div>

<div class="card"><h3>No instrument file yet?</h3>
<p class="hint">Invent a reading from the plate you designed, so the whole
analysis can be tried before anything is pipetted. It is made-up data and
every file says so on its first line.</p>
<form method="post" action="{base}/practice">
<div class="actions"><button class="quiet">Make a practice reading</button></div>
</form></div>
<h2 class="section">Saved in this stage</h2>{listing("results")}"""

    else:
        reports = [f for f in project.files("analysis") if f.name.endswith(".html")]
        viewer = ""
        if reports:
            newest = reports[0].relative_to(project.folder)
            viewer = (f'<h2 class="section">Latest report</h2>'
                      f'<iframe src="{base}/file?path={quote(str(newest))}"></iframe>')
        else:
            viewer = ('<div class="card"><h3>Nothing analysed yet</h3>'
                      '<p class="hint" style="margin:0">Run a reading through '
                      'the Results stage and the report will appear here.</p>'
                      '</div>')
        inner = f"{viewer}<h2 class=\"section\">Every file from the analysis</h2>{listing('analysis')}"

    body = f"""<div class="head">
<p class="eyebrow">Project</p>
<h1>{html.escape(project.name)}</h1>
{f'<p class="lede">{html.escape(project.note)}</p>' if project.note else ''}
<p class="meta">{html.escape(str(project.folder))}</p>
</div>
<div class="divider"></div>
<div class="rail">{rail}</div>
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
