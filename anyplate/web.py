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
from .plateview import plate_svg
from .preflight import preflight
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
   --paper:#FBF9F6; --wash:#F6F2EC; --card:#FFFFFF;
   --ink:#101417; --body:#434B50; --muted:#78828A; --faint:#A9B2B8;
   --line:#E8E2D8; --hair:#F2EDE5;
   --accent:#1B443A; --accent-lift:#245446; --accent-soft:#ECF1EE;
   --bronze:#8A6A45; --warn:#8F6418; --bad:#8A4428;
   --serif:"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif;
   --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
   --mono:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,monospace;
   --shadow:0 1px 1px rgba(16,20,23,.025),0 4px 10px -6px rgba(16,20,23,.08),
            0 22px 44px -32px rgba(16,20,23,.22);
 }
 *{box-sizing:border-box}
 html{-webkit-font-smoothing:antialiased;-moz-osx-font-smoothing:grayscale;
   text-rendering:optimizeLegibility}
 body{margin:0;color:var(--body);font:400 15.5px/1.7 var(--sans);
   font-variant-numeric:tabular-nums;
   background:
     radial-gradient(1200px 600px at 18% -8%,#FFFDFA 0%,transparent 62%),
     radial-gradient(900px 520px at 92% 4%,var(--wash) 0%,transparent 58%),
     var(--paper);
   background-attachment:fixed}
 ::selection{background:var(--accent-soft)}
 a{color:var(--accent);text-decoration:none;
   text-decoration-color:rgba(27,68,58,.28);text-underline-offset:3px;
   transition:text-decoration-color .18s,color .18s}
 a:hover{text-decoration:underline;text-decoration-color:var(--accent)}
 h1,h2,h3{font-family:var(--serif);font-weight:400;color:var(--ink);margin:0}

 /* masthead */
 .masthead{background:rgba(255,255,255,.72);backdrop-filter:saturate(1.6) blur(14px);
   border-bottom:1px solid var(--line);position:sticky;top:0;z-index:20}
 .masthead .in{max-width:1000px;margin:0 auto;padding:0 36px;height:72px;
   display:flex;align-items:center;gap:18px}
 .wordmark{font-family:var(--serif);font-size:21px;color:var(--ink);
   letter-spacing:-.025em;text-decoration:none}
 .wordmark:hover{text-decoration:none;color:var(--accent)}
 .rule{width:1px;height:18px;background:var(--line)}
 .crumb{font-size:13.5px;color:var(--muted);letter-spacing:.005em}
 .masthead .right{margin-left:auto;font-size:13px;letter-spacing:.02em}
 .masthead .right a{color:var(--muted);text-decoration:none}
 .masthead .right a:hover{color:var(--accent);text-decoration:none}

 .sheet{max-width:1000px;margin:0 auto;padding:60px 36px 120px}
 .eyebrow{font:600 10px/1 var(--sans);letter-spacing:.22em;text-transform:uppercase;
   color:var(--faint);margin:0 0 18px}

 .head h1{font-size:42px;line-height:1.1;letter-spacing:-.026em}
 .head .lede{color:var(--muted);margin:16px 0 0;max-width:58ch;font-size:16.5px;
   line-height:1.65}
 .head .meta{font:11.5px/1 var(--mono);color:var(--faint);margin:20px 0 0;
   letter-spacing:.015em}
 .divider{height:1px;margin:44px 0 38px;
   background:linear-gradient(90deg,var(--line),var(--line) 62%,transparent)}

 /* the stages */
 .rail{display:flex;margin:0 0 40px;border:1px solid var(--line);border-radius:14px;
   overflow:hidden;background:var(--card);box-shadow:var(--shadow)}
 .rail a{flex:1;display:block;padding:17px 18px 16px;text-decoration:none;
   border-right:1px solid var(--hair);position:relative;
   transition:background .2s}
 .rail a:last-child{border-right:0}
 .rail a:hover{background:var(--wash);text-decoration:none}
 .rail a .n{font:500 10px/1 var(--mono);letter-spacing:.16em;color:var(--faint);
   display:block;margin-bottom:9px}
 .rail a .t{font-size:13.5px;color:var(--body);display:block;line-height:1.35;
   letter-spacing:.004em}
 .rail a.on{background:linear-gradient(180deg,var(--accent-lift),var(--accent))}
 .rail a.on:hover{background:linear-gradient(180deg,var(--accent-lift),var(--accent))}
 .rail a.on .n{color:rgba(255,255,255,.5)}
 .rail a.on .t{color:#fff}
 .rail a .tick{position:absolute;top:15px;right:16px;width:15px;height:15px;
   border-radius:50%;background:var(--accent-soft);color:var(--accent);
   font:600 9px/15px var(--sans);text-align:center}
 .rail a.on .tick{background:rgba(255,255,255,.18);color:#fff}
 @media(max-width:860px){.rail{flex-wrap:wrap}.rail a{flex:1 1 45%}}

 /* cards */
 .card{background:var(--card);border:1px solid var(--line);border-radius:14px;
   padding:32px 34px;margin:0 0 18px;box-shadow:var(--shadow);position:relative}
 .card:before{content:"";position:absolute;inset:0 0 auto;height:1px;
   border-radius:14px 14px 0 0;
   background:linear-gradient(90deg,transparent,rgba(255,255,255,.9),transparent)}
 .card h3{font-size:21px;margin:0 0 8px;letter-spacing:-.014em}
 .card .hint{color:var(--muted);font-size:14.5px;margin:0 0 22px;max-width:62ch;
   line-height:1.65}

 label{display:block;font:600 10px/1 var(--sans);letter-spacing:.17em;
   text-transform:uppercase;color:var(--faint);margin:0 0 9px}
 label.plain{text-transform:none;letter-spacing:0;font-size:14.5px;font-weight:400;
   color:var(--body);display:flex;gap:11px;align-items:flex-start;line-height:1.6}
 .field + .field{margin-top:22px}
 input[type=text],textarea,select{width:100%;padding:14px 16px;font:inherit;
   color:var(--ink);background:var(--paper);border:1px solid var(--line);
   border-radius:10px;transition:border-color .18s,box-shadow .18s,background .18s}
 input[type=text]::placeholder,textarea::placeholder{color:var(--faint)}
 input[type=text]:focus,textarea:focus{outline:0;background:var(--card);
   border-color:var(--accent);box-shadow:0 0 0 4px var(--accent-soft)}
 textarea{min-height:186px;resize:vertical;line-height:1.75;font-size:15.5px}
 input[type=file]{font:13.5px var(--sans);color:var(--muted);padding:10px 0}
 input[type=file]::file-selector-button{font:500 13.5px var(--sans);margin-right:14px;
   padding:9px 16px;border:1px solid var(--line);border-radius:8px;
   background:var(--card);color:var(--ink);cursor:pointer;transition:all .18s}
 input[type=file]::file-selector-button:hover{border-color:var(--accent);
   color:var(--accent);box-shadow:0 1px 3px rgba(16,20,23,.06)}

 button{font:600 14.5px var(--sans);letter-spacing:.004em;cursor:pointer;
   color:#fff;border:1px solid var(--accent);border-radius:10px;padding:13px 26px;
   background:linear-gradient(180deg,var(--accent-lift),var(--accent));
   box-shadow:0 1px 2px rgba(16,20,23,.12),0 6px 16px -10px rgba(27,68,58,.7);
   transition:transform .1s,box-shadow .2s,filter .2s}
 button:hover{filter:brightness(1.07);
   box-shadow:0 2px 4px rgba(16,20,23,.12),0 12px 26px -14px rgba(27,68,58,.85)}
 button:active{transform:translateY(1px)}
 button.quiet{background:var(--card);color:var(--ink);border-color:var(--line);
   font-weight:500;box-shadow:0 1px 2px rgba(16,20,23,.04)}
 button.quiet:hover{border-color:var(--accent);color:var(--accent);filter:none;
   box-shadow:0 2px 8px -4px rgba(16,20,23,.18)}
 button.plain{background:none;border:0;color:var(--bronze);padding:7px 0;
   font-weight:500;font-size:13px;box-shadow:none;letter-spacing:.02em}
 button.plain:hover{color:var(--bad);filter:none;box-shadow:none}
 .actions{display:flex;gap:12px;align-items:center;margin-top:26px;flex-wrap:wrap}

 /* messages */
 .card.flight{border-left:3px solid var(--line)}
 .card.flight.stop{border-left-color:#9E3B32}
 .card.flight.warn{border-left-color:#B08445}
 .card.flight.note,.card.flight.clear{border-left-color:var(--accent)}
 .flighthead{display:flex;align-items:baseline;justify-content:space-between;
      gap:18px;margin-bottom:4px}
 .flighthead h3{margin:0}
 .verdict{font-size:11.5px;letter-spacing:.09em;text-transform:uppercase;
      padding:5px 12px;border-radius:999px;white-space:nowrap;
      background:var(--wash);color:var(--muted);
      box-shadow:0 1px 2px rgba(16,20,23,.05)}
 .flight.stop .verdict{background:#F7E8E6;color:#8A332B}
 .flight.warn .verdict{background:#F7EFE0;color:#7A5A25}
 .flight.note .verdict,.flight.clear .verdict{background:#E8F0EC;color:#1B443A}
 ul.findings{list-style:none;margin:0;padding:0}
 ul.findings li{padding:16px 0 16px 22px;border-top:1px solid var(--line);
      position:relative;font-size:14.5px;line-height:1.65}
 ul.findings li:before{content:"";position:absolute;left:0;top:23px;width:7px;
      height:7px;border-radius:50%;background:var(--line)}
 ul.findings li.f-stop:before{background:#9E3B32}
 ul.findings li.f-warn:before{background:#B08445}
 ul.findings li.f-note:before{background:#A9B6AE}
 ul.findings li.f-clear:before{background:var(--accent)}
 ul.findings .what{font-weight:620;margin-right:7px}
 ul.findings .instead{display:block;color:var(--muted);margin-top:5px;
      max-width:72ch}
 .card.plate{padding-bottom:26px}
 .plateart circle.w:hover{stroke:var(--accent);stroke-width:2}
 .plateart circle.w.out{fill-opacity:.1!important;stroke:#9E3B32;
      stroke-width:1.5;stroke-dasharray:2 2}
 .plateart{margin-top:4px;display:flex;justify-content:center}
 .plateart svg circle{transition:opacity .12s ease}
 .plateart svg:hover circle{opacity:.55}
 .plateart svg circle:hover{opacity:1}
 .note{background:var(--card);border:1px solid var(--line);border-radius:14px;
   padding:24px 28px 24px 30px;margin:0 0 28px;box-shadow:var(--shadow);
   position:relative;overflow:hidden}
 .note:before{content:"";position:absolute;left:0;top:0;bottom:0;width:2px;
   background:linear-gradient(180deg,var(--accent-lift),var(--accent))}
 .note .lead{color:var(--ink);font-size:15.5px;margin:0;line-height:1.6;
   font-family:var(--serif);font-size:17px;letter-spacing:-.008em}
 .note ul{margin:16px 0 0;padding:0;list-style:none}
 .note li{position:relative;padding:5px 0 5px 20px;font-size:14.5px;color:var(--body)}
 .note li:before{content:"";position:absolute;left:1px;top:14px;width:4px;height:4px;
   border-radius:50%;background:var(--faint)}
 .note.bad:before{background:linear-gradient(180deg,#A85838,var(--bad))}
 .note.bad .lead{color:var(--bad)}

 /* tables and lists */
 table{border-collapse:collapse;width:100%;font-size:14.5px}
 th{font:600 10px/1 var(--sans);letter-spacing:.17em;text-transform:uppercase;
   color:var(--faint);text-align:left;padding:0 0 14px;border-bottom:1px solid var(--line)}
 td{padding:20px 0;border-bottom:1px solid var(--hair);vertical-align:top}
 tr:last-child td{border-bottom:0}
 td .name{font-family:var(--serif);font-size:20px;color:var(--ink);
   letter-spacing:-.012em;text-decoration:none}
 td .name:hover{color:var(--accent);text-decoration:none}
 .tally{font:11.5px var(--mono);color:var(--faint);letter-spacing:.015em;margin-top:7px}
 .stamp{font:12px var(--mono);color:var(--muted);white-space:nowrap}

 .files{list-style:none;padding:0;margin:0}
 .files li{display:flex;align-items:baseline;gap:14px;padding:13px 14px 13px 0;
   border-bottom:1px solid var(--hair);border-radius:8px;transition:background .15s}
 .files li:hover{background:var(--card);padding-left:14px}
 .files li:last-child{border-bottom:0}
 .files a{font-size:14.5px}
 .files .size{font:11px var(--mono);color:var(--faint);margin-left:auto;
   white-space:nowrap;letter-spacing:.02em}
 .empty{color:var(--faint);font-size:14.5px;font-style:italic;margin:0;padding:10px 0}

 h2.section{font:600 10px/1 var(--sans);letter-spacing:.22em;text-transform:uppercase;
   color:var(--faint);margin:48px 0 18px}

 iframe{width:100%;height:80vh;border:1px solid var(--line);border-radius:14px;
   background:var(--card);box-shadow:var(--shadow)}

 footer{margin-top:84px;padding-top:26px;
   border-top:1px solid var(--line);
   color:var(--faint);font-size:12px;display:flex;gap:11px;flex-wrap:wrap;
   letter-spacing:.02em}
 footer .dot{opacity:.45}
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
        # A part's data is followed by exactly one CRLF before the next
        # boundary, so exactly one comes off. Stripping every trailing
        # newline and hyphen, as this used to, quietly eats the last line of
        # a file that ends in a blank line and the tail of one that ends in
        # "---": the file is then saved a byte or two short of what the
        # person chose, and nothing says so.
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        elif payload.endswith(b"\n"):
            payload = payload[:-1]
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

    def the_plate() -> str:
        """The designed plate, drawn, so it can be checked by eye."""
        where = project.folder / "design" / "plate_map.csv"
        if not where.exists():
            return ""
        try:
            drawing = plate_svg(read_layout(where), "")
        except Exception:
            return ""
        if not drawing:
            return ""
        return (f'<div class="card plate"><h3>The plate</h3>'
                f'<p class="hint">Each compound has its own colour and each '
                f'dose its own depth of it, so a dilution series reads as a '
                f'gradient. Hover a well for what is in it.</p>'
                f'<div class="plateart">{drawing}</div></div>')

    def last_run() -> dict:
        """What the most recent analysis was run on, if there was one."""
        where = project.folder / "analysis" / "last_run.json"
        if not where.exists():
            return {}
        try:
            return json.loads(where.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def leave_wells_out() -> str:
        """Click a well out of the curves and run the whole thing again."""
        run = last_run()
        if not run.get("data"):
            return ""
        source = project.folder / run["data"]
        if not source.exists():
            return ""
        try:
            wells = read_plate(source).data
            if run.get("map"):
                where = project.folder / run["map"]
                if where.exists():
                    wells = apply_layout(wells, read_layout(where))
            if "plate" in wells.columns and wells["plate"].nunique() > 1:
                wells = wells[wells["plate"] == wells["plate"].iloc[0]]
            if "readout" in wells.columns and wells["readout"].notna().any():
                wells = wells[wells["readout"] == wells["readout"].dropna().iloc[0]]
            out = set(run.get("left_out") or [])
            drawing = plate_svg(wells, "", clickable=True, excluded=out)
        except Exception:
            return ""
        if not drawing:
            return ""
        count = len(out)
        return f"""
<div class="card plate pick"><h3>Leave a well out</h3>
<p class="hint">Click any well to drop it from the curves and run the whole
analysis again. Nothing is deleted &mdash; a left-out well still counts in the
quality checks, because a bad well is evidence about the plate even when it is
not evidence about the compound. Every report records which wells were left
out and why it could be undone.</p>
<div class="plateart" id="picker">{drawing}</div>
<form method="post" action="{base}/rerun" id="rerunform">
<input type="hidden" name="left_out" id="leftout"
       value="{html.escape(','.join(sorted(out)))}">
<div class="actions">
 <button id="rerunbtn"{'' if count else ' disabled'}>
  <span id="rerunlabel">{'Run again without ' + str(count) + ' well'
                         + ('s' if count != 1 else '')
                         if count else 'Click a well to leave it out'}</span>
 </button>
 <button type="button" class="quiet" id="clearout"
         {'' if count else 'disabled'}>Put them all back</button>
</div></form></div>
<script>
(function(){{
 var out = new Set({json.dumps(sorted(out))});
 var field = document.getElementById('leftout');
 var go = document.getElementById('rerunbtn');
 var label = document.getElementById('rerunlabel');
 var clear = document.getElementById('clearout');
 function paint(){{
  field.value = Array.from(out).sort().join(',');
  var n = out.size;
  label.textContent = n
    ? 'Run again without ' + n + ' well' + (n === 1 ? '' : 's')
    : 'Click a well to leave it out';
  go.disabled = (n === 0);
  clear.disabled = (n === 0);
 }}
 document.querySelectorAll('#picker circle.w').forEach(function(c){{
  c.addEventListener('click', function(){{
   var w = c.getAttribute('data-well');
   if (out.has(w)) {{ out.delete(w); c.classList.remove('out'); }}
   else {{ out.add(w); c.classList.add('out'); }}
   paint();
  }});
 }});
 clear.addEventListener('click', function(){{
  out.clear();
  document.querySelectorAll('#picker circle.w.out').forEach(function(c){{
   c.classList.remove('out');
  }});
  paint();
 }});
 paint();
}})();
</script>"""

    def the_reading() -> str:
        """The most recent reading, drawn on the same plate."""
        readings = [f for f in project.files("results")
                    if f.suffix.lower() in {".csv", ".tsv", ".txt", ".xlsx"}]
        if not readings:
            return ""
        newest = max(readings, key=lambda f: f.stat().st_mtime)
        try:
            wells = read_plate(newest).data
            column = next((c for c in ("value", "signal", "reading")
                           if c in wells.columns), None)
            if column is None:
                numeric = wells.select_dtypes("number").columns
                column = next((c for c in numeric if c != "well"), None)
            if column is None:
                return ""
            # One plate and one readout at a time, or two numbers would be
            # drawn into the same well and only the last would be seen.
            if "plate" in wells.columns and wells["plate"].nunique() > 1:
                wells = wells[wells["plate"] == wells["plate"].iloc[0]]
            readout = ""
            if "readout" in wells.columns and wells["readout"].notna().any():
                first = wells["readout"].dropna().iloc[0]
                wells = wells[wells["readout"] == first]
                readout = f", {first}"
            drawing = plate_svg(wells.assign(condition="well"), "",
                                value=column)
        except Exception:
            return ""
        if not drawing:
            return ""
        return (f'<div class="card plate"><h3>The reading</h3>'
                f'<p class="hint">{html.escape(newest.name + readout)}, drawn on the '
                f'plate. Dark is a high signal, stretched over the middle '
                f'96 per cent so one bad well cannot flatten the rest. '
                f'Edges, streaks and gradients show up here before any '
                f'number does.</p>'
                f'<div class="plateart">{drawing}</div></div>')

    def before_you_run_it() -> str:
        """What will go wrong, while the compounds are still in the freezer."""
        where = project.folder / "design" / "plate_map.csv"
        if not where.exists():
            return ""
        try:
            checked = preflight(read_layout(where))
        except Exception:
            return ""
        badge = {"stop": "Fix before running",
                 "warn": "Runnable, with changes",
                 "note": "Good to go",
                 "clear": "Good to go"}[checked.worst]
        rows = ""
        for f in checked.ordered:
            rows += (f'<li class="f-{html.escape(f.severity)}">'
                     f'<span class="what">{html.escape(f.about)}</span>'
                     f'<span class="says">{html.escape(f.says)}</span>'
                     + (f'<span class="instead">{html.escape(f.instead)}</span>'
                        if f.instead else "") + '</li>')
        if not rows:
            rows = ('<li class="f-clear"><span class="says">Every check '
                    'passed: the dose ranges can define a curve, the '
                    'combination matrix has its single-agent arms, the '
                    'controls are numerous enough and spread out, and nothing '
                    'sits on the plate edge.</span></li>')
        return (f'<div class="card flight {checked.worst}">'
                f'<div class="flighthead"><h3>Before you run it</h3>'
                f'<span class="verdict">{html.escape(badge)}</span></div>'
                f'<p class="hint">{html.escape(checked.verdict)} These are the '
                f'things that ruin a plate quietly &mdash; checked now, while '
                f'the compounds are still in the freezer.</p>'
                f'<ul class="findings">{rows}</ul></div>')

    base = f"/p/{quote(project.name)}"
    if tab == "design":
        inner = f"""
{before_you_run_it()}
{the_plate()}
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
{the_reading()}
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
        inner = (f"{viewer}{leave_wells_out()}"
                 f"<h2 class=\"section\">Every file from the analysis</h2>"
                 f"{listing('analysis')}")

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
        try:
            design = build_design(plan)
        except DesignError as trouble:
            # The plan cannot be turned into a plate. Say why in the words the
            # design engine used, keep what was understood, and write nothing.
            return self._go(self._back(
                self.path, [str(trouble)] + notes, "design", bad=True))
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
        # Check the plate before anybody pipettes into it.
        checked = preflight(read_layout(folder / "plate_map.csv"))
        if len(checked.findings):
            _excel(folder / "plate_layout.xlsx",
                   {"Plate map": design.as_grid(),
                    "Every well": design.wells,
                    "Before you run it": checked.table()})
        else:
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

    def _do_rerun(self, project: Project, fields: dict, files: dict):
        """Run the last analysis again, without the wells that were clicked."""
        where = project.folder / "analysis" / "last_run.json"
        if not where.exists():
            return self._go(self._back(
                self.path, ["There is no earlier analysis to run again."],
                "analysis", bad=True))
        run = json.loads(where.read_text(encoding="utf-8"))
        data_path = project.folder / run["data"]
        map_path = project.folder / run["map"] if run.get("map") else None
        if not data_path.exists():
            return self._go(self._back(
                self.path,
                [f"The file that analysis was run on, {data_path.name}, is no "
                 f"longer in this project."], "analysis", bad=True))

        # Hand the same files back to the ordinary analysis, by path rather
        # than by name and bytes, so running it again ten times leaves one
        # copy of the reading on disk and not ten. One code path, so a re-run
        # and a first run cannot drift apart and give two different numbers.
        here = {"data": data_path}
        if map_path and map_path.exists():
            here["map"] = map_path
        return self._do_analyse(project, {
            "exclude": "1" if run.get("exclude_flagged") else "",
            "left_out": fields.get("left_out", ""),
        }, {}, already_here=here)

    def _do_analyse(self, project: Project, fields: dict, files: dict,
                    already_here: dict | None = None):
        """Analyse a reading.

        `files` are newly uploaded. `already_here` are files this project has
        saved before, passed by path, so running the same analysis again does
        not leave another copy of the same reading on disk every time.
        """
        already_here = already_here or {}
        if "data" not in files and "data" not in already_here:
            raise PlateReadError("No reading file was chosen.")
        data_path = (already_here["data"] if "data" in already_here
                     else project.put("results", files["data"][0],
                                      files["data"][1]))
        plate = read_plate(data_path)
        wells = plate.data
        map_name = "none"
        map_path = None
        if "map" in already_here:
            map_path = already_here["map"]
        elif "map" in files:
            map_path = project.put("results", files["map"][0], files["map"][1])
        if map_path is not None:
            map_name = map_path.name
            wells = apply_layout(wells, read_layout(map_path))

        # Wells the person has clicked out of the analysis. They are dropped
        # from the curves but kept in the quality checks, because a bad well
        # is evidence about the plate even when it is not evidence about the
        # compound.
        left_out = {w.strip().upper()
                    for w in str(fields.get("left_out", "")).split(",")
                    if w.strip()}
        checks = check_all(wells)
        if left_out:
            wells = wells[~wells["well"].astype(str).str.upper().isin(left_out)]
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
        write_report(report, wells=wells, source=data_path.name, checks=checks,
                     fits=fits, synergies=synergies,
                     settings={"anyplate version": __version__,
                               "project": project.name,
                               "data file": data_path.name,
                               "plate map": map_name,
                               "file read as": plate.layout,
                               "plate size": plate.plate_size or "not recognised",
                               "flagged wells excluded": bool(fields.get("exclude")),
                               "wells left out by hand": (
                                   ", ".join(sorted(left_out)) if left_out
                                   else "none"),
                               "run on": "this computer, offline"})

        # Remember what this analysis was run on, so wells can be left out
        # and the whole thing run again without re-choosing the files.
        (out / "last_run.json").write_text(json.dumps({
            "data": str(data_path.relative_to(project.folder)),
            "map": (str(map_path.relative_to(project.folder))
                    if map_path is not None else None),
            "exclude_flagged": bool(fields.get("exclude")),
            "left_out": sorted(left_out),
        }, indent=1), encoding="utf-8")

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

        parts = [f"{len(wells)} wells read from {data_path.name}."]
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
