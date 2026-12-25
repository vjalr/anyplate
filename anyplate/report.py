"""Draw the plates and curves, and write a report you can keep.

The report is a single HTML file with the pictures inside it, so it opens on
any computer with no internet and nothing else installed. It records every
setting used, which is the part that makes an analysis reproducible six
months later when someone asks how you got that number.
"""

from __future__ import annotations

import base64
import json
import datetime as dt
import html
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import __version__
from .fit import curve_points
from .read import index_to_row_label

INK = "#15191B"
MUTED = "#7B8489"
PAPER = "#FAF8F4"
LINE = "#E7E2D9"
SERIES = ["#8A4F33", "#4E6B5F", "#5F574D", "#A8743F", "#3F5C6B", "#7C5C7E"]
ACCENT = "#8A6A45"
DEEP = "#1F4D3F"
FAINT = "#A8AFB3"
HAIR = "#F0ECE4"
SERIF = ('"Iowan Old Style","Palatino Linotype",Palatino,'
         '"Book Antiqua",Georgia,serif')
VERDICT_COLOUR = {"pass": "#4E6B5F", "warn": "#B07C2A", "fail": "#A8453A"}


def _style(axes) -> None:
    axes.set_facecolor(PAPER)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(LINE)
    axes.tick_params(colors=MUTED, labelsize=9)
    axes.xaxis.label.set_color(INK)
    axes.yaxis.label.set_color(INK)
    axes.title.set_color(INK)


def _as_png(figure) -> str:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=140, bbox_inches="tight",
                   facecolor=PAPER)
    plt.close(figure)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def plate_heatmap(data: pd.DataFrame, plate: str, column: str = "value"):
    """A picture of the plate, so a bad edge or a bad well is obvious."""
    one = data[data["plate"] == plate]
    rows = int(one["row"].max()) + 1
    cols = int(one["col"].max())
    grid = np.full((rows, cols), np.nan)
    for _, well in one.iterrows():
        grid[int(well["row"]), int(well["col"]) - 1] = well[column]

    figure, axes = plt.subplots(figsize=(min(1 + cols * 0.42, 13), 1 + rows * 0.42))
    image = axes.imshow(grid, cmap="YlGnBu_r", aspect="equal")
    axes.set_xticks(range(cols), [str(c + 1) for c in range(cols)], fontsize=7)
    axes.set_yticks(range(rows), [index_to_row_label(r) for r in range(rows)], fontsize=7)
    axes.set_title(f"{plate} · {column}", fontsize=11, pad=10)
    axes.tick_params(colors=MUTED, length=0)
    for side in axes.spines.values():
        side.set_color(LINE)
    bar = figure.colorbar(image, ax=axes, shrink=0.8)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    bar.outline.set_edgecolor(LINE)
    return figure


def dose_response_plot(data: pd.DataFrame, fits: pd.DataFrame,
                       response: str = "normalised"):
    """Every condition's points and fitted curve on one pair of axes."""
    figure, axes = plt.subplots(figsize=(7.2, 4.6))
    _style(axes)
    samples = data[data.get("role", "sample") == "sample"]

    for number, (condition, group) in enumerate(samples.groupby("condition", dropna=True)):
        colour = SERIES[number % len(SERIES)]
        doses = group["dose"].to_numpy(dtype=float)
        values = group[response].to_numpy(dtype=float)
        usable = np.isfinite(doses) & np.isfinite(values) & (doses > 0)

        summary = (group[usable].groupby("dose")[response]
                   .agg(["mean", "std", "count"]).reset_index())
        axes.errorbar(summary["dose"], summary["mean"],
                      yerr=summary["std"].fillna(0), fmt="o", markersize=5,
                      color=colour, ecolor=colour, elinewidth=1, capsize=2.5,
                      alpha=0.9, label=str(condition), zorder=3)

        row = fits[fits["condition"] == str(condition)]
        if len(row) and np.isfinite(row.iloc[0].get("ic50", np.nan)):
            x, y = curve_points(row.iloc[0], doses[usable])
            if len(x):
                axes.plot(x, y, color=colour, linewidth=1.8, alpha=0.85, zorder=2)

    axes.set_xscale("log")
    axes.axhline(50, color=LINE, linewidth=1, linestyle="--", zorder=1)
    axes.set_xlabel("Dose")
    axes.set_ylabel("Response (% of untreated)")
    axes.set_title("Dose-response", fontsize=12, pad=10)
    legend = axes.legend(frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(INK)
    return figure


# ---------------------------------------------------------------- the report

def synergy_heatmap(result, model: str = "Bliss"):
    """The synergy surface, red for synergy and blue for antagonism.

    The colour scale is deliberately symmetric about zero so that a surface
    with no interaction looks blank rather than looking like a result.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    grid = result.delta[model]
    figure, axes = plt.subplots(
        figsize=(1.0 + 0.62 * len(result.doses_second),
                 1.0 + 0.62 * len(result.doses_first)))
    limit = float(np.nanmax(np.abs(grid))) if np.isfinite(grid).any() else 1.0
    limit = max(limit, 1.0)
    mesh = axes.imshow(grid, cmap="RdBu_r", origin="lower", aspect="auto",
                       norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit))
    axes.set_xticks(range(len(result.doses_second)),
                    [f"{d:g}" for d in result.doses_second], fontsize=8)
    axes.set_yticks(range(len(result.doses_first)),
                    [f"{d:g}" for d in result.doses_first], fontsize=8)
    axes.set_xlabel(f"{result.second} ({result.unit_second})", fontsize=9)
    axes.set_ylabel(f"{result.first} ({result.unit_first})", fontsize=9)
    axes.set_title(f"{model} synergy score", fontsize=10)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if np.isfinite(grid[i, j]):
                axes.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                          fontsize=7.5,
                          color="#fff" if abs(grid[i, j]) > limit * 0.6 else INK)
    figure.colorbar(mesh, ax=axes, shrink=.85, label="points of effect")
    figure.tight_layout()
    return figure


def _table(frame: pd.DataFrame, highlight: str | None = None) -> str:
    head = "".join(f"<th>{html.escape(str(column))}</th>" for column in frame.columns)
    body = []
    for _, row in frame.iterrows():
        cells = []
        for column in frame.columns:
            value = row[column]
            if isinstance(value, float):
                text = "" if pd.isna(value) else (f"{value:,.3g}")
            else:
                text = "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)
            colour = ""
            if highlight and column == highlight and text in VERDICT_COLOUR:
                colour = f' style="color:{VERDICT_COLOUR[text]};font-weight:600"'
            cells.append(f"<td{colour}>{html.escape(text)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def write_report(path: str | Path, *, wells: pd.DataFrame, source: str,
                 checks: list, fits: pd.DataFrame | None = None,
                 settings: dict | None = None,
                 synergies: list | None = None) -> Path:
    """Write the whole analysis into one HTML file."""
    path = Path(path)
    settings = settings or {}

    pictures = []
    for plate in wells["plate"].unique():
        pictures.append(("Plate reading", _as_png(plate_heatmap(wells, plate))))
        if "normalised" in wells.columns:
            pictures.append(("Normalised", _as_png(
                plate_heatmap(wells, plate, "normalised"))))

    plot_html = ""
    if fits is not None and len(fits) and "dose" in wells.columns:
        label = ("Response (% of untreated)" if "normalised" in wells.columns
                 else "Reading")
        plot_html = interactive_dose_response(
            dose_response_series(wells, fits), label)

    check_rows = pd.concat([report.as_table() for report in checks]) if checks else pd.DataFrame()
    worst = "pass"
    for report in checks:
        if report.verdict == "fail":
            worst = "fail"
            break
        if report.verdict == "warn":
            worst = "warn"

    verdict_text = {"pass": "All checks passed",
                    "warn": "Passed with warnings - read them before using these numbers",
                    "fail": "A check failed - do not use these numbers"}[worst]

    fit_html = ""
    if fits is not None and len(fits):
        shown = fits.rename(columns={
            "n_points": "points", "ic50": "IC50", "ic50_low": "IC50 low",
            "ic50_high": "IC50 high", "hill": "Hill slope", "r_squared": "R2"})
        fit_html = f"<h2>Dose-response</h2>{plot_html}{_table(shown)}"

    synergy_html = ""
    if synergies:
        blocks = []
        for result in synergies:
            pieces = "".join(
                f'<figure><img alt="{html.escape(model)} synergy" '
                f'src="data:image/png;base64,{_as_png(synergy_heatmap(result, model))}">'
                f'</figure>'
                for model in result.delta if np.isfinite(result.delta[model]).any())
            notes = "".join(f"<li>{html.escape(note)}</li>" for note in result.notes)
            blocks.append(
                f"<h3>{html.escape(result.label)}</h3>"
                f"{_table(result.summary().drop(columns=['combination']))}"
                f"<div class='grid'>{pieces}</div>"
                + (f"<ul class='notes'>{notes}</ul>" if notes else ""))
        synergy_html = (
            "<h2>Combination synergy</h2>"
            "<p class='sub'>Positive is synergy, negative is antagonism, and "
            "scores are points of effect. The models disagree by design: they "
            "ask different questions, so a combination that only one of them "
            "calls synergistic is a weaker claim than one they all agree on.</p>"
            + "".join(blocks))

    settings_rows = pd.DataFrame(
        [{"setting": key, "value": str(value)} for key, value in settings.items()])

    images = "".join(
        f'<figure><img alt="{html.escape(title)}" '
        f'src="data:image/png;base64,{png}"></figure>'
        for title, png in pictures)

    document = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>anyplate report - {html.escape(Path(source).name)}</title>
<style>
 html{{-webkit-font-smoothing:antialiased}}
 body{{background:{PAPER};color:#3C4347;
      font:400 15.5px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
      max-width:940px;margin:0 auto;padding:56px 32px 96px}}
 h1{{font-family:{SERIF};font-weight:400;font-size:34px;line-height:1.15;
      color:{INK};margin:0 0 6px;letter-spacing:-.012em}}
 h2{{font:600 13px/1 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
      letter-spacing:.14em;text-transform:uppercase;color:{FAINT};
      margin:46px 0 16px;padding:0;border:0}}
 h3{{font-family:{SERIF};font-weight:400;font-size:20px;color:{INK};
      margin:26px 0 8px}}
 .sub{{color:{MUTED};margin:0 0 22px;font-size:15px}}
 .verdict{{display:inline-block;padding:9px 18px;border-radius:999px;
      font:600 13px/1.4 inherit;color:#fff;
      background:{VERDICT_COLOUR[worst]};margin-bottom:10px;
      letter-spacing:.01em}}
 table{{border-collapse:collapse;width:100%;font-size:14.5px;margin:10px 0}}
 th{{text-align:left;font:600 10.5px/1 inherit;letter-spacing:.14em;
      text-transform:uppercase;color:{FAINT};padding:0 12px 11px 0;
      border-bottom:1px solid {LINE}}}
 td{{text-align:left;padding:13px 12px 13px 0;border-bottom:1px solid {HAIR};
      vertical-align:top}}
 tr:last-child td{{border-bottom:0}}
 figure{{margin:22px 0}}
 img{{max-width:100%;border:1px solid {LINE};border-radius:10px;background:#fff}}
 footer{{margin-top:56px;color:{FAINT};font-size:12.5px;
      border-top:1px solid {LINE};padding-top:20px;line-height:1.7}}
 code{{background:{HAIR};padding:2px 6px;border-radius:5px;
      font:13px ui-monospace,"SF Mono",Menlo,monospace}}
 .plotbox{{border:1px solid {LINE};border-radius:12px;padding:20px 22px 14px;
      margin:22px 0;background:#fff;
      box-shadow:0 1px 2px rgba(21,25,27,.03),0 8px 24px -16px rgba(21,25,27,.10)}}
 .plothead{{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:6px}}
 .plothead .hint{{color:{MUTED};font-size:12.5px}}
 .plotbtns{{margin-left:auto;display:flex;gap:6px}}
 .plotbtns button{{border:1px solid {LINE};background:{PAPER};color:{INK};
      border-radius:6px;padding:4px 10px;font:500 12px/1 inherit;cursor:pointer}}
 .plotbtns button:hover{{border-color:{DEEP};color:{DEEP}}}
 #ap-plot{{width:100%;height:auto;display:block}}
 #ap-legend{{list-style:none;margin:6px 0 0;padding:0;display:flex;flex-wrap:wrap;gap:4px 14px}}
 #ap-legend li{{display:flex;align-items:center;gap:6px;cursor:pointer;
      font-size:13px;padding:3px 6px;border-radius:6px;user-select:none}}
 #ap-legend li:hover{{background:{PAPER}}}
 #ap-legend li.off{{opacity:.38}}
 #ap-legend li.off .swatch{{background:{MUTED}!important}}
 #ap-legend .swatch{{width:11px;height:11px;border-radius:50%;border:0;padding:0;
      flex:none;cursor:pointer}}
 #ap-legend .only{{border:0;background:none;color:{MUTED};font:inherit;font-size:11px;
      cursor:pointer;text-decoration:underline;padding:0 2px}}
 #ap-legend .only:hover{{color:{DEEP}}}
 .grid{{display:flex;flex-wrap:wrap;gap:10px}}
 .grid figure{{margin:0;flex:0 0 auto}}
 .grid img{{max-width:330px;height:auto}}
 ul.notes{{color:{MUTED};font-size:13.5px;padding-left:18px}}
</style></head><body>
<h1>Plate analysis</h1>
<p class="sub">{html.escape(Path(source).name)} &middot;
 {len(wells)} wells &middot; {wells['plate'].nunique()} plate(s) &middot;
 {dt.datetime.now().strftime('%d %B %Y, %H:%M')}</p>
<div class="verdict">{html.escape(verdict_text)}</div>

<h2>Quality checks</h2>
{_table(check_rows, highlight="verdict") if len(check_rows) else "<p>No checks were run.</p>"}
{fit_html}
{synergy_html}

<h2>Pictures</h2>
{images}

<h2>Exactly what was done</h2>
{_table(settings_rows) if len(settings_rows) else ""}

<footer>
Made by <strong>anyplate {__version__}</strong>, which ran on this computer.
No data was sent anywhere.<br>
Curves are the four-parameter logistic
<code>y = bottom + (top - bottom) / (1 + (dose/IC50)^hill)</code>,
the same equation GraphPad Prism and the R drc package use, so the numbers
can be checked against either.<br>
Synergy uses HSA, Bliss (1939), Loewe (1953) and ZIP (Yadav et al. 2015);
sensitivity scores use DSS (Yadav et al. 2014).
</footer>
</body></html>"""

    path.write_text(document, encoding="utf-8")
    return path


# ------------------------------------------------- the interactive plot

def dose_response_series(data: pd.DataFrame, fits: pd.DataFrame,
                         response: str = "normalised") -> list[dict]:
    """Pull out each condition's points and fitted curve as plain numbers.

    Kept separate from the drawing so the same data can go to a picture, to
    a page you can click on, or to a file.
    """
    samples = data[data.get("role", "sample") == "sample"]
    keys = ["condition"]
    split_readouts = "readout" in samples.columns and samples["readout"].nunique() > 1
    if split_readouts:
        keys.append("readout")

    series = []
    for number, (key, group) in enumerate(samples.groupby(keys, dropna=True)):
        parts = key if isinstance(key, tuple) else (key,)
        condition = str(parts[0])
        readout = str(parts[1]) if len(parts) > 1 else ""
        name = f"{condition} ({readout})" if readout else condition

        doses = group["dose"].to_numpy(dtype=float)
        values = group[response].to_numpy(dtype=float)
        usable = np.isfinite(doses) & np.isfinite(values) & (doses > 0)
        if not usable.any():
            continue
        summary = (group[usable].groupby("dose")[response]
                   .agg(["mean", "std", "count"]).reset_index())

        row = fits[fits["condition"] == condition]
        if readout and "readout" in fits.columns:
            row = row[row["readout"] == readout]
        curve = {"x": [], "y": []}
        ic50 = None
        if len(row) and np.isfinite(row.iloc[0].get("ic50", np.nan)):
            x, y = curve_points(row.iloc[0], doses[usable])
            curve = {"x": [round(float(v), 8) for v in x],
                     "y": [round(float(v), 3) for v in y]}
            ic50 = float(row.iloc[0]["ic50"])

        series.append({
            "name": name,
            "condition": condition,
            "readout": readout,
            "colour": SERIES[number % len(SERIES)],
            "points": [{"dose": round(float(d), 8),
                        "mean": round(float(m), 3),
                        "sd": round(float(s), 3) if np.isfinite(s) else 0.0,
                        "n": int(c)}
                       for d, m, s, c in zip(summary["dose"], summary["mean"],
                                             summary["std"].fillna(0),
                                             summary["count"])],
            "curve": curve,
            "ic50": None if ic50 is None else round(ic50, 6),
        })
    return series


def interactive_dose_response(series: list[dict], response_label: str) -> str:
    """A dose-response plot you can click compounds in and out of.

    One figure that serves every purpose: the whole screen at once, one
    compound alone for a figure, or whatever subset makes the point -- with
    nothing re-run and no plotting library, because the report has to open on
    a machine with no internet.

    The script below is kept as a plain template rather than an f-string.
    JavaScript is mostly braces, and doubling every one of them to satisfy
    Python is a reliable way to introduce a bug nobody can see.
    """
    if not series:
        return ""

    legend = "".join(
        f'<li data-index="{index}"><button class="swatch" style="background:'
        f'{item["colour"]}"></button><span class="nm">{html.escape(item["name"])}</span>'
        f'<button class="only" title="Show only this one">only</button></li>'
        for index, item in enumerate(series))

    tokens = {
        "__PAYLOAD__": json.dumps(series).replace("</", "<\\/"),
        "__LEGEND__": legend,
        "__YLABEL__": json.dumps(response_label),
        "__INK__": INK, "__MUTED__": MUTED, "__LINE__": LINE, "__PAPER__": PAPER,
    }
    block = _PLOT_TEMPLATE
    for token, value in tokens.items():
        block = block.replace(token, value)
    return block


_PLOT_TEMPLATE = """
<div class="plotbox">
  <div class="plothead">
    <strong>Dose-response</strong>
    <span class="hint">Click a compound to hide it. Click &ldquo;only&rdquo; to isolate one.</span>
    <span class="plotbtns"><button id="ap-all">Show all</button>
    <button id="ap-none">Hide all</button></span>
  </div>
  <svg id="ap-plot" viewBox="0 0 760 420" role="img" aria-label="Dose-response curves"></svg>
  <ul id="ap-legend">__LEGEND__</ul>
</div>
<script>
(function(){
const DATA = __PAYLOAD__;
const YLABEL = __YLABEL__;
const COL = {ink:'__INK__', muted:'__MUTED__', line:'__LINE__', paper:'__PAPER__'};
const hidden = new Set();
const svg = document.getElementById('ap-plot');
const NS = 'http://www.w3.org/2000/svg';
const L = 66, R = 18, T = 18, B = 52, W = 760, H = 420;

function el(name, attrs){
  const node = document.createElementNS(NS, name);
  for (const key in attrs) node.setAttribute(key, attrs[key]);
  return node;
}
function text(x, y, value, fill, size, anchor){
  const node = el('text', {x:x, y:y, fill:fill, 'font-size':size, 'text-anchor':anchor||'middle'});
  node.textContent = value;
  return node;
}

function draw(){
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  const live = DATA.filter(function(_, i){ return !hidden.has(i); });

  let xs = [], ys = [];
  live.forEach(function(s){
    s.points.forEach(function(p){ xs.push(p.dose); ys.push(p.mean + p.sd, p.mean - p.sd); });
    s.curve.x.forEach(function(v){ xs.push(v); });
    s.curve.y.forEach(function(v){ ys.push(v); });
  });
  if (!xs.length){
    svg.appendChild(text(W/2, H/2, 'Nothing selected', COL.muted, 14));
    return;
  }

  const lx = xs.filter(function(v){ return v > 0; }).map(Math.log10);
  let x0 = Math.min.apply(null, lx), x1 = Math.max.apply(null, lx);
  if (x1 - x0 < 0.5){ x0 -= 0.5; x1 += 0.5; }
  let y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys);
  const pad = (y1 - y0) * 0.08 || 5;
  y0 -= pad; y1 += pad;
  const X = function(v){ return L + (Math.log10(v) - x0) / (x1 - x0) * (W - L - R); };
  const Y = function(v){ return H - B - (v - y0) / (y1 - y0) * (H - T - B); };

  for (let t = Math.ceil(x0); t <= Math.floor(x1); t++){
    const x = X(Math.pow(10, t));
    svg.appendChild(el('line', {x1:x, y1:T, x2:x, y2:H-B, stroke:COL.line, 'stroke-width':1}));
    svg.appendChild(text(x, H-B+18, (t >= -3 && t <= 4) ? String(Math.pow(10, t)) : '1e'+t,
                         COL.muted, 11));
  }
  const step = Math.max(10, Math.round((y1 - y0) / 5 / 10) * 10);
  for (let v = Math.ceil(y0/step)*step; v <= y1; v += step){
    const y = Y(v);
    svg.appendChild(el('line', {x1:L, y1:y, x2:W-R, y2:y, stroke:COL.line, 'stroke-width':1}));
    svg.appendChild(text(L-9, y+4, String(v), COL.muted, 11, 'end'));
  }
  if (y0 < 50 && y1 > 50){
    svg.appendChild(el('line', {x1:L, y1:Y(50), x2:W-R, y2:Y(50), stroke:COL.muted,
                                'stroke-width':1, 'stroke-dasharray':'4 4'}));
  }
  svg.appendChild(text((L + W - R)/2, H-10, 'Dose', COL.ink, 12));
  const mid = (T + H - B) / 2;
  const ylab = text(16, mid, YLABEL, COL.ink, 12);
  ylab.setAttribute('transform', 'rotate(-90 16 ' + mid + ')');
  svg.appendChild(ylab);

  live.forEach(function(s){
    if (s.curve.x.length > 1){
      let d = '';
      for (let i = 0; i < s.curve.x.length; i++){
        d += (i ? 'L' : 'M') + X(s.curve.x[i]).toFixed(1) + ' ' + Y(s.curve.y[i]).toFixed(1) + ' ';
      }
      svg.appendChild(el('path', {d:d, fill:'none', stroke:s.colour, 'stroke-width':2,
                                  'stroke-linejoin':'round', opacity:0.9}));
    }
    s.points.forEach(function(p){
      if (p.sd > 0){
        svg.appendChild(el('line', {x1:X(p.dose), y1:Y(p.mean - p.sd), x2:X(p.dose),
                                    y2:Y(p.mean + p.sd), stroke:s.colour,
                                    'stroke-width':1.2, opacity:0.75}));
        [p.mean - p.sd, p.mean + p.sd].forEach(function(v){
          svg.appendChild(el('line', {x1:X(p.dose)-3, y1:Y(v), x2:X(p.dose)+3, y2:Y(v),
                                      stroke:s.colour, 'stroke-width':1.2, opacity:0.75}));
        });
      }
      const dot = el('circle', {cx:X(p.dose), cy:Y(p.mean), r:4, fill:s.colour,
                                stroke:COL.paper, 'stroke-width':1});
      const tip = document.createElementNS(NS, 'title');
      tip.textContent = s.name + '  dose ' + p.dose + '  ' + p.mean.toFixed(1)
        + (p.sd ? ' \\u00b1 ' + p.sd.toFixed(1) : '') + '  (n=' + p.n + ')';
      dot.appendChild(tip);
      svg.appendChild(dot);
    });
  });
}

function paint(){
  const items = document.querySelectorAll('#ap-legend li');
  for (let i = 0; i < items.length; i++){
    items[i].classList.toggle('off', hidden.has(+items[i].dataset.index));
  }
  draw();
}

document.querySelectorAll('#ap-legend li').forEach(function(li){
  const i = +li.dataset.index;
  li.querySelector('.only').addEventListener('click', function(e){
    e.stopPropagation();
    hidden.clear();
    DATA.forEach(function(_, j){ if (j !== i) hidden.add(j); });
    paint();
  });
  li.addEventListener('click', function(){
    if (hidden.has(i)) hidden.delete(i); else hidden.add(i);
    paint();
  });
});
document.getElementById('ap-all').addEventListener('click', function(){ hidden.clear(); paint(); });
document.getElementById('ap-none').addEventListener('click', function(){
  DATA.forEach(function(_, j){ hidden.add(j); });
  paint();
});
paint();
})();
</script>
"""
