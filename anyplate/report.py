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
from .plateview import plate_svg
from .fit import curve_points
from .read import index_to_row_label

INK = "#101417"
MUTED = "#78828A"
PAPER = "#FBF9F6"
LINE = "#E8E2D8"
SERIES = ["#8A4F33", "#4E6B5F", "#5F574D", "#A8743F", "#3F5C6B", "#7C5C7E"]
ACCENT = "#8A6A45"
MODELS_ORDER = ("HSA", "Bliss", "Loewe", "ZIP")
DEEP = "#1B443A"
FAINT = "#A9B2B8"
HAIR = "#F2EDE5"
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


def _table(frame: pd.DataFrame, highlight: str | None = None,
           flag_rows: set | None = None, index_of=None) -> str:
    head = "".join(f"<th>{html.escape(str(column))}</th>" for column in frame.columns)
    body = []
    for position, (_, row) in enumerate(frame.iterrows()):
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
        doubted = bool(flag_rows is not None and index_of is not None
                       and index_of[position] in flag_rows)
        body.append(f'<tr{" class=\"doubted\"" if doubted else ""}>'
                    + "".join(cells) + "</tr>")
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
        # A fit anyplate does not trust must not sit in the table looking like
        # one it does. The note explaining why has always been written, in the
        # eleventh column of a wide table, where it reads as a footnote beside
        # an IC50 printed in the same weight as every other. Someone skimming
        # the report takes the number. So the warning comes first, in plain
        # words, above the table, and the rows it concerns are marked.
        doubted = fits[fits["note"].notna() & (fits["note"].astype(str) != "")] \
            if "note" in fits.columns else fits.iloc[0:0]
        banner = ""
        if len(doubted):
            items = "".join(
                f"<li><strong>{html.escape(str(row['condition']))}</strong> "
                f"{html.escape(str(row['note']))}</li>"
                for _, row in doubted.iterrows())
            how_many = (f"{len(doubted)} of these {len(fits)} curves are"
                        if len(doubted) > 1 else "One of these curves is")
            if len(doubted) == len(fits):
                how_many = ("This curve is" if len(fits) == 1
                            else f"All {len(fits)} of these curves are")
            banner = (f'<div class="doubt"><p class="doubthead">{how_many} '
                      f'not to be trusted as they stand.</p><ul>{items}</ul>'
                      f'<p class="doubtfoot">The numbers are still printed '
                      f'below, because hiding them would only move the '
                      f'problem. Do not quote them without reading the '
                      f'reason.</p></div>')

        marked = fits.copy()
        if len(doubted):
            marked.insert(0, "", ["!" if bad else ""
                                  for bad in fits.index.isin(doubted.index)])
        shown = marked.rename(columns={
            "n_points": "points", "ic50": "IC50", "ic50_low": "IC50 low",
            "ic50_high": "IC50 high", "hill": "Hill slope", "r_squared": "R2"})
        fit_html = (f"<h2>Dose-response</h2>{banner}{plot_html}"
                    f"{_table(shown, flag_rows=set(doubted.index) if len(doubted) else None, index_of=fits.index)}")

    synergy_html = ""
    if synergies:
        tables = "".join(
            f"<h3>{html.escape(one.label)}</h3>"
            + _table(one.summary().drop(columns=["combination"]))
            + ("<ul class='notes'>"
               + "".join(f"<li>{html.escape(note)}</li>" for note in one.notes)
               + "</ul>" if one.notes else "")
            for one in synergies)
        synergy_html = (
            "<h2>Combination synergy</h2>"
            "<p class='sub'>Positive is synergy, negative is antagonism, and "
            "scores are points of effect. The models disagree by design: they "
            "ask different questions, so a combination only one of them calls "
            "synergistic is a weaker claim than one they all agree on.</p>"
            + interactive_synergy(synergies) + tables)

    methods = methods_text(wells, checks, fits, synergies, settings)
    methods_html = (
        "<h2>Methods, for the write-up</h2>"
        "<p class='sub'>Written from this run, so the numbers cannot drift "
        "away from the figures above. A draft to edit, not a claim to paste "
        "unread.</p>"
        "<div class='plotbox'><p id='ap-methods' style='margin:0 0 12px'>"
        + html.escape(methods) + "</p>"
        "<div class='plotbtns' style='margin:0'>"
        "<button onclick=\"navigator.clipboard &amp;&amp; "
        "navigator.clipboard.writeText("
        "document.getElementById('ap-methods').textContent).then("
        "function(){this.textContent='Copied';}.bind(this))\">Copy</button>"
        "</div></div>"
        "<h3>References</h3><ul class='notes'>"
        + "".join(f"<li>{html.escape(one)}</li>" for one in REFERENCES)
        + "</ul>")

    settings_rows = pd.DataFrame(
        [{"setting": key, "value": str(value)} for key, value in settings.items()])

    images = ""
    if "condition" in wells.columns and wells["condition"].notna().any():
        # The layout itself, drawn as a plate. A reader checking the work wants
        # to see where the controls sat and which way the series ran, and no
        # heatmap of the signal shows that.
        drawn = plate_svg(wells, "")
        if drawn:
            images += (f'<figure class="layout">{drawn}'
                       f'<figcaption>What was in each well. Colour is the '
                       f'compound, depth of colour the dose.</figcaption>'
                       f'</figure>')
    images += "".join(
        f'<figure><img alt="{html.escape(title)}" '
        f'src="data:image/png;base64,{png}"></figure>'
        for title, png in pictures)

    document = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>anyplate report - {html.escape(Path(source).name)}</title>
<style>
 html{{-webkit-font-smoothing:antialiased;-moz-osx-font-smoothing:grayscale;
      text-rendering:optimizeLegibility}}
 body{{color:#434B50;font-variant-numeric:tabular-nums;
      background:radial-gradient(1200px 600px at 18% -8%,#FFFDFA 0%,transparent 62%),
                 radial-gradient(900px 520px at 92% 4%,#F6F2EC 0%,transparent 58%),
                 {PAPER};background-attachment:fixed;
      font:400 15.5px/1.7 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
      max-width:960px;margin:0 auto;padding:72px 36px 120px}}
 h1{{font-family:{SERIF};font-weight:400;font-size:42px;line-height:1.1;
      color:{INK};margin:0 0 10px;letter-spacing:-.026em}}
 h2{{font:600 10px/1 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
      letter-spacing:.22em;text-transform:uppercase;color:{FAINT};
      margin:56px 0 18px;padding:0;border:0}}
 h3{{font-family:{SERIF};font-weight:400;font-size:21px;color:{INK};
      margin:32px 0 10px;letter-spacing:-.014em}}
 .sub{{color:{MUTED};margin:0 0 26px;font-size:16px;max-width:60ch;line-height:1.65}}
 .verdict{{display:inline-block;padding:11px 22px;border-radius:999px;
      font:600 13px/1.4 inherit;color:#fff;
      background:{VERDICT_COLOUR[worst]};margin-bottom:12px;letter-spacing:.015em;
      box-shadow:0 1px 2px rgba(16,20,23,.12),0 8px 20px -12px rgba(16,20,23,.5)}}
 table{{border-collapse:collapse;width:100%;font-size:14.5px;margin:10px 0}}
 th{{text-align:left;font:600 10px/1 inherit;letter-spacing:.17em;
      text-transform:uppercase;color:{FAINT};padding:0 14px 13px 0;
      border-bottom:1px solid {LINE}}}
 td{{text-align:left;padding:17px 14px 17px 0;border-bottom:1px solid {HAIR};
      vertical-align:top}}
 tbody tr:hover td{{background:rgba(255,255,255,.6)}}
 tr:last-child td{{border-bottom:0}}
 figure{{margin:22px 0}}
 img{{max-width:100%;border:1px solid {LINE};border-radius:12px;background:#fff;
      box-shadow:0 1px 1px rgba(16,20,23,.025),0 18px 36px -28px rgba(16,20,23,.3)}}
 footer{{margin-top:84px;color:{FAINT};font-size:12px;letter-spacing:.015em;
      border-top:1px solid {LINE};padding-top:26px;line-height:1.85}}
 code{{background:{HAIR};padding:2px 6px;border-radius:5px;
      font:13px ui-monospace,"SF Mono",Menlo,monospace}}
 .plotbox{{border:1px solid {LINE};border-radius:14px;padding:26px 28px 18px;
      margin:26px 0;background:#fff;
      box-shadow:0 1px 1px rgba(16,20,23,.025),0 4px 10px -6px rgba(16,20,23,.08),
                 0 22px 44px -32px rgba(16,20,23,.22)}}
 .plothead{{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:6px}}
 .plothead .hint{{color:{MUTED};font-size:12.5px}}
 .plotbtns{{margin-left:auto;display:flex;gap:6px}}
 .plotbtns button{{border:1px solid {LINE};background:#fff;color:{INK};
      border-radius:8px;padding:7px 14px;font:500 12.5px/1 inherit;cursor:pointer;
      letter-spacing:.015em;transition:all .18s}}
 .plotbtns button:hover{{box-shadow:0 2px 8px -4px rgba(16,20,23,.2)}}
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

{methods_html}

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


def methods_text(wells: pd.DataFrame, checks: list, fits=None,
                 synergies: list | None = None, settings: dict | None = None
                 ) -> str:
    """A methods paragraph for a paper, written from what was actually done.

    Every number in it comes from this run, so it cannot drift away from the
    figures beside it. It is a draft to edit, not a claim to paste unread:
    anything the analysis could not establish is left for the author rather
    than filled in with a plausible-looking value.
    """
    settings = settings or {}
    parts: list[str] = []

    plates = wells["plate"].nunique() if "plate" in wells.columns else 1
    size = settings.get("plate size", "")
    size_text = f"{size}-well " if str(size).isdigit() else ""
    parts.append(
        f"Readings from {len(wells)} wells across {plates} {size_text}"
        f"plate{'s' if plates != 1 else ''} were analysed with anyplate "
        f"{settings.get('anyplate version', __version__)}.")

    zed = [row for report in checks for row in report.as_table().to_dict("records")
           if row["check"] == "Z'-factor" and row["value"] is not None]
    if zed:
        values = ", ".join(f"{row['value']:.2f}" for row in zed)
        parts.append(
            f"Assay quality was assessed by the Z'-factor (Zhang et al., 1999), "
            f"which was {values}.")

    flagged = [row for report in checks for row in report.as_table().to_dict("records")
               if row["verdict"] in {"warn", "fail"}]
    if flagged:
        named = "; ".join(f"{row['check'].lower()} ({row['value']})"
                          for row in flagged[:4])
        parts.append(
            f"The following were flagged and should be considered when reading "
            f"these results: {named}.")

    if "normalised" in wells.columns:
        parts.append(
            "Readings were normalised to the vehicle-treated wells (100%) and "
            "the positive-control wells (0%) on the same plate."
            if "positive" in set(wells.get("role", pd.Series(dtype=object)))
            else "Readings were normalised to the vehicle-treated wells on the "
                 "same plate.")

    if fits is not None and len(fits):
        parts.append(
            "Dose-response curves were fitted by non-linear least squares to "
            "the four-parameter logistic equation "
            "y = bottom + (top - bottom) / (1 + (dose / IC50)^hill), the same "
            "model used by GraphPad Prism and the R drc package. "
            "Confidence intervals are 95% intervals on the fitted midpoint.")
        lines = []
        for row in fits.to_dict("records"):
            absolute = row.get("ic50_absolute")
            if absolute == absolute:
                lines.append(f"{row['condition']} {absolute:.3g} "
                             f"(R\u00b2 {row['r_squared']:.3f})")
            else:
                lines.append(f"{row['condition']} not reached within the dose "
                             f"range tested (R\u00b2 {row['r_squared']:.3f})")
        parts.append(
            "Absolute IC50 values, the concentration reducing the signal to "
            "50% of untreated control, were: " + "; ".join(lines) + ".")

    if synergies:
        parts.append(
            "Drug combinations were scored against four reference models: "
            "highest single agent, Bliss independence (Bliss, 1939), Loewe "
            "additivity (Loewe, 1953) and zero interaction potency "
            "(Yadav et al., 2015). Scores are given in percentage points of "
            "effect, where positive indicates synergy.")
        for one in synergies:
            said = ", ".join(f"{model} {one.score[model]:+.1f}"
                             for model in ("HSA", "Bliss", "Loewe", "ZIP")
                             if model in one.score and one.score[model] == one.score[model])
            parts.append(f"For {one.label}, mean scores across the dose matrix "
                         f"were {said}.")

    parts.append(
        "All analysis was carried out offline on a single computer; no data "
        "were uploaded to any service.")
    return " ".join(parts)


REFERENCES = (
    "Bliss CI (1939) The toxicity of poisons applied jointly. "
    "Annals of Applied Biology 26:585-615.",
    "Loewe S (1953) The problem of synergism and antagonism of combined drugs. "
    "Arzneimittelforschung 3:285-290.",
    "Yadav B, Wennerberg K, Aittokallio T, Tang J (2015) Searching for drug "
    "synergy in complex dose-response landscapes using an interaction potency "
    "model. Computational and Structural Biotechnology Journal 13:504-513.",
    "Yadav B, Pemovska T, Szwajda A, et al. (2014) Quantitative scoring of "
    "differential drug sensitivity for individually optimized anticancer "
    "therapies. Scientific Reports 4:5193.",
    "Zhang JH, Chung TD, Oldenburg KR (1999) A simple statistical parameter "
    "for use in evaluation and validation of high throughput screening assays. "
    "Journal of Biomolecular Screening 4:67-73.",
)


_SYNERGY_TEMPLATE = """
<div class="plotbox">
 <div class="plothead">
   <strong>Synergy surface</strong>
   <span class="hint">Positive is synergy. Pick a model; the four disagree by
     design, and one of them alone is a weak claim.</span>
   <span class="plotbtns" id="sy-models"></span>
 </div>
 <div id="sy-pick" style="margin:4px 0 10px"></div>
 <svg id="sy-plot" viewBox="0 0 760 460" role="img"
      aria-label="Synergy score at every dose pair"></svg>
 <p class="hint" id="sy-foot" style="margin:6px 0 0"></p>
</div>
<script>
(function(){
 var DATA = __PAYLOAD__;
 var INK = "__INK__", MUTED = "__MUTED__", LINE = "__LINE__";
 var models = __MODELS__;
 var at = 0, model = models[0];

 var pick = document.getElementById("sy-pick");
 if (DATA.length > 1){
   DATA.forEach(function(one, index){
     var b = document.createElement("button");
     b.textContent = one.label; b.dataset.i = index;
     b.onclick = function(){ at = index; draw(); };
     pick.appendChild(b);
   });
   pick.className = "plotbtns";
 }
 var bar = document.getElementById("sy-models");
 models.forEach(function(name){
   var b = document.createElement("button");
   b.textContent = name;
   b.onclick = function(){ model = name; draw(); };
   bar.appendChild(b);
 });

 function colour(v, limit){
   if (v === null) return "#F2EFE9";
   var t = Math.max(-1, Math.min(1, v / limit));
   if (t >= 0) return "rgb(" + Math.round(255 - 70 * t) + ","
     + Math.round(255 - 150 * t) + "," + Math.round(255 - 170 * t) + ")";
   return "rgb(" + Math.round(255 + 150 * t) + ","
     + Math.round(255 + 120 * t) + "," + Math.round(255 - 30 * t) + ")";
 }

 function draw(){
   Array.prototype.forEach.call(pick.children, function(b){
     b.style.borderColor = (+b.dataset.i === at) ? INK : LINE; });
   Array.prototype.forEach.call(bar.children, function(b){
     b.style.borderColor = (b.textContent === model) ? INK : LINE; });

   var one = DATA[at], grid = one.models[model];
   var svg = document.getElementById("sy-plot");
   var foot = document.getElementById("sy-foot");
   if (!grid){
     svg.innerHTML = '<text x="380" y="230" text-anchor="middle" fill="' + MUTED
       + '" font-size="15">' + model + ' could not be worked out for this '
       + 'combination.</text>';
     foot.textContent = one.why[model] || "";
     return;
   }
   var rows = one.first_doses.length, cols = one.second_doses.length;
   var L = 96, T = 42, W = 760 - L - 120, H = 460 - T - 64;
   var cw = W / cols, ch = H / rows, limit = 1;
   grid.forEach(function(r){ r.forEach(function(v){
     if (v !== null) limit = Math.max(limit, Math.abs(v)); }); });

   var out = "";
   for (var i = 0; i < rows; i++){
     for (var j = 0; j < cols; j++){
       var v = grid[i][j];
       var x = L + j * cw, y = T + (rows - 1 - i) * ch;
       out += '<rect x="' + x + '" y="' + y + '" width="' + (cw - 1.5)
         + '" height="' + (ch - 1.5) + '" rx="2" fill="' + colour(v, limit) + '"/>';
       if (v !== null && cw > 34)
         out += '<text x="' + (x + cw / 2 - 0.75) + '" y="' + (y + ch / 2 + 4)
           + '" text-anchor="middle" font-size="11" fill="' + INK
           + '" fill-opacity=".75">' + v.toFixed(0) + '</text>';
     }
     out += '<text x="' + (L - 10) + '" y="' + (T + (rows - 1 - i) * ch + ch / 2 + 4)
       + '" text-anchor="end" font-size="11" fill="' + MUTED + '">'
       + one.first_doses[i] + '</text>';
   }
   for (var j2 = 0; j2 < cols; j2++)
     out += '<text x="' + (L + j2 * cw + cw / 2) + '" y="' + (T + H + 18)
       + '" text-anchor="middle" font-size="11" fill="' + MUTED + '">'
       + one.second_doses[j2] + '</text>';
   out += '<text x="' + (L - 64) + '" y="' + (T + H / 2)
     + '" text-anchor="middle" font-size="12" fill="' + INK
     + '" transform="rotate(-90 ' + (L - 64) + ' ' + (T + H / 2) + ')">'
     + one.first + ' (' + one.unit_first + ')</text>';
   out += '<text x="' + (L + W / 2) + '" y="' + (T + H + 44)
     + '" text-anchor="middle" font-size="12" fill="' + INK + '">'
     + one.second + ' (' + one.unit_second + ')</text>';
   for (var k = 0; k <= 8; k++){
     var v2 = limit - (2 * limit) * k / 8;
     out += '<rect x="' + (L + W + 34) + '" y="' + (T + k * (H / 9))
       + '" width="16" height="' + (H / 9) + '" fill="' + colour(v2, limit) + '"/>';
   }
   out += '<text x="' + (L + W + 56) + '" y="' + (T + 10) + '" font-size="10.5" fill="'
     + MUTED + '">+' + limit.toFixed(0) + '</text>';
   out += '<text x="' + (L + W + 56) + '" y="' + (T + H) + '" font-size="10.5" fill="'
     + MUTED + '">-' + limit.toFixed(0) + '</text>';
   out += '<text x="' + L + '" y="24" font-size="13" fill="' + INK + '">'
     + one.label + ' &#183; ' + model + ' &#183; mean '
     + (one.score[model] === null ? "n/a" : one.score[model].toFixed(1)) + '</text>';
   svg.innerHTML = out;
   foot.textContent = one.why[model] || "";
 }
 draw();
})();
</script>
"""


def interactive_synergy(results: list) -> str:
    """One synergy figure you can switch models and combinations in."""
    payload = []
    for one in results:
        models, why = {}, {}
        for name in MODELS_ORDER:
            grid = one.delta.get(name)
            if grid is None or not np.isfinite(grid).any():
                why[name] = (
                    f"{name} could not be worked out for any dose pair here. "
                    "That happens when the matrix asks for more effect than one "
                    "of the drugs reaches on its own, and a number would be "
                    "invented rather than measured.")
                continue
            models[name] = [[None if not np.isfinite(v) else round(float(v), 2)
                             for v in row] for row in grid]
            why[name] = next((note for note in one.notes if name.lower()
                              in note.lower()), "")
        payload.append({
            "label": one.label, "first": one.first, "second": one.second,
            "unit_first": one.unit_first or "", "unit_second": one.unit_second or "",
            "first_doses": [f"{d:g}" for d in one.doses_first],
            "second_doses": [f"{d:g}" for d in one.doses_second],
            "models": models,
            "score": {name: (None if not np.isfinite(one.score.get(name, np.nan))
                             else round(float(one.score[name]), 2))
                      for name in MODELS_ORDER},
            "why": why,
        })
    shown = [name for name in MODELS_ORDER
             if any(name in block["models"] for block in payload)]
    return (_SYNERGY_TEMPLATE
            .replace("__PAYLOAD__", json.dumps(payload))
            .replace("__MODELS__", json.dumps(shown or list(MODELS_ORDER)))
            .replace("__INK__", INK).replace("__MUTED__", MUTED)
            .replace("__LINE__", LINE))
