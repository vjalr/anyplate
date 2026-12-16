"""Draw the plates and curves, and write a report you can keep.

The report is a single HTML file with the pictures inside it, so it opens on
any computer with no internet and nothing else installed. It records every
setting used, which is the part that makes an analysis reproducible six
months later when someone asks how you got that number.
"""

from __future__ import annotations

import base64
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

INK = "#24211D"
MUTED = "#7A736A"
PAPER = "#FBF9F5"
LINE = "#E3DDD3"
SERIES = ["#8A4F33", "#4E6B5F", "#5F574D", "#A8743F", "#3F5C6B", "#7C5C7E"]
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
                 settings: dict | None = None) -> Path:
    """Write the whole analysis into one HTML file."""
    path = Path(path)
    settings = settings or {}

    pictures = []
    for plate in wells["plate"].unique():
        pictures.append(("Plate reading", _as_png(plate_heatmap(wells, plate))))
        if "normalised" in wells.columns:
            pictures.append(("Normalised", _as_png(
                plate_heatmap(wells, plate, "normalised"))))

    if fits is not None and len(fits) and "dose" in wells.columns:
        pictures.append(("Dose-response", _as_png(dose_response_plot(wells, fits))))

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
        fit_html = f"<h2>Dose-response</h2>{_table(shown)}"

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
 body{{background:{PAPER};color:{INK};font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
      max-width:900px;margin:0 auto;padding:40px 24px 80px}}
 h1{{font-size:26px;margin:0 0 4px}} h2{{font-size:18px;margin:36px 0 12px;
      border-bottom:1px solid {LINE};padding-bottom:6px}}
 .sub{{color:{MUTED};margin:0 0 24px}}
 .verdict{{display:inline-block;padding:10px 16px;border-radius:8px;font-weight:600;
      color:#fff;background:{VERDICT_COLOUR[worst]};margin-bottom:8px}}
 table{{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0}}
 th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid {LINE};vertical-align:top}}
 th{{color:{MUTED};font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.04em}}
 figure{{margin:20px 0}} img{{max-width:100%;border:1px solid {LINE};border-radius:8px}}
 footer{{margin-top:48px;color:{MUTED};font-size:13px;border-top:1px solid {LINE};padding-top:16px}}
 code{{background:#EFEAE1;padding:1px 5px;border-radius:4px;font-size:13px}}
</style></head><body>
<h1>Plate analysis</h1>
<p class="sub">{html.escape(Path(source).name)} &middot;
 {len(wells)} wells &middot; {wells['plate'].nunique()} plate(s) &middot;
 {dt.datetime.now().strftime('%d %B %Y, %H:%M')}</p>
<div class="verdict">{html.escape(verdict_text)}</div>

<h2>Quality checks</h2>
{_table(check_rows, highlight="verdict") if len(check_rows) else "<p>No checks were run.</p>"}
{fit_html}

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
can be checked against either.
</footer>
</body></html>"""

    path.write_text(document, encoding="utf-8")
    return path
