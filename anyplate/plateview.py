"""The plate, drawn as a plate.

Every other view of a screen is a table of numbers. The thing a person at a
bench actually carries in their head is the physical plate: which corner the
controls sit in, which way the dilution runs, whether the replicates are
scattered or stacked. A layout that is wrong is usually obvious at a glance
and invisible in a spreadsheet, so it is worth drawing properly.
"""

from __future__ import annotations

import html

import numpy as np
import pandas as pd

# Muted and distinguishable, in that order. A screen is read for a long time
# and a rainbow palette becomes tiring and hard to tell apart at small sizes.
COMPOUND_INK = ("#1B443A", "#8A4F33", "#36506E", "#6B5B8A", "#7A6320",
                "#4B6A52", "#8A4258", "#2F6B6B", "#7A5236", "#45567A")
VEHICLE = "#B9CDD2"
UNTREATED = "#E0CDA8"
POSITIVE = "#B08445"
EMPTY = "#F0ECE4"
LINE = "#E2DCD2"
FAINT = "#A9B2B8"
INK = "#101417"


def _shape(wells: pd.DataFrame) -> tuple[int, int]:
    """Rows and columns of the plate these wells belong to."""
    labels = wells["well"].astype(str)
    deepest = max(ord(name[0].upper()) - 64 for name in labels)
    widest = max(int(name[1:]) for name in labels)
    for rows, columns in ((2, 3), (3, 4), (4, 6), (8, 12), (16, 24), (32, 48)):
        if deepest <= rows and widest <= columns:
            return rows, columns
    return deepest, widest


def _role_of(row) -> str:
    return _text(row.get("role")) .lower() or "sample"


def _text(value) -> str:
    """A cell's text, with pandas' missing values reading as empty.

    str(float('nan')) is "nan", which is a perfectly ordinary non-empty
    string, so a plain truthiness test treats an unmapped well as a compound
    called nan and gives it a colour and a legend entry.
    """
    if value is None or (isinstance(value, float) and value != value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "<na>", "nat"} else text


def plate_svg(wells: pd.DataFrame, title: str = "",
              colour_by: str = "condition", value: str | None = None,
              clickable: bool = False,
              excluded: set[str] | None = None) -> str:
    """Draw a plate as SVG.

    Each compound gets its own colour and each dose its own depth of that
    colour, so a dilution series reads as a gradient and a series running the
    wrong way is obvious without reading a single number. Controls are given
    their own quiet colours rather than competing with the compounds.
    """
    if wells.empty or "well" not in wells.columns:
        return ""
    excluded = {str(w).upper() for w in (excluded or set())}
    rows_n, columns_n = _shape(wells)

    # geometry: a 384 plate is twice as dense as a 96, so the well shrinks
    unit = 30 if columns_n <= 12 else (19 if columns_n <= 24 else 11)
    pad_left, pad_top = unit * 1.5, (unit * 2.1 if title else unit * 1.6)
    width = pad_left + columns_n * unit + unit * 0.7
    height = pad_top + rows_n * unit + unit * 2.6

    by_well = {str(r["well"]).upper(): r for _, r in wells.iterrows()}

    compounds: list[str] = []
    for _, row in wells.iterrows():
        if _role_of(row) != "sample":
            continue
        name = _text(row.get(colour_by))
        if name and name not in compounds:
            compounds.append(name)
    ink = {name: COMPOUND_INK[i % len(COMPOUND_INK)]
           for i, name in enumerate(compounds)}

    # dose depth, per compound, on a log scale because the series is a dilution
    depth: dict[str, tuple[float, float]] = {}
    if "dose" in wells.columns:
        for name in compounds:
            doses = pd.to_numeric(
                wells.loc[wells[colour_by] == name, "dose"], errors="coerce")
            doses = doses[doses > 0]
            if len(doses):
                depth[name] = (float(np.log10(doses.min())),
                               float(np.log10(doses.max())))

    if value is not None and value in wells.columns:
        numbers = pd.to_numeric(wells[value], errors="coerce")
        # Stretch over the 2nd to 98th percentile, not the full range. One bad
        # well is often ten times the signal of every other, and on a full
        # stretch it is the only thing visible while the gradient, the streak
        # and the edge effect all flatten into one shade.
        low = float(np.nanpercentile(numbers, 2))
        high = float(np.nanpercentile(numbers, 98))
        if not high > low:
            low, high = float(np.nanmin(numbers)), float(np.nanmax(numbers))

    pieces: list[str] = []
    for index in range(columns_n):
        x = pad_left + index * unit + unit / 2
        pieces.append(f'<text x="{x:.1f}" y="{pad_top - unit * 0.55:.1f}" '
                      f'text-anchor="middle" font-size="{unit * 0.42:.1f}" '
                      f'fill="{FAINT}">{index + 1}</text>')
    for index in range(rows_n):
        y = pad_top + index * unit + unit / 2
        pieces.append(f'<text x="{pad_left - unit * 0.55:.1f}" y="{y + unit * 0.15:.1f}" '
                      f'text-anchor="end" font-size="{unit * 0.42:.1f}" '
                      f'fill="{FAINT}">{chr(65 + index)}</text>')

    for r in range(rows_n):
        for c in range(columns_n):
            name = f"{chr(65 + r)}{c + 1}"
            cx = pad_left + c * unit + unit / 2
            cy = pad_top + r * unit + unit / 2
            radius = unit * 0.40
            row = by_well.get(name)

            if row is None or not _text(row.get(colour_by)):
                pieces.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" '
                    f'fill="none" stroke="{EMPTY}" stroke-width="1"/>')
                continue

            role = _role_of(row)
            label = _text(row.get(colour_by))
            dose = row.get("dose")
            opacity = 1.0

            if value is not None and value in wells.columns:
                number = pd.to_numeric(pd.Series([row.get(value)]),
                                       errors="coerce").iloc[0]
                if number == number and high > low:
                    share = min(1.0, max(0.0, (number - low) / (high - low)))
                    colour = COMPOUND_INK[0]
                    opacity = 0.14 + 0.86 * float(share)
                else:
                    colour, opacity = EMPTY, 1.0
            elif role in {"negative", "vehicle"}:
                colour = VEHICLE
            elif role == "untreated":
                colour = UNTREATED
            elif role in {"positive", "kill", "max"}:
                colour = POSITIVE
            else:
                colour = ink.get(label, COMPOUND_INK[0])
                span = depth.get(label)
                if span and dose is not None and pd.notna(dose) and float(dose) > 0:
                    low_d, high_d = span
                    share = (0.5 if high_d <= low_d
                             else (np.log10(float(dose)) - low_d) / (high_d - low_d))
                    opacity = 0.22 + 0.78 * float(share)

            dropped = name in excluded
            dose_text = ""
            if dose is not None and pd.notna(dose):
                unit_text = _text(row.get("unit"))
                dose_text = f" at {float(dose):g} {unit_text}".rstrip()
                second = row.get("dose_2")
                if second is not None and pd.notna(second):
                    dose_text += (f" + {float(second):g} "
                                  f"{_text(row.get('unit_2'))}").rstrip()
            extra = ""
            if clickable:
                extra = (f' class="w{" out" if dropped else ""}" '
                         f'data-well="{html.escape(name)}" '
                         f'style="cursor:pointer"')
            pieces.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" '
                f'fill="{colour}" '
                f'fill-opacity="{0.13 if dropped else opacity:.2f}"{extra}>'
                f'<title>{html.escape(name)} &#183; {html.escape(label)}'
                f'{html.escape(dose_text)}'
                f'{" &#183; left out" if dropped else ""}</title></circle>')
            if dropped and not clickable:
                # A line through it, for a drawing nobody can click: a report,
                # or a printed page. Where the well can be clicked back in,
                # the line would have to be undrawn too, so paleness alone
                # carries the meaning and the two states stay in step.
                arm = radius * 0.72
                pieces.append(
                    f'<line x1="{cx - arm:.1f}" y1="{cy - arm:.1f}" '
                    f'x2="{cx + arm:.1f}" y2="{cy + arm:.1f}" '
                    f'stroke="#9E3B32" stroke-width="1.5" '
                    f'stroke-linecap="round" pointer-events="none"/>')

    legend_top = pad_top + rows_n * unit + unit * 1.1
    spot = unit * 0.3
    at = pad_left
    entries: list[tuple[str, str, float]] = [
        (name, ink[name], 1.0) for name in compounds[:6]]
    # One swatch per control compound, named by what is in the well (BzCl,
    # DMSO) rather than by the role it plays. Two different vehicles are two
    # entries; the person who laid out the plate put each one there on purpose.
    control_ink = {"negative": VEHICLE, "vehicle": VEHICLE,
                   "untreated": UNTREATED, "positive": POSITIVE,
                   "kill": POSITIVE, "max": POSITIVE}
    for _, row in wells.iterrows():
        role = _role_of(row)
        if role not in control_ink:
            continue
        label = _text(row.get(colour_by)) or role
        if label not in [name for name, _, _ in entries]:
            entries.append((label, control_ink[role], 1.0))
    if value is not None:
        entries = [("low", COMPOUND_INK[0], 0.18), ("high", COMPOUND_INK[0], 1.0)]

    legend_y = legend_top
    line_height = spot * 3.4
    right_edge = pad_left + columns_n * unit
    for label, colour, opacity in entries:
        step = spot * 4.0 + len(label) * max(6.1, unit * 0.30)
        if at > pad_left and at + step > right_edge:
            at, legend_y = pad_left, legend_y + line_height
        pieces.append(
            f'<circle cx="{at + spot:.1f}" cy="{legend_y:.1f}" r="{spot:.1f}" '
            f'fill="{colour}" fill-opacity="{opacity:.2f}"/>')
        pieces.append(
            f'<text x="{at + spot * 2.6:.1f}" y="{legend_y + spot * 0.75:.1f}" '
            f'font-size="{max(9.5, unit * 0.44):.1f}" fill="{INK}" '
            f'fill-opacity=".72">{html.escape(label)}</text>')
        at += step
    height = max(height, legend_y + line_height)

    heading = (f'<text x="{pad_left:.1f}" y="{unit * 0.85:.1f}" '
               f'font-size="{max(11, unit * 0.5):.1f}" fill="{INK}" '
               f'fill-opacity=".8">{html.escape(title)}</text>' if title else "")

    return (f'<svg viewBox="0 0 {width:.0f} {height:.0f}" '
            f'style="width:100%;height:auto" '
            f'role="img" aria-label="{html.escape(title or "Plate layout")}">'
            f'<rect x="{pad_left - unit * 0.3:.1f}" y="{pad_top - unit * 0.3:.1f}" '
            f'width="{columns_n * unit + unit * 0.6:.1f}" '
            f'height="{rows_n * unit + unit * 0.6:.1f}" rx="{unit * 0.35:.1f}" '
            f'fill="none" stroke="{LINE}"/>'
            + heading + "".join(pieces) + "</svg>")
