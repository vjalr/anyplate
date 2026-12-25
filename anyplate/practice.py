"""Practice runs: a source plate and a reading for a design you just made.

Neither is real data. They exist so a plate design can be taken all the way
through the transfer list and the analysis before a single well is pipetted,
which is when a mistake is still cheap to fix. Every file made here says in
its first line that it is invented.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .layout import split_label

# Short, because the reader takes this as the plate's name and it then heads
# every row of every table in the report.
SIMULATED_HEADER = "Practice plate (SIMULATED)"
SIMULATED_NOTICE = ("SIMULATED DATA - invented by anyplate for practice. "
                    "These are not measurements.")



def _well_parts(row) -> list[tuple[str, float]]:
    """What is in one well, as (compound, dose) pairs.

    A plate map read back has already been split into condition, dose and
    dose_2 columns, so splitting the label again finds nothing. Use the
    columns when they are there, and fall back to the label otherwise.
    """
    condition = row.get("condition")
    if condition is None or (isinstance(condition, float) and pd.isna(condition)):
        return []
    names = [piece.strip() for piece in str(condition).split("+")]
    doses = [row.get("dose"), row.get("dose_2")]
    pairs: list[tuple[str, float]] = []
    for name, dose in zip(names, doses):
        if name and dose is not None and pd.notna(dose) and float(dose) > 0:
            pairs.append((name, float(dose)))
    if pairs:
        return pairs
    return [(name, dose) for name, dose, _unit in split_label(condition)]


def suggest_source_plate(plate_map: pd.DataFrame, assay_volume_l: float = 25e-6,
                         droplet_nl: float = 2.5,
                         target_droplets: int = 20) -> pd.DataFrame:
    """Work out what stocks a design needs, and lay them out on a source plate.

    One stock never covers a whole dose series: the strength that puts the top
    dose in a sensible volume leaves the bottom dose below a single droplet.
    So each compound gets a few stocks spread across its own range, each one
    chosen to land its part of the series near ``target_droplets`` droplets,
    which is far enough from one droplet to survive rounding.
    """
    doses: dict[str, set[float]] = {}
    for _, row in plate_map.iterrows():
        for name, dose in _well_parts(row):
            doses.setdefault(name, set()).add(dose)

    # A positive control is dispensed like any other compound, so it needs a
    # stock even though its label carries no dose.
    if "role" in plate_map.columns:
        for _, row in plate_map.iterrows():
            name = str(row.get("condition") or "").strip()
            if (str(row.get("role", "")).lower() == "positive" and name
                    and not _well_parts(row) and name not in doses):
                doses[name] = {0.0}

    target_l = target_droplets * droplet_nl * 1e-9
    rows, letters = [], "ABCDEFGHIJKLMNOP"
    index = 0
    for compound in sorted(doses):
        series = sorted(d for d in doses[compound] if d > 0)
        if not series:
            # a control with no stated dose: one ordinary working stock
            for repeat in range(2):
                rows.append({"Source Plate": "Source01",
                             "Well": f"{letters[index % 16]}{repeat + 1}",
                             "Compound": compound, "Stock conc": "10 mM",
                             "Volume": "60 ul"})
            index += 1
            continue
        series = sorted(series, reverse=True)
        # one stock per few doses, so every dose has one near its own size
        picks = series[::max(1, len(series) // 3)][:3] or series[:1]
        for dose_um in picks:
            # dose is in the plate's own units, treated as uM
            stock_molar = (dose_um * 1e-6) * assay_volume_l / target_l
            stock_um = stock_molar * 1e6
            if stock_um >= 1000:
                stock = f"{stock_um / 1000:.3g} mM"
            else:
                stock = f"{stock_um:.3g} uM"
            for repeat in range(2):
                rows.append({
                    "Source Plate": "Source01",
                    "Well": f"{letters[index % 16]}{repeat + 1}",
                    "Compound": compound,
                    "Stock conc": stock,
                    "Volume": "60 ul",
                })
            index += 1
    # the vehicle, for backfilling
    rows.append({"Source Plate": "Source01", "Well": f"{letters[index % 16]}1",
                 "Compound": "DMSO", "Stock conc": "100 %", "Volume": "60 ul"})
    return pd.DataFrame(rows)


def simulate_reading(plate_map: pd.DataFrame, *, seed: int = 11,
                     untreated: float = 52000.0, killed: float = 3000.0,
                     noise: float = 0.035, edge_effect: float = 0.07,
                     synergy: float = 0.15, bad_well: bool = True
                     ) -> pd.DataFrame:
    """Invent a plausible plate reading for a design, as a grid.

    Each compound is given an IC50 somewhere inside its own dose range, so the
    curves are fittable; combinations are made mildly synergistic; and the
    usual nuisances are added, because a practice plate that is perfectly
    clean teaches nothing about the quality checks.
    """
    rng = np.random.default_rng(seed)

    doses: dict[str, list[float]] = {}
    parsed: list[list[tuple[str, float]]] = []
    for _, row in plate_map.iterrows():
        bits = _well_parts(row)
        parsed.append(bits)
        for name, dose in bits:
            doses.setdefault(name, []).append(dose)

    ic50: dict[str, float] = {}
    slope: dict[str, float] = {}
    for name, values in doses.items():
        low, high = min(values), max(values)
        ic50[name] = float(np.exp(rng.uniform(np.log(low * 2), np.log(high / 2))
                                  )) if high > low * 4 else float(np.sqrt(low * high))
        slope[name] = float(rng.uniform(0.9, 1.6))

    def effect(name: str, dose: float) -> float:
        if name not in ic50 or dose <= 0:
            return 0.0
        # deliberately short of complete kill: two drugs that each reach 92%
        # leave a combination at 99.4%, where planted synergy has nowhere to
        # go and comes back out of the analysis as zero
        return 0.80 / (1.0 + (ic50[name] / dose) ** slope[name])

    rows = []
    wells = plate_map["well"].astype(str).tolist()
    letters = sorted({w[0] for w in wells})
    columns = sorted({int(w[1:]) for w in wells})

    for position, well in enumerate(wells):
        bits = parsed[position]
        role = str(plate_map.iloc[position].get("role", "sample")).lower()
        if role in {"positive", "kill", "max"}:
            share = 0.96
        elif not bits:
            share = 0.0                      # vehicle, untreated, blank
        else:
            # Synergy as a shift in potency, not a bump in effect: each drug
            # behaves as though there were more of it when the other is
            # present. Added to the effect instead, it disappears wherever the
            # pair is already near complete kill, which on a matrix built from
            # the top of each series is almost everywhere.
            boost = (1.0 + 4.0 * synergy) if len(bits) > 1 else 1.0
            share = 0.0
            for name, dose in bits:
                one = effect(name, dose * boost)
                share = share + one - share * one

        signal = killed + (untreated - killed) * (1.0 - share)
        signal *= rng.normal(1.0, noise)
        if well[0] in (letters[0], letters[-1]) or \
                int(well[1:]) in (columns[0], columns[-1]):
            signal *= 1.0 + edge_effect      # outer wells dry out
        rows.append({"well": well, "value": round(float(signal))})

    reading = pd.DataFrame(rows)
    if bad_well and len(reading) > 12:
        # A bubble goes in a sample well. Put it in a control and the control
        # spread blows up, Z' goes negative, and the practice plate fails for
        # a reason that has nothing to do with the design.
        roles = (plate_map.get("role", pd.Series("sample", index=plate_map.index))
                 .astype(str).str.lower().tolist())
        candidates = [i for i, role in enumerate(roles)
                      if role == "sample" and i < len(reading)]
        if candidates:
            spoiled = candidates[len(candidates) // 3]
            reading.loc[reading.index[spoiled], "value"] = \
                int(reading["value"].max() * 1.6)
    return reading


PLATE_SHAPES = ((6, (2, 3)), (12, (3, 4)), (24, (4, 6)), (96, (8, 12)),
                (384, (16, 24)), (1536, (32, 48)))


def as_grid(reading: pd.DataFrame, blank: int = 1800) -> pd.DataFrame:
    """The reading shaped like the plate, the way an instrument exports it.

    Every well of the plate, not only the ones the design uses. A reader
    measures the whole plate whatever is in it, and a grid that starts at row
    B column 2 because the outer wells were left empty is not a file any
    instrument would produce - nor one a reader can recognise.
    """
    used_rows = {w[0] for w in reading["well"]}
    used_columns = {int(w[1:]) for w in reading["well"]}
    deepest = max(ord(r) - 64 for r in used_rows)
    widest = max(used_columns)
    for _size, (rows_n, columns_n) in PLATE_SHAPES:
        if deepest <= rows_n and widest <= columns_n:
            break
    else:                                   # bigger than any standard plate
        rows_n, columns_n = deepest, widest

    rows = [chr(64 + n) for n in range(1, rows_n + 1)]
    columns = list(range(1, columns_n + 1))
    grid = pd.DataFrame(blank, index=rows, columns=columns, dtype=int)
    for _, row in reading.iterrows():
        grid.loc[row["well"][0], int(row["well"][1:])] = int(row["value"])
    return grid


def write_practice_reading(plate_map: pd.DataFrame, path, **kwargs):
    """Write a practice reading, with its first line saying it is invented."""
    reading = simulate_reading(plate_map, **kwargs)
    rng = np.random.default_rng(kwargs.get("seed", 11) + 1)
    grid = as_grid(reading, blank=int(rng.normal(1800, 60)))
    # The notice first and the short name last: the reader takes the line
    # nearest the grid as the plate's name, and that name heads every row of
    # every table in the report.
    lines = [SIMULATED_NOTICE, SIMULATED_HEADER, ""]
    lines.append("," + ",".join(str(c) for c in grid.columns))
    for label, row in grid.iterrows():
        lines.append(str(label) + "," + ",".join(str(v) for v in row.tolist()))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
