"""Say what was in each well.

A plate map can arrive as a grid of labels that mirrors the plate, or as a
table with one row per well. Both are read here and attached to the readings,
so you never retype a layout into the shape some other program wanted.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .read import (PlateReadError, _looks_like_column_header, _sheet_rows,
                   _title_above, index_to_row_label, row_label_to_index,
                   to_number, WELL_RE)

# Column names people actually use, mapped to the ones anyplate works with.
SYNONYMS = {
    "condition": {"condition", "treatment", "compound", "drug", "sample",
                  "agent", "perturbation", "item", "name"},
    "dose": {"dose", "conc", "concentration", "dilution", "amount", "uM",
             "micromolar", "conc_um", "concentration_um", "dose_um"},
    "role": {"role", "type", "welltype", "well_type", "control", "category",
             "class"},
    "unit": {"unit", "units", "dose_unit", "conc_unit"},
    "replicate": {"replicate", "rep", "repeat"},
}

# What people write for the two controls every plate needs.
NEGATIVE_WORDS = {"dmso", "vehicle", "untreated", "negative", "neg", "control",
                  "ctrl", "nc", "mock", "media", "medium", "blank_cells",
                  "low", "min"}
POSITIVE_WORDS = {"positive", "pos", "pc", "killed", "max", "staurosporine",
                  "puromycin", "lysis", "high", "reference", "empty", "blank",
                  "background", "no_cells"}


def _canonical(name: str) -> str:
    """Map a column heading to one of anyplate's names, or keep it as it is."""
    cleaned = re.sub(r"[^a-z0-9_]", "", str(name).strip().lower().replace(" ", "_"))
    for target, words in SYNONYMS.items():
        if cleaned in {re.sub(r"[^a-z0-9_]", "", word.lower()) for word in words}:
            return target
    return cleaned or "annotation"


def classify_role(value) -> str:
    """Decide whether a label names a control, from how people write them."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "sample"
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if text in NEGATIVE_WORDS or any(text.startswith(w + "_") for w in NEGATIVE_WORDS):
        return "negative"
    if text in POSITIVE_WORDS or any(text.startswith(w + "_") for w in POSITIVE_WORDS):
        return "positive"
    return "sample"


def _layout_from_table(rows: list[list]) -> pd.DataFrame | None:
    """A table with a well column and one column per annotation."""
    for header_line in range(min(len(rows), 40)):
        header = [str(cell).strip() if cell is not None else ""
                  for cell in rows[header_line]]
        body = rows[header_line + 1:]
        if not any(header) or len(body) < 2:
            continue

        well_column = None
        for column, name in enumerate(header):
            if re.fullmatch(r"(well|wells|well_id|position|wellposition|destination.*)",
                            name.lower().replace(" ", "")):
                well_column = column
                break
        if well_column is None:
            for column in range(len(header)):
                hits = sum(1 for row in body
                           if column < len(row) and row[column] is not None
                           and WELL_RE.match(str(row[column])))
                if hits >= max(2, 0.7 * len([r for r in body if r])):
                    well_column = column
                    break
        if well_column is None:
            continue

        records = []
        for row in body:
            if well_column >= len(row) or row[well_column] is None:
                continue
            match = WELL_RE.match(str(row[well_column]))
            if not match:
                continue
            index = row_label_to_index(match.group(1))
            if index is None:
                continue
            record = {"well": f"{index_to_row_label(index)}{int(match.group(2))}"}
            for column, name in enumerate(header):
                if column == well_column or not name or column >= len(row):
                    continue
                record[_canonical(name)] = row[column]
            records.append(record)
        if records:
            return pd.DataFrame.from_records(records)
    return None


def _layout_from_grids(rows: list[list]) -> pd.DataFrame | None:
    """One or more label grids, each becoming a column."""
    annotations: dict[str, dict[str, object]] = {}
    line = 0
    while line < len(rows):
        width = _looks_like_column_header(rows[line][1:])
        if not width:
            line += 1
            continue
        offset = next((i for i, cell in enumerate(rows[line][1:], start=1)
                       if to_number(cell) == 1), 1)

        title = _title_above(rows, line) or "condition"
        name = _canonical(re.sub(r"(plate|layout|map|results?)[: ]*", "", title,
                                 flags=re.I).strip() or "condition")
        cells: dict[str, object] = {}
        probe, seen = line + 1, []
        while probe < len(rows):
            first = rows[probe][0] if rows[probe] else None
            index = row_label_to_index(str(first)) if first is not None else None
            if index is None or index in seen:
                break
            seen.append(index)
            for column, cell in enumerate(rows[probe][offset:offset + width], start=1):
                if cell is not None and str(cell).strip() != "":
                    cells[f"{index_to_row_label(index)}{column}"] = cell
            probe += 1

        if len(seen) >= 2 and cells:
            while name in annotations:
                name += "_2"
            annotations[name] = cells
        line = max(probe, line + 1)

    if not annotations:
        return None
    wells = sorted({well for cells in annotations.values() for well in cells})
    return pd.DataFrame([{"well": well,
                          **{name: cells.get(well) for name, cells in annotations.items()}}
                         for well in wells])


def read_layout(path: str | Path) -> pd.DataFrame:
    """Read a plate map, written as a grid of labels or as a table.

    Returns a table with a ``well`` column plus whatever the map describes,
    typically ``condition``, ``dose`` and ``role``.
    """
    path = Path(path)
    if not path.exists():
        raise PlateReadError(f"No such file: {path}")

    for rows in _sheet_rows(path):
        layout = _layout_from_table(rows)
        if layout is None:
            layout = _layout_from_grids(rows)
        if layout is not None and len(layout):
            return _tidy(layout)

    raise PlateReadError(
        f"Could not read a plate map from {path.name}. Use either a table with a "
        "'well' column, or a grid of labels shaped like the plate."
    )


def _tidy(layout: pd.DataFrame) -> pd.DataFrame:
    """Make doses numeric and work out which wells are controls."""
    if "dose" in layout:
        layout["dose"] = [to_number(value) for value in layout["dose"]]
    if "role" in layout:
        layout["role"] = [classify_role(value) for value in layout["role"]]
    elif "condition" in layout:
        layout["role"] = [classify_role(value) for value in layout["condition"]]
    return layout


def apply_layout(readings: pd.DataFrame, layout: pd.DataFrame) -> pd.DataFrame:
    """Attach a plate map to the readings, by well.

    The same map is used for every plate in the file unless the map itself
    names plates in a ``plate`` column.
    """
    on = ["well", "plate"] if "plate" in layout.columns else ["well"]
    merged = readings.merge(layout, on=on, how="left", suffixes=("", "_layout"))
    if "role" not in merged.columns:
        merged["role"] = "sample"
    merged["role"] = merged["role"].fillna("sample")
    missing = int(merged["role"].isna().sum() + (merged.get("condition",
                  pd.Series(dtype=object)).isna().sum() if "condition" in merged else 0))
    merged.attrs["unmapped_wells"] = missing
    return merged
