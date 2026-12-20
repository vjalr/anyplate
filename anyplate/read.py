"""Read a plate reader file without being told what shape it is.

Plate readers all export something different: a grid with twenty lines of
machine settings above it, a long list of wells, several plates in one file,
tabs instead of commas, an Excel sheet. This module looks at the file and
works out which of those it is.

The result is always the same tidy table:

    plate | well | row | col | readout | value

Nothing here touches the network, and nothing is written to disk.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# Plate shapes we understand, as (rows, columns).
PLATE_SHAPES = {6: (2, 3), 12: (3, 4), 24: (4, 6), 48: (6, 8),
                96: (8, 12), 384: (16, 24), 1536: (32, 48)}

WELL_RE = re.compile(r"^\s*([A-Za-z]{1,2})\s*0*(\d{1,2})\s*$")

# Words instruments use for an unreadable well.
NOT_A_NUMBER = {"", "na", "n/a", "nan", "none", "null", "-", "#sat", "sat",
                "ovrflw", "overflow", "ovflw", "####", "empty", "masked"}


class PlateReadError(ValueError):
    """The file could not be understood as plate data."""


@dataclass
class PlateFile:
    """Everything read from one file."""

    data: pd.DataFrame
    source: Path
    layout: str                      # "grid" or "list"
    plate_size: int | None
    notes: list[str] = field(default_factory=list)

    @property
    def plates(self) -> list[str]:
        return list(self.data["plate"].unique())

    def __repr__(self) -> str:
        return (f"<PlateFile {self.source.name}: {len(self.data)} wells, "
                f"{len(self.plates)} plate(s), read as {self.layout}>")


# ---------------------------------------------------------------- helpers

def row_label_to_index(label: str) -> int | None:
    """'A' -> 0, 'H' -> 7, 'AA' -> 26 (1536 plates run A..AF)."""
    label = label.strip().upper()
    if not label or not label.isalpha() or len(label) > 2:
        return None
    value = 0
    for ch in label:
        value = value * 26 + (ord(ch) - ord("A") + 1)
    return value - 1


def index_to_row_label(index: int) -> str:
    if index < 26:
        return chr(ord("A") + index)
    return chr(ord("A") + index // 26 - 1) + chr(ord("A") + index % 26)


def to_number(cell) -> float | None:
    """Turn a cell into a number, or None if it is not one."""
    if cell is None:
        return None
    if isinstance(cell, (int, float)) and not isinstance(cell, bool):
        return float(cell)
    text = str(cell).strip()
    if text.lower() in NOT_A_NUMBER:
        return None
    text = text.replace(" ", "").replace(" ", "")
    # 1.234,56 (European) -> 1234.56; 1,234.56 (English) -> 1234.56
    if "," in text and "." in text:
        text = (text.replace(".", "").replace(",", ".")
                if text.rindex(",") > text.rindex(".") else text.replace(",", ""))
    elif text.count(",") == 1 and len(text.split(",")[1]) != 3:
        text = text.replace(",", ".")
    else:
        text = text.replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def guess_plate_size(n_rows: int, n_cols: int) -> int | None:
    for size, (rows, cols) in PLATE_SHAPES.items():
        if n_rows <= rows and n_cols <= cols:
            return size
    return None


# ---------------------------------------------------------------- loading

def _decode(raw: bytes) -> str:
    """Turn a file's bytes into text, whatever the instrument wrote it in.

    Plate readers on Windows often save UTF-16, sometimes with a byte order
    mark and sometimes without. Read as UTF-8 it becomes unusable, and the
    failure looks like "no plate data found" rather than like an encoding
    problem, which sends you hunting in the wrong place.
    """
    for mark, encoding in ((b"\xff\xfe\x00\x00", "utf-32"),
                           (b"\x00\x00\xfe\xff", "utf-32"),
                           (b"\xff\xfe", "utf-16"),
                           (b"\xfe\xff", "utf-16"),
                           (b"\xef\xbb\xbf", "utf-8-sig")):
        if raw.startswith(mark):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                break

    # No mark. Interleaved zero bytes mean a 16-bit encoding all the same.
    head = raw[:4000]
    if head.count(b"\x00") > len(head) // 4:
        for encoding in ("utf-16-le", "utf-16-be"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue

    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _sheet_rows(path: Path) -> list[list[list]]:
    """Load a file as one or more sheets of raw cells, keeping everything."""
    suffix = path.suffix.lower()

    if suffix in {".xlsx", ".xlsm", ".xls"}:
        sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=object)
        return [frame.where(frame.notna(), None).values.tolist()
                for frame in sheets.values()]

    text = _decode(path.read_bytes())
    sample = "\n".join(text.splitlines()[:50])
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = max(",;\t|", key=sample.count)
    rows = list(csv.reader(text.splitlines(), delimiter=delimiter))
    return [[[cell if cell.strip() != "" else None for cell in row] for row in rows]]


# ---------------------------------------------------------------- grid form

def _looks_like_column_header(cells: list) -> int:
    """How many leading cells read as 1, 2, 3...? Returns 0 if it is not a header."""
    numbers = []
    for cell in cells:
        if cell is None:
            if numbers:
                break
            continue
        value = to_number(cell)
        if value is None or value != int(value):
            if numbers:
                break
            continue
        numbers.append(int(value))
    if len(numbers) < 4 or numbers[0] != 1:
        return 0
    if numbers != list(range(1, len(numbers) + 1)):
        return 0
    return len(numbers)


MAX_GAP_ROWS = 3        # blank lines an export may put between plate rows


def _is_blank(row: list) -> bool:
    """True when a row carries nothing but empty cells."""
    return all(cell is None or str(cell).strip() == "" for cell in row)


def _find_grids(rows: list[list]) -> list[dict]:
    """Find every block that looks like a plate grid."""
    grids, line = [], 0
    while line < len(rows):
        width = _looks_like_column_header(rows[line][1:])
        if not width:
            line += 1
            continue

        # Which column do the numbers start in?
        offset = next((i for i, cell in enumerate(rows[line][1:], start=1)
                       if to_number(cell) == 1), 1)

        wells, labels = [], []
        probe = line + 1
        while probe < len(rows):
            first = rows[probe][0] if rows[probe] else None
            index = row_label_to_index(str(first)) if first is not None else None

            # Exports often space the plate out with blank lines every few
            # rows. Stopping at the first one silently returns a quarter of
            # the plate, which is worse than failing. Step over the gap, but
            # only when a real unseen row label is waiting on the far side.
            if index is None and _is_blank(rows[probe]):
                ahead = probe + 1
                while (ahead < len(rows) and ahead - probe <= MAX_GAP_ROWS
                       and _is_blank(rows[ahead])):
                    ahead += 1
                nxt = rows[ahead][0] if ahead < len(rows) and rows[ahead] else None
                nxt_index = row_label_to_index(str(nxt)) if nxt is not None else None
                if nxt_index is not None and nxt_index not in labels:
                    probe = ahead
                    continue

            if index is None or index in labels:
                break
            values = [to_number(cell) for cell in rows[probe][offset:offset + width]]
            if all(value is None for value in values) and labels:
                break
            labels.append(index)
            for column, value in enumerate(values, start=1):
                wells.append((index, column, value))
            probe += 1

        if len(labels) >= 2:
            title = _title_above(rows, line)
            grids.append({"wells": wells, "n_rows": len(labels),
                          "n_cols": width, "title": title})
            line = probe
        else:
            line += 1
    return grids


def _title_above(rows: list[list], line: int) -> str | None:
    """Look just above a grid for a plate name or barcode."""
    for probe in range(line - 1, max(-1, line - 4), -1):
        cells = [str(cell).strip() for cell in rows[probe] if cell is not None]
        if not cells:
            continue
        text = " ".join(cells)
        if len(text) > 80:
            continue
        if re.fullmatch(r"(results?|raw data|data|end|readings?)[:\s]*", text, re.I):
            continue
        if re.search(r"(plate|barcode|read|sample)", text, re.I):
            return text
        if len(cells) == 1 and len(text) <= 40:
            return text
    return None


# ---------------------------------------------------------------- list form

def _find_list(rows: list[list]) -> dict | None:
    """Find a long table: one column of well IDs, one of numbers."""
    best = None
    for header_line in range(min(len(rows), 60)):
        header = rows[header_line]
        if not header:
            continue
        body = rows[header_line + 1:]
        if len(body) < 8:
            continue

        for column in range(len(header)):
            parsed = [WELL_RE.match(str(row[column]))
                      for row in body if column < len(row) and row[column] is not None]
            hits = [match for match in parsed if match]
            if len(hits) < 8 or len(hits) < 0.7 * max(1, len(parsed)):
                continue

            # The value column: the one with the most numbers.
            widths = [len(row) for row in body if row]
            candidates = []
            for other in range(max(widths) if widths else 0):
                if other == column:
                    continue
                values = [to_number(row[other]) for row in body
                          if other < len(row)]
                numbers = [value for value in values if value is not None]
                if len(numbers) >= 0.7 * len(hits):
                    candidates.append((len(numbers), other))
            if not candidates:
                continue
            _, value_column = max(candidates)

            wells = []
            for row in body:
                if column >= len(row) or value_column >= len(row):
                    continue
                match = WELL_RE.match(str(row[column])) if row[column] is not None else None
                if not match:
                    continue
                index = row_label_to_index(match.group(1))
                if index is None:
                    continue
                wells.append((index, int(match.group(2)), to_number(row[value_column])))

            if wells and (best is None or len(wells) > len(best["wells"])):
                name = header[value_column] if value_column < len(header) else None
                best = {"wells": wells,
                        "readout": str(name).strip() if name else "value"}
    return best


# ---------------------------------------------------------------- public API

def read_plate(path: str | Path, plate_size: int | None = None) -> PlateFile:
    """Read any plate reader file into one tidy table.

    Args:
        path: the file the instrument gave you (.csv, .txt, .tsv, .xlsx).
        plate_size: 96, 384, 1536... Normally worked out from the file.

    Returns:
        A PlateFile. Use ``.data`` for the table.

    Raises:
        PlateReadError: if no plate data could be found.
    """
    path = Path(path)
    if not path.exists():
        raise PlateReadError(f"No such file: {path}")

    sheets = _sheet_rows(path)
    notes: list[str] = []
    records: list[dict] = []
    layout = None
    shape = (0, 0)

    for sheet_number, rows in enumerate(sheets, start=1):
        grids = _find_grids(rows)
        if grids:
            layout = layout or "grid"
            for number, grid in enumerate(grids, start=1):
                name = grid["title"] or (f"Plate {number}" if len(grids) > 1 else "Plate 1")
                if len(sheets) > 1:
                    name = f"Sheet {sheet_number} · {name}"
                shape = (max(shape[0], grid["n_rows"]), max(shape[1], grid["n_cols"]))
                for row_index, column, value in grid["wells"]:
                    records.append({"plate": name, "row": row_index, "col": column,
                                    "readout": "value", "value": value})
            continue

        found = _find_list(rows)
        if found:
            layout = layout or "list"
            name = f"Sheet {sheet_number}" if len(sheets) > 1 else "Plate 1"
            for row_index, column, value in found["wells"]:
                shape = (max(shape[0], row_index + 1), max(shape[1], column))
                records.append({"plate": name, "row": row_index, "col": column,
                                "readout": found["readout"], "value": value})

    if not records:
        raise PlateReadError(
            f"Could not find plate data in {path.name}. anyplate looks for a grid "
            "(a row of 1, 2, 3... with rows labelled A, B, C...) or a list with a "
            "well column like A1. If your file has neither, please open an issue "
            "with an example and it can be added."
        )

    data = pd.DataFrame.from_records(records)
    data["well"] = [f"{index_to_row_label(r)}{c}" for r, c in zip(data["row"], data["col"])]
    data = data[["plate", "well", "row", "col", "readout", "value"]]

    size = plate_size or guess_plate_size(*shape)
    if size is None:
        notes.append(f"Unusual plate shape ({shape[0]} rows x {shape[1]} columns).")
    empty = int(data["value"].isna().sum())
    if empty:
        notes.append(f"{empty} well(s) had no readable number.")

    return PlateFile(data=data, source=path, layout=layout or "grid",
                     plate_size=size, notes=notes)
