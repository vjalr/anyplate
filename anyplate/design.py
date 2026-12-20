"""Turn a description of an experiment into a plate layout.

Designing a plate by hand is an afternoon of dragging cells around a
spreadsheet, and the result usually has a flaw nobody notices: every repeat
of a condition ends up in the same column, because that is how a dose series
is naturally drawn.

That flaw is invisible until the plate has been run. Then a quality check
tries to work out whether the readings drift across the plate, finds that
every repeat sits in one column, and cannot tell drift apart from the dose
series. The information needed to rule out a systematic error was lost at
design time, in a spreadsheet, weeks earlier.

So this module places replicates across both rows and columns on purpose.
The layout is built knowing what the checks will later need from it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .read import PLATE_SHAPES, index_to_row_label

TRUE_WORDS = {"yes", "y", "true", "1", "on"}


class DesignError(ValueError):
    """Raised when a plan cannot be turned into a plate."""


@dataclass
class Series:
    """One compound tested down a dose series."""

    compound: str
    top_dose: str
    dilution: float
    doses: int
    replicates: int | None = None

    def concentrations(self) -> list[tuple[float, str]]:
        value, unit = _number_and_unit(self.top_dose, self.compound)
        return [(value / self.dilution ** step, unit) for step in range(self.doses)]


@dataclass
class Combination:
    """Two compounds crossed against each other in a matrix."""

    first: str
    second: str
    rows: int
    columns: int
    replicates: int | None = None


@dataclass
class Control:
    """Wells that are not part of the dose series."""

    name: str                      # vehicle, positive, untreated, blank...
    wells: int
    compound: str | None = None
    dose: str | None = None


@dataclass
class Plan:
    plate: int = 96
    assay_volume: str = "25 ul"
    replicates: int = 3
    keep_edges_empty: bool = False
    series: list[Series] = field(default_factory=list)
    combinations: list[Combination] = field(default_factory=list)
    controls: list[Control] = field(default_factory=list)
    name: str = "Dest01"


def _number_and_unit(text: str, where: str) -> tuple[float, str]:
    match = re.fullmatch(r"\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*([a-zA-Zµμ]*)\s*",
                         str(text).replace(",", "."))
    if not match:
        raise DesignError(f"Could not read '{text}' as a concentration for {where}.")
    value, unit = float(match.group(1)), match.group(2)
    if not unit:
        raise DesignError(
            f"No unit on the dose '{text}' for {where}. Write it as '10 uM', "
            "because a dose without a unit cannot be turned into a volume.")
    return value, unit


# ----------------------------------------------------------------- the plan

def read_plan(path_or_text: str | Path) -> Plan:
    """Read a plan written as plain text.

    The format is meant to be typed by hand in any editor:

        plate: 384
        assay volume: 25 ul
        replicates: 3
        keep edges empty: yes

        compound: Compound A
        top dose: 10 uM
        dilution: 3
        doses: 8

        combine: Compound A + Compound B
        doses: 4 x 4

        control: vehicle
        wells: 16
    """
    text = path_or_text
    candidate = Path(str(path_or_text))
    try:
        if candidate.exists():
            text = candidate.read_text(encoding="utf-8-sig")
    except OSError:
        pass

    plan = Plan()
    block: object | None = None
    seen_any = False

    for raw in str(text).splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if ":" not in line:
            raise DesignError(
                f"Could not understand the line '{raw.strip()}'. Every line is "
                "'something: value'.")
        key, value = (part.strip() for part in line.split(":", 1))
        key = key.lower()

        if key == "compound":
            block = Series(compound=value, top_dose="", dilution=3.0, doses=1)
            plan.series.append(block)
            seen_any = True
        elif key in {"combine", "combination"}:
            parts = re.split(r"\s*(?:\+|x|×|with|and)\s*", value, maxsplit=1,
                             flags=re.I)
            if len(parts) != 2:
                raise DesignError(
                    f"Could not read '{value}' as two compounds. Write it as "
                    "'combine: Compound A + Compound B'.")
            block = Combination(first=parts[0].strip(), second=parts[1].strip(),
                                rows=4, columns=4)
            plan.combinations.append(block)
            seen_any = True
        elif key == "control":
            block = Control(name=value.lower(), wells=8)
            plan.controls.append(block)
            seen_any = True

        elif key == "plate":
            plan.plate = int(float(value))
        elif key in {"assay volume", "volume", "well volume"}:
            plan.assay_volume = value
        elif key == "replicates":
            if isinstance(block, (Series, Combination)):
                block.replicates = int(float(value))
            else:
                plan.replicates = int(float(value))
        elif key in {"keep edges empty", "avoid edges", "skip edges"}:
            plan.keep_edges_empty = value.strip().lower() in TRUE_WORDS
        elif key in {"plate name", "destination", "name"}:
            plan.name = value

        elif isinstance(block, Series) and key in {"top dose", "top", "highest",
                                                   "start", "max dose"}:
            block.top_dose = value
        elif isinstance(block, Series) and key in {"dilution", "fold", "factor",
                                                   "dilution factor"}:
            block.dilution = float(value.lower().replace("fold", "").replace("x", "").strip())
        elif isinstance(block, Series) and key in {"doses", "points", "steps"}:
            block.doses = int(float(value))
        elif isinstance(block, Combination) and key in {"doses", "matrix", "size"}:
            parts = re.split(r"\s*(?:x|×|by)\s*", value, flags=re.I)
            if len(parts) != 2:
                raise DesignError(
                    f"Could not read '{value}' as a matrix size. Write it as "
                    "'doses: 4 x 4'.")
            block.rows, block.columns = int(float(parts[0])), int(float(parts[1]))
        elif isinstance(block, Control) and key in {"wells", "count", "n"}:
            block.wells = int(float(value))
        elif isinstance(block, Control) and key == "dose":
            block.dose = value
        elif isinstance(block, Control) and key in {"uses", "with compound"}:
            block.compound = value
        else:
            raise DesignError(
                f"Did not expect '{key}' here. If it belongs to a compound, put "
                "it under a 'compound:' line.")

    if not seen_any:
        raise DesignError(
            "The plan has no compounds, combinations or controls in it.")
    if plan.plate not in PLATE_SHAPES:
        raise DesignError(
            f"Plate size {plan.plate} is not one anyplate knows. Use one of: "
            f"{', '.join(str(size) for size in sorted(PLATE_SHAPES))}.")
    for series in plan.series:
        if not series.top_dose:
            raise DesignError(f"'{series.compound}' has no top dose.")
        if series.dilution <= 1:
            raise DesignError(
                f"'{series.compound}' has a dilution factor of {series.dilution}. "
                "It must be greater than 1, or every dose is the same.")
        if series.doses < 1:
            raise DesignError(f"'{series.compound}' has no doses.")
        # Read the top dose now rather than when the series is first used, so
        # a malformed plan fails while the person is still looking at it.
        _number_and_unit(series.top_dose, series.compound)
    for control in plan.controls:
        if control.dose:
            _number_and_unit(control.dose, f"the {control.name} control")
    return plan


# --------------------------------------------------------------- the layout

@dataclass
class PlateDesign:
    """A finished layout, and what is worth knowing about it."""

    wells: pd.DataFrame
    plan: Plan
    notes: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def used(self) -> int:
        return int(self.wells["well"].nunique())

    def as_grid(self, column: str = "label") -> pd.DataFrame:
        """The design drawn as the plate, for a human to look at."""
        rows, columns = PLATE_SHAPES[self.plan.plate]
        grid = pd.DataFrame("", index=[index_to_row_label(i) for i in range(rows)],
                            columns=[str(c) for c in range(1, columns + 1)])
        for well, part in self.wells.groupby("well"):
            match = re.fullmatch(r"([A-Z]+)(\d+)", well)
            if not match:
                continue
            letters, number = match.groups()
            # A combination well holds one row per compound, both carrying
            # the same label, so show each label once.
            seen = list(dict.fromkeys(part[column].astype(str)))
            grid.loc[letters, number] = " / ".join(sorted(seen))
        return grid


def _conditions(plan: Plan) -> list[dict]:
    """Every distinct thing that needs wells, before any are allocated."""
    items = []
    for series in plan.series:
        for step, (value, unit) in enumerate(series.concentrations(), start=1):
            items.append({
                "kind": "sample",
                "label": f"{series.compound} {value:.4g}{unit}",
                "parts": [(series.compound, f"{value:.6g} {unit}")],
                "replicates": series.replicates or plan.replicates,
                "step": step,
            })

    for combo in plan.combinations:
        first = next((s for s in plan.series if s.compound.lower() == combo.first.lower()), None)
        second = next((s for s in plan.series if s.compound.lower() == combo.second.lower()), None)
        if first is None or second is None:
            missing = combo.first if first is None else combo.second
            raise DesignError(
                f"The combination uses '{missing}', which has no dose series in "
                "the plan. Add a 'compound:' block for it first.")
        # The matrix uses the top doses of each series, stepping down.
        rows = first.concentrations()[:combo.rows]
        columns = second.concentrations()[:combo.columns]
        if len(rows) < combo.rows or len(columns) < combo.columns:
            raise DesignError(
                f"The {combo.rows} x {combo.columns} matrix of {combo.first} and "
                f"{combo.second} needs more doses than their series have.")
        for a_value, a_unit in rows:
            for b_value, b_unit in columns:
                items.append({
                    "kind": "combination",
                    "label": (f"{combo.first} {a_value:.4g}{a_unit}"
                              f" + {combo.second} {b_value:.4g}{b_unit}"),
                    "parts": [(combo.first, f"{a_value:.6g} {a_unit}"),
                              (combo.second, f"{b_value:.6g} {b_unit}")],
                    "replicates": combo.replicates or plan.replicates,
                    "step": 0,
                })
    return items


def _usable_wells(plan: Plan) -> list[str]:
    rows, columns = PLATE_SHAPES[plan.plate]
    wells = []
    for row in range(rows):
        for column in range(1, columns + 1):
            if plan.keep_edges_empty and (row in (0, rows - 1)
                                          or column in (1, columns)):
                continue
            wells.append(f"{index_to_row_label(row)}{column}")
    return wells


def _scatter(items: list[dict], wells: list[str], columns: int) -> dict[str, list[str]]:
    """Give each condition its wells, with repeats spread over the plate.

    Laying a dose series straight down a column is the obvious thing to do and
    it is what makes drift impossible to measure afterwards. Instead each
    repeat of the whole set is placed with a shift, so the same condition
    lands in a different row and a different column every time.
    """
    placement: dict[str, list[str]] = {}
    most = max((item["replicates"] for item in items), default=0)
    position = 0
    for repeat in range(most):
        # A shift that is not a factor of the row length, so repeats do not
        # line up underneath each other.
        shift = repeat * (columns // 3 + repeat + 1)
        wanted = [item for item in items if item["replicates"] > repeat]
        for index, item in enumerate(wanted):
            slot = (position + index + shift) % len(wells)
            tries = 0
            while wells[slot] in placement.get(item["label"], []) or \
                    any(wells[slot] in got for got in placement.values()):
                slot = (slot + 1) % len(wells)
                tries += 1
                if tries > len(wells):
                    return placement
            placement.setdefault(item["label"], []).append(wells[slot])
        position += len(wanted)
    return placement


def build_design(plan: Plan) -> PlateDesign:
    """Place everything in the plan onto a plate."""
    rows, columns = PLATE_SHAPES[plan.plate]
    items = _conditions(plan)
    wells = _usable_wells(plan)

    control_wells = sum(control.wells for control in plan.controls)
    needed = sum(item["replicates"] for item in items) + control_wells
    problems, notes = [], []
    if needed > len(wells):
        problems.append(
            f"The plan needs {needed} wells but only {len(wells)} are available "
            f"on a {plan.plate}-well plate"
            + (" with the edges kept empty" if plan.keep_edges_empty else "")
            + ". Reduce the doses, the replicates, or use a bigger plate.")
        return PlateDesign(wells=pd.DataFrame(), plan=plan,
                           problems=problems, notes=notes)

    # Controls go first, spread evenly through the plate rather than bunched
    # in one corner, so they sample whatever the plate is doing.
    taken: dict[str, list[str]] = {}
    reserved: set[str] = set()
    for control in plan.controls:
        if control.wells <= 0:
            continue
        stride = max(1, len(wells) // control.wells)
        chosen = []
        slot = len(reserved)
        while len(chosen) < control.wells and slot < len(wells) * 2:
            candidate = wells[slot % len(wells)]
            if candidate not in reserved:
                chosen.append(candidate)
                reserved.add(candidate)
            slot += stride
        taken[f"__control__{control.name}"] = chosen

    free = [well for well in wells if well not in reserved]
    placed = _scatter(items, free, columns)

    records = []
    for item in items:
        for well in placed.get(item["label"], []):
            for compound, dose in item["parts"]:
                records.append({
                    "Destination Plate": plan.name, "well": well,
                    "compound": compound, "dose": dose,
                    "assay_volume": plan.assay_volume,
                    "role": "sample", "label": item["label"],
                })
    for control in plan.controls:
        role = ("negative" if control.name in {"vehicle", "untreated", "dmso",
                                               "negative", "control"}
                else "positive" if control.name in {"positive", "kill", "max"}
                else control.name)
        for well in taken.get(f"__control__{control.name}", []):
            records.append({
                "Destination Plate": plan.name, "well": well,
                "compound": control.compound or control.name,
                "dose": control.dose or "0 uM",
                "assay_volume": plan.assay_volume,
                "role": role, "label": control.name,
            })

    frame = pd.DataFrame(records)
    if len(frame):
        frame = frame.sort_values(
            by="well", key=lambda s: s.map(_well_order)).reset_index(drop=True)

    # --- can the checks that come later actually work on this layout? ---
    spans = []
    for label, group in frame[frame["role"] == "sample"].groupby("label"):
        positions = [_well_order(w) for w in group["well"].unique()]
        spans.append((len({p[0] for p in positions}), len({p[1] for p in positions})))
    if spans:
        flat_rows = sum(1 for r, _ in spans if r == 1)
        flat_cols = sum(1 for _, c in spans if c == 1)
        if flat_rows or flat_cols:
            notes.append(
                f"{max(flat_rows, flat_cols)} condition(s) have all their "
                "repeats in one row or one column. With few replicates this is "
                "unavoidable, but it is what stops drift being measurable.")
        else:
            notes.append(
                "Every condition's repeats span more than one row and more than "
                "one column, so drift across the plate can be measured after "
                "the run rather than guessed at.")

    if plan.keep_edges_empty:
        notes.append("Edge wells left empty, where evaporation is worst.")
    if not plan.controls:
        problems.append(
            "No controls in the plan. Without a vehicle control nothing can be "
            "normalised, and without a kill control there is no Z'-factor.")

    notes.append(f"{frame['well'].nunique() if len(frame) else 0} of "
                 f"{plan.plate} wells used.")
    return PlateDesign(wells=frame, plan=plan, notes=notes, problems=problems)


def _well_order(well: str) -> tuple:
    match = re.fullmatch(r"([A-Z]+)(\d+)", str(well))
    if not match:
        return (99, 999)
    letters, number = match.groups()
    row = 0
    for character in letters:
        row = row * 26 + (ord(character) - 64)
    return (row, int(number))


def check_doses_are_reachable(design: PlateDesign, source_path: str | Path, *,
                              droplet_nl: float = 2.5) -> list[str]:
    """Would the dispenser actually be able to deliver this design?

    Worth asking now rather than after the plate map has been printed and the
    cells are already seeded.
    """
    from .transfer import plan_transfers, read_destination_design, read_source_plate

    if not len(design.wells):
        return []
    source = read_source_plate(source_path)
    with _temporary_csv(design) as path:
        destination = read_destination_design(path)
    plan = plan_transfers(source, destination, droplet_nl=droplet_nl)
    return plan.problems


class _temporary_csv:
    """Write a design where the transfer reader can pick it up."""

    def __init__(self, design: PlateDesign):
        self.design = design

    def __enter__(self) -> Path:
        import tempfile
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False, encoding="utf-8")
        self.path = Path(handle.name)
        handle.close()
        write_destination_design(self.design, self.path)
        return self.path

    def __exit__(self, *_):
        self.path.unlink(missing_ok=True)


def write_destination_design(design: PlateDesign, path: str | Path) -> Path:
    """The design in the form the transfer list reads."""
    path = Path(path)
    frame = design.wells.rename(columns={"well": "Well", "compound": "Compound",
                                         "dose": "Final conc",
                                         "assay_volume": "Assay volume",
                                         "role": "Role"})
    frame[["Destination Plate", "Well", "Compound", "Final conc",
           "Assay volume", "Role"]].to_csv(path, index=False)
    return path


def write_plate_map(design: PlateDesign, path: str | Path) -> Path:
    """The design drawn as the plate, for printing and sticking on the bench."""
    path = Path(path)
    design.as_grid().to_csv(path)
    return path
