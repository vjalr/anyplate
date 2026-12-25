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
    # True when nobody said how big the matrix should be, so it may be shrunk
    # to whatever the dose series can actually fill.
    size_was_assumed: bool = False
    # Set when an assumed size was cut down to what the series could fill.
    shrunk_from: tuple[int, int] | None = None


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
    keep_edges_empty: bool | None = None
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
        # A plan that does not fit comes back with no wells at all, and asking
        # how many it used must answer none rather than raising.
        if not len(self.wells) or "well" not in self.wells.columns:
            return 0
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
        # The matrix uses the top doses of each series, stepping down. If it
        # was asked for larger than the series are, shrink it to fit rather
        # than refuse: a smaller matrix is a real experiment, and the person
        # is told what it became. Only an explicit size is held to.
        rows = first.concentrations()[:combo.rows]
        columns = second.concentrations()[:combo.columns]
        if (len(rows) < combo.rows or len(columns) < combo.columns):
            if combo.size_was_assumed:
                combo.shrunk_from = (combo.rows, combo.columns)
                combo.rows, combo.columns = len(rows), len(columns)
            else:
                raise DesignError(
                    f"The {combo.rows} x {combo.columns} matrix of "
                    f"{combo.first} and {combo.second} needs more doses than "
                    f"their series have: {combo.first} has {len(rows)} and "
                    f"{combo.second} has {len(columns)}. Either add dose "
                    f"points, or ask for a "
                    f"{len(rows)} x {len(columns)} matrix.")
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


def _wells_needed(items: list[dict]) -> int:
    """How many wells the conditions add up to, before placing any."""
    return sum(int(item.get("replicates") or 1) for item in items)


def _usable_wells(plan: Plan, needed: int = 0) -> list[str]:
    """Which wells the design may use.

    The outer ring evaporates faster than the rest of the plate, which shifts
    its readings by 10 to 20 per cent over a few days and has no bearing on
    what was pipetted into it. A careful screener fills it with medium and
    uses the inside. So that is the default here whenever the design fits
    inside, rather than something to remember to ask for.
    """
    rows, columns = PLATE_SHAPES[plan.plate]

    def grid(skip_edges: bool) -> list[str]:
        out = []
        for row in range(rows):
            for column in range(1, columns + 1):
                if skip_edges and (row in (0, rows - 1)
                                   or column in (1, columns)):
                    continue
                out.append(f"{index_to_row_label(row)}{column}")
        return out

    if plan.keep_edges_empty is False:        # the person asked to use them
        return grid(False)
    if plan.keep_edges_empty is True:         # the person asked to avoid them
        return grid(True)
    inside = grid(True)                       # nobody said: fit inside if it fits
    return inside if len(inside) >= needed else grid(False)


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
    wells = _usable_wells(plan, needed=_wells_needed(items))

    control_wells = sum(control.wells for control in plan.controls)
    needed = sum(item["replicates"] for item in items) + control_wells
    problems, notes = [], []
    if needed > len(wells):
        problems.append(
            f"The plan needs {needed} wells but only {len(wells)} are available "
            f"on a {plan.plate}-well plate"
            + (" with the edges kept empty" if plan.keep_edges_empty else "")
            + ". "
            + (f"A {next((size for size in (96, 384, 1536) if size >= needed), 1536)}"
               "-well plate would hold it. "
               if needed <= 1536 else "")
            + "Or reduce the doses or the replicates.")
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
                # The label is what gets printed on the plate map and stuck on
                # the bench, so it must name the compound to pipette. "positive"
                # tells nobody to reach for BzCl.
                "role": role,
                "label": (f"{control.compound} {control.dose}"
                          if control.compound and control.dose
                          else control.compound or control.name),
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

    for combo in plan.combinations:
        if combo.shrunk_from:
            was_rows, was_columns = combo.shrunk_from
            notes.append(
                f"{combo.first} x {combo.second}: the matrix was assumed to be "
                f"{was_rows} by {was_columns}, but the dose series only reach "
                f"{combo.rows} by {combo.columns}, so that is what was built. "
                f"Add dose points to either compound for a larger matrix.")

    if plan.keep_edges_empty is True:
        notes.append("Edge wells left empty, because you asked for it.")
    elif plan.keep_edges_empty is False:
        notes.append(
            "Edge wells used, because you asked for them. Evaporation there "
            "shifts the reading by 10 to 20 per cent over a few days.")
    elif len(frame) and not any(
            _well_order(w)[0] in (1, PLATE_SHAPES[plan.plate][0])
            or _well_order(w)[1] in (1, PLATE_SHAPES[plan.plate][1])
            for w in frame["well"].unique()):
        notes.append(
            "Edge wells left empty and the design laid out inside them, "
            "because the outer ring evaporates faster than the rest of the "
            "plate. Fill it with medium. Say 'use the edge wells' if you "
            "would rather have the room.")
    else:
        notes.append(
            "The design does not fit inside the outer ring, so edge wells "
            "are in use. Evaporation there shifts the reading by 10 to 20 "
            "per cent over a few days.")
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
    """The design drawn as the plate, for printing and sticking on the bench.

    Two grids, not one: the labels, and then which wells are controls. A grid
    of labels alone loses that "BzCl" is the positive control, and without
    that the analysis has no floor to normalise against and cannot work out a
    Z'-factor.
    """
    path = Path(path)
    labels = design.as_grid("label")
    roles = design.as_grid("role")
    lines = ["Plate layout: condition"]
    lines.append("," + ",".join(str(c) for c in labels.columns))
    for name, row in labels.iterrows():
        lines.append(str(name) + "," + ",".join(str(v) for v in row.tolist()))
    lines += ["", "Plate layout: role"]
    lines.append("," + ",".join(str(c) for c in roles.columns))
    for name, row in roles.iterrows():
        lines.append(str(name) + "," + ",".join(str(v) for v in row.tolist()))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------- free text

_FOLD_WORDS = {"half": 2.0, "two": 2.0, "twofold": 2.0, "three": 3.0,
               "threefold": 3.0, "four": 4.0, "five": 5.0, "ten": 10.0}
_REPLICATE_WORDS = {"singlicate": 1, "duplicate": 2, "triplicate": 3,
                    "quadruplicate": 4}
_CONTROL_WORDS = {
    "dmso": "vehicle", "vehicle": "vehicle", "untreated": "untreated",
    "media": "untreated", "medium": "untreated", "blank": "blank",
    "positive": "positive", "staurosporine": "positive",
    "benzethonium": "positive", "bzcl": "positive", "benzethonium chloride": "positive",
    "puromycin": "positive", "triton": "positive", "digitonin": "positive",
    "negative": "vehicle",
}
_NOT_A_COMPOUND = {
    "test", "use", "using", "with", "and", "the", "a", "an", "at", "from",
    "down", "in", "of", "for", "to", "plate", "wells", "well", "dose", "doses",
    "point", "points", "step", "steps", "fold", "dilution", "serial", "range",
    "replicate", "replicates", "control", "controls", "matrix", "combination",
    "combine", "combo", "synergy", "against", "each", "per", "also", "plus",
    "include", "add", "want", "would", "like", "please", "then", "i", "we",
    "columns", "rows", "concentration", "concentrations", "top", "starting",
    "start", "run", "screen", "cells", "line", "lines", "but", "same", "down",
    "maybe", "so", "whether", "kills", "kill", "see", "want", "need", "needs",
    "cross", "grid", "matrix", "put", "them", "goes", "go", "nothing", "over",
    "usual", "two", "both", "either", "together", "look", "looking", "first",
    "second", "next", "then", "this", "that", "these", "those", "its", "their",
}



_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "sixteen": 16, "twenty": 20, "twentyfour": 24, "thirty": 30,
}
_WORD_UNITS = [
    (r"\bmicro\s*-?\s*molar\b", "uM"), (r"\bnano\s*-?\s*molar\b", "nM"),
    (r"\bmilli\s*-?\s*molar\b", "mM"), (r"\bpico\s*-?\s*molar\b", "pM"),
    (r"\bmicro\s*-?\s*mol(?:es)?\b", "uM"), (r"\bmolar\b", "M"),
    (r"\bper\s*cent\b", "%"), (r"\bpercent\b", "%"),
    (r"\bmicrolit(?:re|er)s?\b", "ul"), (r"\bnanolit(?:re|er)s?\b", "nl"),
]


def _plain_words(text: str) -> str:
    """Rewrite the ways people actually write numbers and units.

    "seven points, three-fold, thirty micromolar" has to reach the same place
    as "7 doses, 3-fold, 30 uM", or the box is a template with extra steps.
    """
    out = str(text)
    for pattern, replacement in _WORD_UNITS:
        out = re.sub(pattern, replacement, out, flags=re.I)
    for word, value in sorted(_WORD_NUMBERS.items(), key=lambda kv: -len(kv[0])):
        # a number word only where a number would make sense, so a compound
        # called "Ten-O-Six" is not rewritten into nonsense
        out = re.sub(rf"\b{word}\b(?=\s*(?:-?\s*fold|points?|doses?|steps?|"
                     rf"concentrations?|dilutions?|replicates?|wells?|uM|nM|mM|pM|M\b|%))",
                     str(value), out, flags=re.I)
        out = re.sub(rf"(?<=\bfrom\s)\b{word}\b", str(value), out, flags=re.I)
        out = re.sub(rf"(?<=\bat\s)\b{word}\b", str(value), out, flags=re.I)
    out = re.sub(r"\bin\s+triplicate\b", "3 replicates", out, flags=re.I)
    out = re.sub(r"\bin\s+duplicate\b", "2 replicates", out, flags=re.I)
    out = re.sub(r"\bn\s*=\s*(\d+)", r"\1 replicates", out, flags=re.I)
    out = re.sub(r"\b(\d+)\s*wells?\s+each\b", r"\1 replicates", out, flags=re.I)
    out = re.sub(r"\bx\s*(\d+)\s+each\b", r"\1 replicates", out, flags=re.I)
    out = re.sub(r"\bctrls?\b", "controls", out, flags=re.I)
    out = re.sub(r"\busual\s+controls\b", "DMSO vehicle and untreated controls",
                 out, flags=re.I)
    return out


def _looks_like_compound(text: str) -> bool:
    word = text.strip().strip(",.;:")
    if not word or len(word) > 40:
        return False
    if word.lower() in _NOT_A_COMPOUND:
        return False
    return bool(re.search(r"[^\W\d_]", word))


def _clean_compound(text: str) -> str:
    """Strip the words people put in front of a compound name."""
    words = re.split(r"\s+", text.strip().strip(",.;:"))
    while words and words[0].lower().strip(",.;:") in _NOT_A_COMPOUND:
        words.pop(0)
    # Only from the front, and never a single character: "Compound A" and
    # "Drug X" end in the part that identifies them.
    while (len(words) > 1 and len(words[-1].strip(",.;:")) > 1
           and words[-1].lower().strip(",.;:") in _NOT_A_COMPOUND):
        words.pop()
    return " ".join(words).strip().strip(",.;:").strip()


def understand(text: str) -> tuple[Plan, list[str]]:
    """Read an experiment described in ordinary words.

    Returns the plan and a list of plain sentences saying what was understood
    and what was assumed, so nothing is silently invented. Anything this cannot
    work out is left at a stated default rather than guessed at quietly.

    It is deliberately forgiving: a researcher should be able to type the way
    they would describe the experiment to a colleague.
    """
    said = _plain_words(text or "")
    notes: list[str] = []
    plan = Plan()

    lowered = said.lower()

    # ---- plate size
    plate_match = (re.search(r"\b(1536|384|96|24|12|6)[\s-]*(?:well|w\b)", lowered)
                   or re.search(r"\b(1536|384|96|24|12|6)[\s-]*plate", lowered)
                   or re.search(r"plate[\s:-]*(1536|384|96|24|12|6)\b", lowered)
                   or re.search(r"\bon\s+(?:a\s+)?(1536|384|96)\b", lowered))
    if plate_match:
        plan.plate = int(plate_match.group(1))
        notes.append(f"Plate: {plan.plate}-well, because you said so.")
    else:
        notes.append(f"Plate: {plan.plate}-well, assumed. Say '384-well' to change it.")

    # ---- replicates
    replicate_match = re.search(r"(\d+)\s*(?:technical\s*)?replicat", lowered)
    if replicate_match:
        plan.replicates = max(1, int(replicate_match.group(1)))
        notes.append(f"Replicates: {plan.replicates}, because you said so.")
    else:
        for word, count in _REPLICATE_WORDS.items():
            if word in lowered:
                plan.replicates = count
                notes.append(f"Replicates: {count}, from '{word}'.")
                break
        else:
            notes.append(f"Replicates: {plan.replicates}, assumed.")

    # ---- assay volume
    volume_match = re.search(r"(\d+(?:\.\d+)?)\s*(ul|µl|μl|nl|ml)\b(?![^.]*\bdrop)",
                             lowered)
    if volume_match and "volume" in lowered:
        plan.assay_volume = f"{volume_match.group(1)} {volume_match.group(2)}"
        notes.append(f"Assay volume: {plan.assay_volume}.")

    if re.search(r"use\s+(?:the\s+)?(?:outer|edge|whole|full|entire)", lowered):
        plan.keep_edges_empty = False
    elif re.search(r"(?:keep|leave|avoid|skip)\w*\s+(?:the\s+)?(?:outer|edge)",
                   lowered):
        plan.keep_edges_empty = True

    # ---- controls the person named outright: "BzCl as a positive control".
    # Done before the dose series, or "BzCl at 100 uM as a control" would also
    # be read as a compound to titrate.
    named_controls: set[str] = set()
    declared = re.compile(
        r"\b(?P<name>[A-Za-z][\w\-]{0,28}(?:\s+[A-Za-z][\w\-]{0,20})?)\s+"
        r"(?:at\s+(?P<dose>\d*\.?\d+\s*(?:[munpfµμ]?[mM]|%))\s+)?"
        r"as\s+(?:a|an|the)?\s*"
        r"(?P<role>positive|negative|vehicle|killing|kill|background|blank)?\s*"
        r"control", re.I)
    for match in declared.finditer(said):
        raw = _clean_compound(match.group("name"))
        if not _looks_like_compound(raw):
            continue
        role = (match.group("role") or "").lower()
        role = {"killing": "positive", "kill": "positive",
                "background": "blank"}.get(role, role)
        if not role:
            role = _CONTROL_WORDS.get(raw.lower(), "positive")
        wells = max(8, plan.replicates * 4)
        # both searches run over the lowercased text, so the name must be
        # lowercased too or "24 wells of BzCl" never matches
        lower_name = re.escape(raw.lower())
        count = (re.search(rf"(\d+)\s*wells?[^.]{{0,24}}?{lower_name}", lowered)
                 or re.search(rf"{lower_name}[^.]{{0,70}}?(\d+)\s*wells?", lowered))
        if count:
            wells = int(count.group(1))
        plan.controls.append(Control(name=role, wells=wells, compound=raw,
                                     dose=match.group("dose")))
        named_controls.add(raw.lower())
        notes.append(
            f"Control '{raw}' used as the {role} control"
            + (f" at {match.group('dose')}" if match.group("dose") else "")
            + (f", {wells} wells." if count else f", {wells} wells (count assumed)."))

    # ---- dose series: "<compound> from 40 uM, 8 doses, 3-fold"
    # At most three words before the dose, so a sentence like "I want to screen
    # Drug X at 10 uM" yields "Drug X" rather than the whole clause.
    series_pattern = re.compile(
        r"(?P<name>[A-Za-z][\w'\-]*(?:\s+[A-Za-z0-9][\w'\-]*){0,2})\s*:?\s*"
        r"(?:from|at|starting(?:\s+at)?|top(?:\s+dose)?(?:\s+of)?|,)?\s*"
        r"(?<![\d.])(?P<dose>\d*\.?\d+)\s*(?P<unit>[munpfµμ]?[mM]|%)\b",
        re.I)
    seen: set[str] = set()
    for match in series_pattern.finditer(said):
        name = _clean_compound(match.group("name"))
        if not _looks_like_compound(name) or name.lower() in seen:
            continue
        if name.lower() in _CONTROL_WORDS or name.lower() in named_controls:
            continue
        # Only look forward, and stop at the next compound's dose, or one
        # compound's "10 doses, half-log" is read as the next one's too.
        rest = said[match.end():match.end() + 160]
        following = series_pattern.search(rest)
        window = (rest[:following.start()] if following else rest).lower()

        points = re.search(
            r"(\d+)\s*(?:[a-z-]+\s+)?(?:dose|point|concentration|step|dilution)",
            window)
        doses = int(points.group(1)) if points else 8
        fold = re.search(r"(\d+(?:\.\d+)?)\s*[-\s]?fold|1\s*[:/]\s*(\d+(?:\.\d+)?)",
                         window)
        word_fold = re.search(r"\b(half|two|three|four|five|ten)[\s-]?fold", window)
        if fold:
            dilution = float(fold.group(1) or fold.group(2))
        elif word_fold:
            dilution = _FOLD_WORDS[word_fold.group(1)]
            fold = word_fold
        elif "half log" in window or "half-log" in window:
            dilution = 10 ** 0.5
        elif "log" in window and "dilution" in window:
            dilution = 10.0
        else:
            dilution = 3.0
        seen.add(name.lower())
        plan.series.append(Series(compound=name,
                                  top_dose=f"{match.group('dose')} {match.group('unit')}",
                                  dilution=dilution, doses=doses))
        detail = [f"top {match.group('dose')} {match.group('unit')}",
                  f"{doses} doses" + ("" if points else " (assumed)"),
                  f"{dilution:g}-fold" + ("" if fold else " (assumed)")]
        notes.append(f"{name}: {', '.join(detail)}.")

    # ---- a compound can be named well before its dose: "Drug Alpha kills the
    # cells, so a dose range from 30 uM". Find the names first, then the
    # nearest dose after each, without crossing into the next name.
    named = list(re.finditer(
        r"\b(?:drugs?|compounds?|cmpds?|cpds?|molecules?|inhibitors?)\s+"
        r"(?P<name>[A-Z][\w'\-]{0,24}|[A-Za-z][\w'\-]{0,24})\b", said, re.I))
    for position, match in enumerate(named):
        full = f"{match.group(0).split()[0].rstrip('s')} {match.group('name')}"
        full = re.sub(r"^(drug|compound|cmpd|cpd|molecule|inhibitor)",
                      lambda m: m.group(1).capitalize(), full, flags=re.I)
        tail = match.group("name").lower()
        if tail in _NOT_A_COMPOUND or full.lower() in seen:
            continue
        # "Beta" and "Drug Beta" are one compound. Keep the fuller name, so
        # the plate map does not end up with "Beta" beside "Drug Alpha".
        already = next((one for one in plan.series
                        if one.compound.lower().split()[-1] == tail), None)
        if already is not None:
            if len(full) > len(already.compound):
                notes = [note.replace(already.compound, full) for note in notes]
                already.compound = full
                seen.add(full.lower())
            continue
        stop = (named[position + 1].start() if position + 1 < len(named)
                else len(said))
        window = said[match.end():min(stop, match.end() + 200)]
        dose_here = re.search(
            r"(?<![\d.])(?P<dose>\d*\.?\d+)\s*(?P<unit>[munpfµμ]?[mM]|%)\b",
            window)
        if not dose_here:
            continue
        after = window[dose_here.end():dose_here.end() + 160]
        points = re.search(
            r"(\d+)\s*(?:[a-z-]+\s+)?(?:dose|point|concentration|step|dilution)",
            (said[max(0, match.start() - 90):match.start()] + " " + after).lower())
        doses_n = int(points.group(1)) if points else 8
        fold = re.search(r"(\d+(?:\.\d+)?)\s*[-\s]?fold|1\s*[:/]\s*(\d+(?:\.\d+)?)",
                         after.lower())
        word_fold = re.search(r"\b(half|two|three|four|five|ten)[\s-]?fold",
                              after.lower())
        if fold:
            dilution = float(fold.group(1) or fold.group(2))
        elif word_fold:
            dilution = _FOLD_WORDS[word_fold.group(1)]
        else:
            dilution = 3.0
        seen.add(full.lower())
        plan.series.append(Series(
            compound=full,
            top_dose=f"{dose_here.group('dose')} {dose_here.group('unit')}",
            dilution=dilution, doses=doses_n))
        notes.append(f"{full}: top {dose_here.group('dose')} "
                     f"{dose_here.group('unit')}, {doses_n} doses"
                     + ("" if points else " (assumed)")
                     + f", {dilution:g}-fold" + ("" if fold or word_fold
                                                 else " (assumed)") + ".")

    # ---- combinations: "combine A and B 6x6", "A + B in a 6 x 6 matrix"
    # People write "combine X and Y" when the series are "Drug X" and "Drug Y",
    # so the last word of a name is an alias for it, where that is unambiguous.
    known = {s.compound.lower(): s.compound for s in plan.series}
    tails: dict[str, list[str]] = {}
    for one in plan.series:
        tails.setdefault(one.compound.lower().split()[-1], []).append(one.compound)
    for tail, owners in tails.items():
        if len(owners) == 1 and tail not in known:
            known[tail] = owners[0]
    # Match only names already known from the dose series. Searching for
    # arbitrary words either side of a connector cannot work, because "x" is
    # both a connector and a compound name: "combine X and Y" reads as
    # a="combine", connector="X", b="and".
    if len(known) >= 2:
        alternation = "|".join(sorted((re.escape(k) for k in known),
                                      key=len, reverse=True))
        pairs = re.compile(
            rf"\b(?P<a>{alternation})\b"
            r"\s*(?:\+|x|×|and|with|against|versus|vs\.?)\s*"
            rf"\b(?P<b>{alternation})\b", re.I)
        for match in pairs.finditer(said):
            first = known[match.group("a").lower()]
            second = known[match.group("b").lower()]
            if first == second:
                continue
            if any(c.first == first and c.second == second
                   for c in plan.combinations):
                continue
            window = said[match.start():match.end() + 90].lower()
            size = re.search(r"(\d+)\s*(?:x|×|by)\s*(\d+)", window)
            rows, columns = ((int(size.group(1)), int(size.group(2)))
                             if size else (6, 6))
            plan.combinations.append(Combination(
                first=first, second=second, rows=rows, columns=columns,
                size_was_assumed=size is None))
            notes.append(f"{first} x {second}: {rows} by {columns} matrix"
                         + ("." if size else ", size assumed."))

    if (not plan.combinations and len(plan.series) == 2
            and re.search(r"\b(cross|matri\w*|synerg\w*|combin\w*|combo|"
                          r"together|grid|checkerboard)\b", lowered)):
        size = re.search(r"(\d+)\s*(?:x|×|by)\s*(\d+)", lowered)
        rows, columns = ((int(size.group(1)), int(size.group(2)))
                         if size else (6, 6))
        first, second = plan.series[0].compound, plan.series[1].compound
        plan.combinations.append(Combination(
            first=first, second=second, rows=rows, columns=columns,
            size_was_assumed=size is None))
        notes.append(f"{first} x {second}: {rows} by {columns} matrix, taken "
                     "from the only two compounds you named"
                     + ("." if size else ", size assumed."))

    # ---- controls
    for word, role in _CONTROL_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", lowered):
            if any(c.name == role for c in plan.controls):
                continue
            if word in named_controls:
                continue
            count = re.search(rf"(\d+)\s*(?:wells?\s*(?:of|for)\s*)?{re.escape(word)}",
                              lowered) or re.search(
                rf"{re.escape(word)}[^.]{{0,24}}?(\d+)\s*wells?", lowered)
            wells = int(count.group(1)) if count else max(8, plan.replicates * 4)
            # Keep the compound when the word names one. "BzCl" must reach the
            # plate map as BzCl; "positive" tells nobody what to pipette.
            generic = {"vehicle", "untreated", "positive", "negative", "blank",
                       "media", "medium", "control", "dmso"}
            actual = re.search(rf"\b{re.escape(word)}\b", said, re.I)
            compound = (actual.group(0) if actual and word not in generic
                        else ("DMSO" if word == "dmso" else None))
            plan.controls.append(Control(name=role, wells=wells,
                                         compound=compound))
            notes.append(f"Control '{compound or role}'"
                         + (f" used as the {role} control" if compound else "")
                         + f": {wells} wells"
                         + ("." if count else ", count assumed."))
    if not plan.controls:
        plan.controls.append(Control(name="vehicle", wells=max(8, plan.replicates * 4)))
        notes.append("No control mentioned, so a vehicle control was added. "
                     "Without one nothing can be normalised.")

    if not plan.series:
        raise DesignError(
            "No compound and concentration were found in that. Try naming a "
            "compound with its top dose, like: 'Test Compound A from 40 uM, "
            "8 doses, 3-fold dilution, in triplicate on a 384-well plate'.")
    return plan, notes
