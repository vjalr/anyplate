"""Will this plate work?

Every other part of this program looks at a plate that has already been run.
This part looks at one that has not, and says what is going to go wrong while
the compounds are still in the freezer.

The checks are the ones that ruin a plate quietly: a dose range too narrow for
a curve to have two ends, a combination matrix missing the single-agent arms
that every synergy model needs, too few control wells for Z' to mean anything,
samples sitting on the edge where the medium evaporates. None of this is
exotic. It is all obvious in hindsight, which is exactly the problem.

A warning here is cheap. The same warning after the run costs the plate, the
compound and a week.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# How much a 4PL needs on either side of the midpoint before the top and
# bottom plateaus are defined rather than extrapolated. Ten-fold each way is
# the usual rule of thumb; below about 30-fold overall a fit is guesswork.
SPAN_COMFORTABLE = 100.0
SPAN_MINIMUM = 30.0

# Below this many wells of a control, the standard deviation that goes into
# Z' is itself so uncertain that the Z' is not worth quoting.
CONTROLS_FOR_Z = 8
CONTROLS_COMFORTABLE = 12

# What a monolayer usually tolerates. Above the first, people start seeing
# solvent effects; above the second it is no longer a vehicle control problem,
# it is a solvent experiment.
SOLVENT_WATCH = 0.5
SOLVENT_BAD = 1.0

SEVERITY = {"stop": 0, "warn": 1, "note": 2}


@dataclass
class Finding:
    """One thing that will go wrong, and what to do instead."""

    severity: str           # stop, warn or note
    about: str              # the part of the design it concerns
    says: str               # what is wrong, in a sentence
    instead: str = ""       # what to change

    def line(self) -> str:
        text = f"{self.about}: {self.says}"
        return f"{text} {self.instead}".strip()


@dataclass
class Preflight:
    """Everything found, worst first."""

    findings: list[Finding] = field(default_factory=list)

    def add(self, severity: str, about: str, says: str, instead: str = "") -> None:
        self.findings.append(Finding(severity, about, says, instead))

    @property
    def ordered(self) -> list[Finding]:
        return sorted(self.findings, key=lambda f: SEVERITY.get(f.severity, 3))

    @property
    def worst(self) -> str:
        for level in ("stop", "warn", "note"):
            if any(f.severity == level for f in self.findings):
                return level
        return "clear"

    @property
    def verdict(self) -> str:
        counts = {level: sum(1 for f in self.findings if f.severity == level)
                  for level in ("stop", "warn", "note")}
        if counts["stop"]:
            return (f"{counts['stop']} thing"
                    f"{'s' if counts['stop'] > 1 else ''} to fix before running "
                    f"this plate.")
        if counts["warn"]:
            return (f"Runnable, with {counts['warn']} thing"
                    f"{'s' if counts['warn'] > 1 else ''} worth changing first.")
        if counts["note"]:
            return "Nothing wrong. A few things to be aware of."
        return "Nothing to flag. This plate should give you a usable curve."

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"severity": f.severity, "about": f.about,
             "finding": f.says, "suggestion": f.instead}
            for f in self.ordered])


# ------------------------------------------------------------------ helpers

def _row_of(well: str) -> int:
    return ord(str(well)[0].upper()) - 64


def _column_of(well: str) -> int:
    return int(str(well)[1:])


def _plate_shape(wells: pd.DataFrame) -> tuple[int, int]:
    deepest = max(_row_of(w) for w in wells["well"])
    widest = max(_column_of(w) for w in wells["well"])
    for rows, columns in ((2, 3), (3, 4), (4, 6), (8, 12), (16, 24), (32, 48)):
        if deepest <= rows and widest <= columns:
            return rows, columns
    return deepest, widest


def _role(row) -> str:
    return str(row.get("role") or "sample").lower()


def _singles(wells: pd.DataFrame) -> pd.DataFrame:
    """Sample wells holding one compound at a dose."""
    if "dose" not in wells.columns:
        return wells.iloc[0:0]
    one = wells[wells["role"].fillna("sample").str.lower().eq("sample")
                if "role" in wells.columns else slice(None)]
    one = one[one["dose"].notna()]
    if "dose_2" in one.columns:
        one = one[one["dose_2"].isna()]
    return one


# ------------------------------------------------------------------- checks

def _check_dose_range(wells: pd.DataFrame, found: Preflight) -> None:
    """A curve needs a top and a bottom. A narrow range gives neither."""
    singles = _singles(wells)
    if singles.empty or "condition" not in singles.columns:
        return
    for name, rows in singles.groupby("condition"):
        doses = pd.to_numeric(rows["dose"], errors="coerce").dropna()
        doses = doses[doses > 0]
        if len(doses.unique()) < 2:
            continue
        span = float(doses.max() / doses.min())
        points = len(doses.unique())
        unit = str(rows["unit"].dropna().iloc[0]) if "unit" in rows.columns \
            and rows["unit"].notna().any() else ""
        range_text = f"{doses.min():g} to {doses.max():g} {unit}".strip()

        if span < SPAN_MINIMUM:
            found.add("stop", name,
                      f"the dose range spans only {span:.0f}-fold "
                      f"({range_text}), which cannot define both ends of a "
                      f"curve.",
                      "Widen it to at least 100-fold, or expect an IC50 with "
                      "no confidence interval worth quoting.")
        elif span < SPAN_COMFORTABLE:
            found.add("warn", name,
                      f"the dose range spans {span:.0f}-fold ({range_text}). "
                      f"A 4PL needs roughly ten-fold either side of the "
                      f"midpoint to pin down the plateaus.",
                      "If the IC50 lands near either end, the fit will "
                      "extrapolate rather than measure.")

        if points < 5:
            found.add("warn", name,
                      f"{points} dose points for a four-parameter curve.",
                      "Five is the bare minimum and six to eight is usual; "
                      "with four, the fit has as many parameters as data.")

        # A series with uneven steps wastes points where nothing happens
        steps = np.diff(np.log10(np.sort(doses.unique())))
        if len(steps) > 2 and steps.std() > 0.15:
            found.add("note", name,
                      "the dilution steps are uneven, so the points are not "
                      "evenly spread across the curve.",
                      "Even steps on a log scale put every point where it "
                      "does the most work.")


def _check_combinations(wells: pd.DataFrame, found: Preflight) -> None:
    """Every synergy model compares the pair against each drug alone."""
    if "dose_2" not in wells.columns or wells["dose_2"].isna().all():
        return
    pairs = wells[wells["dose_2"].notna()]
    singles = _singles(wells)
    alone = set()
    if not singles.empty and "condition" in singles.columns:
        for name, rows in singles.groupby("condition"):
            doses = pd.to_numeric(rows["dose"], errors="coerce").dropna()
            alone |= {(str(name), round(float(d), 10)) for d in doses}

    for label, rows in pairs.groupby("condition"):
        names = [part.strip() for part in str(label).split("+")]
        if len(names) != 2:
            continue
        first, second = names
        want_a = {round(float(d), 10) for d in
                  pd.to_numeric(rows["dose"], errors="coerce").dropna()}
        want_b = {round(float(d), 10) for d in
                  pd.to_numeric(rows["dose_2"], errors="coerce").dropna()}
        have_a = {d for n, d in alone if n == first}
        have_b = {d for n, d in alone if n == second}
        missing_a = sorted(want_a - have_a)
        missing_b = sorted(want_b - have_b)

        if not have_a or not have_b:
            which = first if not have_a else second
            found.add("stop", label,
                      f"the matrix has no wells of {which} on its own, so "
                      f"there is nothing to compare the combination against.",
                      "Bliss, Loewe, HSA and ZIP all need both single-agent "
                      "arms at the same doses. Without them no synergy score "
                      "can be computed from this plate.")
        elif missing_a or missing_b:
            short = missing_a[:3] + missing_b[:3]
            found.add("warn", label,
                      f"{len(missing_a) + len(missing_b)} of the matrix doses "
                      f"have no matching single-agent well "
                      f"(for example {', '.join(f'{d:g}' for d in short[:3])}).",
                      "Those rows and columns of the synergy matrix will come "
                      "back empty. Add the single-agent wells at the same "
                      "doses, or drop those doses from the matrix.")

        if len(want_a) < 3 or len(want_b) < 3:
            found.add("warn", label,
                      f"the matrix is {len(want_a)} by {len(want_b)}.",
                      "Below about 4 by 4 a synergy surface is too coarse to "
                      "tell a real interaction from one noisy well.")


def _check_controls(wells: pd.DataFrame, found: Preflight) -> None:
    """Z' is a ratio of standard deviations, and those need wells."""
    if "role" not in wells.columns:
        found.add("stop", "Controls",
                  "no wells are marked as controls.",
                  "Without a positive and a negative control there is no Z', "
                  "no normalisation and no way to tell a dead plate from a "
                  "working one.")
        return

    roles = wells["role"].fillna("sample").str.lower()
    negatives = int(roles.isin({"negative", "vehicle", "untreated"}).sum())
    positives = int(roles.isin({"positive", "kill", "max"}).sum())

    for count, what in ((negatives, "negative"), (positives, "positive")):
        if count == 0:
            found.add("stop", "Controls",
                      f"there are no {what} control wells.",
                      "Z' and normalisation both need them. Nothing "
                      "downstream of the raw numbers will run.")
        elif count < CONTROLS_FOR_Z:
            found.add("warn", "Controls",
                      f"{count} {what} control wells.",
                      f"Below {CONTROLS_FOR_Z} the standard deviation is "
                      f"itself so uncertain that the Z' it produces can swing "
                      f"by several tenths. {CONTROLS_COMFORTABLE} is the "
                      f"usual minimum for a screening plate.")
        elif count < CONTROLS_COMFORTABLE:
            found.add("note", "Controls",
                      f"{count} {what} control wells gives a workable Z', "
                      f"though {CONTROLS_COMFORTABLE} is the usual minimum "
                      f"for a screen.")

    # Controls bunched in one place cannot be told apart from drift
    for which, names in (("negative", {"negative", "vehicle", "untreated"}),
                         ("positive", {"positive", "kill", "max"})):
        chosen = wells[roles.isin(names)]
        if len(chosen) < 4:
            continue
        rows = {_row_of(w) for w in chosen["well"]}
        columns = {_column_of(w) for w in chosen["well"]}
        if len(rows) < 2 or len(columns) < 2:
            found.add("warn", "Controls",
                      f"every {which} control sits in the same "
                      f"{'row' if len(rows) < 2 else 'column'}.",
                      "If the plate drifts across that direction the drift "
                      "lands entirely on the controls, and the normalisation "
                      "carries it into every sample.")


def _check_edges(wells: pd.DataFrame, found: Preflight) -> None:
    """The outer ring evaporates faster than the rest of the plate."""
    rows_n, columns_n = _plate_shape(wells)
    mapped = wells
    if "condition" in wells.columns:
        mapped = wells[wells["condition"].notna()]
    if mapped.empty:
        return
    on_edge = mapped[[
        _row_of(w) in (1, rows_n) or _column_of(w) in (1, columns_n)
        for w in mapped["well"]]]
    if on_edge.empty:
        return

    samples = on_edge
    if "role" in on_edge.columns:
        samples = on_edge[on_edge["role"].fillna("sample").str.lower()
                          .eq("sample")]
    free = rows_n * columns_n - len(mapped)
    share = len(on_edge) / len(mapped)

    if len(samples) and free >= len(on_edge):
        found.add("warn", "Plate edge",
                  f"{len(samples)} sample wells sit on the outer ring, where "
                  f"evaporation typically shifts the signal by 10 to 20 per "
                  f"cent over a few days.",
                  f"There are {free} unused wells inside. Moving the samples "
                  f"in and filling the ring with medium costs nothing.")
    elif len(samples):
        found.add("note", "Plate edge",
                  f"{len(samples)} sample wells are on the outer ring and the "
                  f"plate is too full to move them.",
                  "The edge check after the run will tell you whether it "
                  "mattered.")
    elif share > 0:
        found.add("note", "Plate edge",
                  "only controls sit on the outer ring, which is the right "
                  "way round.")


def _check_replicates(wells: pd.DataFrame, found: Preflight) -> None:
    """How small a difference this plate can actually resolve."""
    if "condition" not in wells.columns:
        return
    samples = wells
    if "role" in wells.columns:
        samples = wells[wells["role"].fillna("sample").str.lower().eq("sample")]
    if samples.empty:
        return

    keys = ["condition"]
    for extra in ("dose", "dose_2"):
        if extra in samples.columns:
            keys.append(extra)
    counts = samples.groupby(keys, dropna=False).size()
    if counts.empty:
        return
    usual = int(counts.mode().iloc[0])

    if usual < 2:
        found.add("stop", "Replicates",
                  "most conditions appear in a single well.",
                  "With one well there is no error bar, no outlier test and "
                  "no way to separate a real effect from a pipetting slip.")
    elif usual == 2:
        found.add("warn", "Replicates",
                  "most conditions have two wells.",
                  "Two wells can disagree but cannot say which one is wrong. "
                  "Three is the point at which an outlier becomes visible.")
    else:
        # Smallest difference resolvable at 80% power, two-sided, alpha 0.05,
        # at a plate CV of 10%, which is typical of a well-run assay.
        detectable = 2.8 * 10.0 * np.sqrt(2.0 / usual)
        found.add("note", "Replicates",
                  f"{usual} wells per condition. At a typical 10 per cent "
                  f"well-to-well CV that resolves a difference of about "
                  f"{detectable:.0f} per cent.",
                  "A smaller effect than that will not clear the noise, "
                  "whatever the curve says.")

    uneven = counts[counts != usual]
    if len(uneven) and len(uneven) < len(counts) / 2:
        found.add("note", "Replicates",
                  f"{len(uneven)} conditions have a different number of wells "
                  f"from the other {len(counts) - len(uneven)}.",
                  "Not wrong, but those points carry different weight in the "
                  "fit than the rest.")


def _check_solvent(wells: pd.DataFrame, found: Preflight,
                   stock_mm: float, well_ul: float) -> None:
    """How much solvent the top dose implies, as a share of the well."""
    singles = _singles(wells)
    if singles.empty or "unit" not in singles.columns:
        return
    micromolar = singles[singles["unit"].astype(str).str.lower()
                         .isin({"um", "µm", "umol/l", "micromolar"})]
    if micromolar.empty:
        return
    doses = pd.to_numeric(micromolar["dose"], errors="coerce").dropna()
    if doses.empty:
        return
    top = float(doses.max())
    # volume of stock needed = dose * well volume / stock concentration
    share = 100.0 * (top / 1000.0) / stock_mm

    if share > SOLVENT_BAD:
        found.add("stop", "Solvent",
                  f"the top dose of {top:g} uM from a {stock_mm:g} mM stock "
                  f"puts {share:.1f} per cent solvent in the well.",
                  f"Most cells show effects above {SOLVENT_WATCH:g} per cent. "
                  f"Use a more concentrated stock, or expect to be measuring "
                  f"the solvent.")
    elif share > SOLVENT_WATCH:
        found.add("warn", "Solvent",
                  f"the top dose implies {share:.2f} per cent solvent from a "
                  f"{stock_mm:g} mM stock.",
                  f"That is above the {SOLVENT_WATCH:g} per cent most cells "
                  f"tolerate without a measurable effect of its own. Make "
                  f"sure the vehicle control matches the top dose, not the "
                  f"average.")


def _check_capacity(wells: pd.DataFrame, found: Preflight) -> None:
    """Whether the plate is so full there is no room to repeat anything."""
    rows_n, columns_n = _plate_shape(wells)
    total = rows_n * columns_n
    used = len(wells) if "condition" not in wells.columns \
        else int(wells["condition"].notna().sum())
    if used > total:
        found.add("stop", "Capacity",
                  f"the design needs {used} wells and the plate has {total}.")
    elif used / total > 0.97:
        found.add("note", "Capacity",
                  f"{used} of {total} wells used, which leaves nothing spare.",
                  "If a well fails there is nowhere to repeat it on this "
                  "plate.")


# -------------------------------------------------------------------- entry

def preflight(wells: pd.DataFrame, *, stock_mm: float = 10.0,
              well_ul: float = 50.0) -> Preflight:
    """Check a plate design before it is run.

    `wells` is a plate map: one row per well, with `well` and `condition`,
    and `dose`, `unit`, `dose_2` and `role` where the design has them.

    `stock_mm` is the compound stock strength assumed for the solvent check,
    in millimolar. `well_ul` is the volume in each well.
    """
    found = Preflight()
    if wells is None or len(wells) == 0 or "well" not in wells.columns:
        found.add("stop", "Plate", "there is no plate map to check.")
        return found

    _check_capacity(wells, found)
    _check_controls(wells, found)
    _check_dose_range(wells, found)
    _check_combinations(wells, found)
    _check_replicates(wells, found)
    _check_edges(wells, found)
    _check_solvent(wells, found, stock_mm, well_ul)
    return found
