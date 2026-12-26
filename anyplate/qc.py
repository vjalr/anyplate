"""Decide whether a plate is worth analysing.

A plate can look fine and still be ruined: the edges dried out, the controls
drifted apart, one well had a bubble. These checks are the ones screening
labs run by eye, written down so they run the same way every time.

Nothing here changes your data. It only reports.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Where a plate stops being usable. Z' above 0.5 is the usual bar for a
# screening assay; between 0 and 0.5 the assay works but separates poorly.
Z_PRIME_GOOD = 0.5
Z_PRIME_USABLE = 0.0
CONTROL_CV_WARN = 20.0          # per cent
EDGE_EFFECT_WARN = 10.0         # per cent difference between edge and inside
GRADIENT_WARN = 10.0            # per cent drift from one side of the plate to the other


@dataclass
class Check:
    name: str
    verdict: str                # "pass", "warn" or "fail"
    value: float | None
    message: str

    @property
    def symbol(self) -> str:
        return {"pass": "OK", "warn": "WARN", "fail": "FAIL"}[self.verdict]


@dataclass
class PlateReport:
    plate: str
    checks: list[Check]

    @property
    def verdict(self) -> str:
        verdicts = [check.verdict for check in self.checks]
        if "fail" in verdicts:
            return "fail"
        return "warn" if "warn" in verdicts else "pass"

    def as_table(self) -> pd.DataFrame:
        return pd.DataFrame([{"plate": self.plate, "check": check.name,
                              "verdict": check.verdict, "value": check.value,
                              "detail": check.message} for check in self.checks])


def _cv(values: np.ndarray) -> float:
    values = values[~np.isnan(values)]
    if len(values) < 2 or np.mean(values) == 0:
        return float("nan")
    return float(abs(np.std(values, ddof=1) / np.mean(values)) * 100)


def z_prime(negative: np.ndarray, positive: np.ndarray) -> float:
    """Z'-factor, the standard measure of how well two controls separate.

    1 is perfect, above 0.5 is a good screening assay, below 0 means the
    controls overlap and nothing on the plate can be trusted.
    """
    negative = negative[~np.isnan(negative)]
    positive = positive[~np.isnan(positive)]
    if len(negative) < 2 or len(positive) < 2:
        return float("nan")
    separation = abs(np.mean(negative) - np.mean(positive))
    if separation == 0:
        return float("-inf")
    spread = 3 * (np.std(negative, ddof=1) + np.std(positive, ddof=1))
    return float(1 - spread / separation)


def plate_gradient(data: pd.DataFrame) -> tuple[float, float]:
    """How much the readings drift across the plate, top-to-bottom and left-to-right.

    Wells legitimately differ because they hold different doses, so comparing
    raw positions would just measure the experiment. Instead each well is
    compared with its own replicates, and only what is left over -- the part
    position explains -- is measured. Returns the percentage change across the
    full height and the full width.
    """
    # Without a plate map there is nothing to compare a well against except
    # the rest of the plate, and then a dose series looks exactly like drift.
    # Say so rather than raise a false alarm.
    keys = [key for key in ("plate", "condition", "dose", "role") if key in data.columns]
    if not any(key in data.columns for key in ("condition", "dose", "role")):
        return float("nan"), float("nan")

    rows, cols, residuals, groups = [], [], [], []
    for name, group in data.groupby(keys, dropna=False):
        values = group["value"].to_numpy(dtype=float)
        usable = ~np.isnan(values)
        if usable.sum() < 2:
            continue
        middle = np.median(values[usable])
        if middle == 0:
            continue
        rows.extend(group["row"].to_numpy()[usable])
        cols.extend(group["col"].to_numpy()[usable])
        residuals.extend((values[usable] - middle) / abs(middle) * 100)
        groups.extend([str(name)] * int(usable.sum()))

    if len(residuals) < 12:
        return float("nan"), float("nan")

    rows = np.asarray(rows, float)
    cols = np.asarray(cols, float)
    residuals = np.asarray(residuals, float)
    groups = np.asarray(groups)

    def drift(positions):
        # Only directions the replicates actually span can be judged. On a
        # plate where every repeat of a condition sits in the same column,
        # column drift is indistinguishable from the dose series itself, and
        # saying "no drift" there would be a false reassurance.
        span = positions.max() - positions.min()
        if span == 0 or np.std(positions) == 0:
            return float("nan")
        spread_within = [np.ptp(positions[groups == g]) for g in np.unique(groups)]
        # Replicates must reach across a fair part of the plate in this
        # direction. Two control columns at one edge cannot tell you what is
        # happening at the other, and reporting "no drift" from them would be
        # worse than admitting the question is open.
        if not spread_within or max(spread_within) < span / 3:
            return float("nan")
        return float(np.polyfit(positions, residuals, 1)[0] * span)

    return drift(rows), drift(cols)


# The plates an edge check can be run on, smallest first.
_PLATE_SHAPES = ((2, 3), (3, 4), (4, 6), (6, 8), (8, 12), (16, 24), (32, 48))


def plate_shape(data: pd.DataFrame) -> tuple[int, int]:
    """The physical plate these wells sit on, from the wells present.

    Rows are counted from 0 (A is 0) and columns from 1, which is the
    convention the reader uses throughout.
    """
    deepest = int(data["row"].max()) + 1
    widest = int(data["col"].max())
    for rows, columns in _PLATE_SHAPES:
        if deepest <= rows and widest <= columns:
            return rows, columns
    return deepest, widest


def _edge_wells(data: pd.DataFrame,
                shape: tuple[int, int] | None = None) -> pd.Series:
    """Which of these wells sit on the outer ring of the physical plate.

    The ring has to come from the plate, not from the wells handed in. Taking
    it from the minimum and maximum of a subset makes the "edge" the bounding
    box of whatever that subset happens to be: filter to the sample wells of
    a design that scatters its replicates, and the outermost of those
    scattered wells get called edge wells even though every one of them sits
    in the middle of the plate. The check then compares arbitrary wells with
    other arbitrary wells and reports the difference as evaporation.
    """
    rows, cols = data["row"], data["col"]
    if shape:
        deepest, widest = shape
    else:
        deepest, widest = int(rows.max()) + 1, int(cols.max())
    # row 0 is A and row deepest - 1 is the last; columns count from 1
    return ((rows == 0) | (rows == deepest - 1)
            | (cols == 1) | (cols == widest))


def check_plate(data: pd.DataFrame, plate: str) -> PlateReport:
    """Run every check on one plate."""
    plate_data = data[data["plate"] == plate]
    checks: list[Check] = []

    # Only wells the plate map accounts for are expected to hold a reading.
    # Half a plate left deliberately empty is not a failure, and calling it
    # one teaches people to ignore the verdict.
    expected = plate_data
    scope = "wells"
    if "condition" in plate_data.columns:
        # Role is not the test: a well with nothing in it still comes back
        # labelled "sample". Only a condition means the plate map named it.
        in_map = plate_data["condition"].notna()
        if in_map.any() and not in_map.all():
            expected = plate_data[in_map]
            scope = "wells the plate map uses"

    values = expected["value"].to_numpy(dtype=float)
    readable = int(np.sum(~np.isnan(values)))
    missing = len(values) - readable
    unused = len(plate_data) - len(expected)
    checks.append(Check(
        "Wells read",
        "pass" if missing == 0 else ("warn" if missing <= 0.05 * max(len(values), 1) else "fail"),
        float(readable),
        f"{readable} of {len(values)} {scope} had a number"
        + ("." if missing == 0 else f"; {missing} did not.")
        + (f" {unused} further well(s) are not in the plate map and were not"
           " expected to." if unused else "")))

    # The fallback must carry this plate's own index. A plain range index
    # lines up with the first plate and with nothing after it, which used to
    # break every file holding more than one plate.
    roles = (plate_data["role"] if "role" in plate_data.columns
             else pd.Series("sample", index=plate_data.index))
    negative = plate_data.loc[roles == "negative", "value"].to_numpy(dtype=float)
    positive = plate_data.loc[roles == "positive", "value"].to_numpy(dtype=float)

    if len(negative) >= 2 and len(positive) >= 2:
        score = z_prime(negative, positive)
        if np.isnan(score):
            verdict, message = "warn", "Could not be worked out."
        elif score >= Z_PRIME_GOOD:
            verdict, message = "pass", "Controls separate well."
        elif score >= Z_PRIME_USABLE:
            verdict, message = "warn", ("Controls separate, but not cleanly. "
                                        "Usable for a dose-response, poor for screening.")
        else:
            verdict, message = "fail", ("Controls overlap. Results from this plate "
                                        "cannot be trusted.")
        checks.append(Check("Z'-factor", verdict,
                            None if np.isnan(score) else round(score, 3),
                            message))
    else:
        checks.append(Check("Z'-factor", "warn", None,
                            "Needs at least 2 negative and 2 positive control wells. "
                            "Mark them in the plate map."))

    for label, control in (("Negative controls", negative), ("Positive controls", positive)):
        if len(control) >= 2:
            spread = _cv(control)
            verdict = "pass" if spread <= CONTROL_CV_WARN else "warn"
            checks.append(Check(f"{label} spread", verdict, round(spread, 1),
                                f"Variation between {label.lower()} is {spread:.1f}%" +
                                ("." if verdict == "pass"
                                 else f", above the usual {CONTROL_CV_WARN:.0f}% limit.")))

    # Edge effects: compare like with like, using whichever role has most wells.
    # Wells the plate map does not name are left out. A design that
    # deliberately keeps its outer wells empty would otherwise be compared
    # against buffer and warned about an edge effect it does not have.
    mapped = plate_data
    mapped_roles = roles
    if "condition" in plate_data.columns:
        named = plate_data["condition"].notna()
        mapped = plate_data[named]
        mapped_roles = roles[named]
    if len(mapped) >= 24:
        plate_data_for_edges = mapped
        busiest = (mapped_roles.value_counts().idxmax()
                   if len(mapped_roles) else "sample")
        same_role = plate_data_for_edges[mapped_roles == busiest]
        if len(same_role) >= 12:
            # the ring of the plate the file came from, not of this subset
            shape = plate_shape(plate_data)
            on_ring = _edge_wells(same_role, shape)
            edge = same_role.loc[on_ring, "value"].to_numpy(dtype=float)
            inside = same_role.loc[~on_ring, "value"].to_numpy(dtype=float)
            edge, inside = edge[~np.isnan(edge)], inside[~np.isnan(inside)]
            if len(edge) < 3 and len(inside) >= 3:
                checks.append(Check(
                    "Edge effect", "pass", None,
                    f"No {busiest} wells sit on the outer ring of this "
                    f"{shape[0] * shape[1]}-well plate, so evaporation there "
                    f"cannot reach them. That is the right way round."))
            elif len(edge) >= 3 and len(inside) >= 3 and np.mean(inside) != 0:
                difference = (np.mean(edge) - np.mean(inside)) / np.mean(inside) * 100
                verdict = "pass" if abs(difference) <= EDGE_EFFECT_WARN else "warn"
                direction = "higher" if difference > 0 else "lower"
                checks.append(Check("Edge effect", verdict, round(float(difference), 1),
                                    f"Edge wells read {abs(difference):.1f}% {direction} "
                                    f"than inner wells ({busiest} wells)." +
                                    ("" if verdict == "pass"
                                     else " Often evaporation; consider filling the outer wells with buffer.")))

    down, across = plate_gradient(plate_data)
    for label, drift, extent in (("top to bottom", down, "down"),
                                 ("left to right", across, "across")):
        if np.isnan(drift):
            if not any(key in plate_data.columns for key in ("condition", "dose", "role")):
                checks.append(Check(
                    f"Drift {label}", "warn", None,
                    "Could not be checked without a plate map: with nothing saying "
                    "what each well held, a dose series cannot be told apart from "
                    "drift across the plate."))
                continue
            checks.append(Check(
                f"Drift {label}", "warn", None,
                f"Could not be checked: every repeat of a condition sits in the same "
                f"{'column' if extent == 'across' else 'row'}, so drift {label} cannot "
                "be told apart from the doses themselves. Spreading replicates over "
                "both directions would make it visible."))
            continue
        verdict = "pass" if abs(drift) <= GRADIENT_WARN else "warn"
        direction = "rise" if drift > 0 else "fall"
        checks.append(Check(
            f"Drift {label}", verdict, round(drift, 1),
            # Say what the percentage is a percentage of. Measured against
            # the typical reading, which is the usual convention for plate
            # uniformity and does not blow up when one end reads near zero;
            # a plate falling from 50000 to 40000 drifts by 20% of its high
            # side and 22% of its middle, and "falls by 22%" alone invites
            # the first reading of a number that is the second.
            f"Readings {direction} {label} across the plate by "
            f"{abs(drift):.1f}% of the typical reading"
            + ("." if verdict == "pass"
               else ". A drift this size is usually uneven warming, evaporation or "
                    "the dispensing order, and it biases whichever conditions sit "
                    "at that end of the plate.")))

    outliers = find_outliers(plate_data)
    if len(outliers):
        checks.append(Check("Outlier wells", "warn", float(len(outliers)),
                            "Unusual compared with their own replicates: "
                            + ", ".join(outliers["well"].head(8))
                            + ("..." if len(outliers) > 8 else "")))
    else:
        checks.append(Check("Outlier wells", "pass", 0.0,
                            "No well stood out from its replicates."))

    return PlateReport(plate=plate, checks=checks)


def find_outliers(data: pd.DataFrame, threshold: float = 3.5,
                  min_difference: float = 15.0) -> pd.DataFrame:
    """Flag wells far from their own replicate group.

    Uses the median and the median absolute deviation, so one bad well cannot
    hide another. Wells are only compared with wells of the same condition and
    dose, and a group needs at least three wells. With triplicates this finds
    an obvious bad well but cannot be strict: treat it as something to look
    at, not proof.

    A well must be both statistically odd and meaningfully different (by
    default at least 15% from the group median). Without that second rule,
    three nearly identical wells make the third one look like an outlier
    because the spread between them is almost zero.
    """
    keys = [key for key in ("plate", "condition", "dose", "role")
            if key in data.columns]
    if not keys:
        return data.iloc[0:0]

    flagged = []
    for _, group in data.groupby(keys, dropna=False):
        values = group["value"].to_numpy(dtype=float)
        usable = ~np.isnan(values)
        if usable.sum() < 3:
            continue
        median = np.median(values[usable])
        apart = np.abs(values[usable] - median)
        deviation = np.median(apart)
        relative = (np.abs(values - median) / abs(median) * 100 if median
                    else np.full_like(values, np.inf))

        if deviation > 0:
            scores = 0.6745 * (values - median) / deviation
            odd = np.abs(scores) > threshold
        else:
            # A median absolute deviation of zero does not mean there is
            # nothing to find; it usually means the opposite. In a triplicate
            # reading 100, 100, 10 the deviations are 0, 0 and 90, whose
            # median is 0 -- the two good wells agree exactly and the bad one
            # is as obvious as it could be. Dividing by that zero is
            # impossible, so this used to give up and report a clean plate.
            # Fall back to the mean distance from the median, scaled to match
            # the MAD on normal data, and failing that treat any well that
            # differs at all as odd. The relative rule below still has to
            # agree before anything is flagged, so wells that merely differ
            # in the last digit are not reported.
            # With the MAD at zero, at least half the wells sit exactly on
            # the median, so the median is not an average but a consensus,
            # and any well off it is outside the agreement. Estimating a
            # spread instead would be worse than useless here: in 100, 100,
            # 10 the one bad well is the only thing contributing to the
            # estimate, so it inflates the yardstick it is measured against
            # and hides itself. The relative rule below still decides whether
            # the difference is large enough to be worth reporting.
            odd = np.abs(values - median) > 0

        hit = usable & odd & (relative > min_difference)
        if hit.any():
            flagged.append(group[hit])
    return pd.concat(flagged) if flagged else data.iloc[0:0]


def check_all(data: pd.DataFrame) -> list[PlateReport]:
    """Run the checks on every plate in the table.

    A plate can carry more than one readout, and they do not share a scale: a
    survival signal in the tens of thousands and a fluorescent death signal
    in the hundreds are different measurements of the same wells. Pooled,
    every control looks wildly variable and the Z'-factor collapses -- a
    failing verdict that is an artefact of the pooling, not the plate. So
    each readout is checked on its own.
    """
    if "readout" in data.columns and data["readout"].nunique() > 1:
        reports = []
        for (plate, readout), group in data.groupby(["plate", "readout"],
                                                    dropna=False):
            report = check_plate(group, str(plate))
            report.plate = f"{plate} / {readout}"
            reports.append(report)
        return reports
    return [check_plate(data, plate) for plate in data["plate"].unique()]
