"""Normalise to the controls and fit dose-response curves.

The maths here is the ordinary four-parameter logistic every lab uses, so an
IC50 from anyplate should match the one GraphPad Prism or the R drc package
gives for the same wells. That is deliberate: a new tool is only trustworthy
if it agrees with the old ones.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


def absolute_ic50(bottom: float, top: float, ic50: float, hill: float,
                  level: float = 50.0) -> float:
    """The dose that brings the response down to ``level`` of the control.

    Not the same number as the fitted midpoint, and the difference matters.
    The midpoint (often reported as EC50) is halfway between a curve's own
    top and bottom, so a drug that only ever kills 60% still has one. The
    absolute IC50 is where the curve actually crosses 50% of untreated, and
    a drug that never gets there does not have one at all - which is worth
    saying out loud rather than quoting a midpoint as though it were.
    """
    if not (bottom < level < top) or ic50 <= 0 or hill == 0:
        return float("nan")
    try:
        return float(ic50 * ((top - level) / (level - bottom)) ** (1.0 / hill))
    except (ValueError, ZeroDivisionError, OverflowError):
        return float("nan")


def four_parameter_logistic(dose, bottom, top, ic50, hill):
    """The standard sigmoid curve, written so dose may be any positive number."""
    dose = np.asarray(dose, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return bottom + (top - bottom) / (1.0 + (dose / ic50) ** hill)


@dataclass
class CurveFit:
    """One fitted curve, with everything needed to report it."""

    condition: str
    plate: str
    n_points: int
    bottom: float
    top: float
    ic50: float
    hill: float
    ic50_low: float | None
    ic50_high: float | None
    r_squared: float
    note: str = ""
    bottom_assumed: bool = False
    ic50_absolute: float = float("nan")   # dose giving 50% of the untreated control
    readout: str = ""

    @property
    def ok(self) -> bool:
        return self.note == ""

    def as_dict(self) -> dict:
        return asdict(self)


def normalise(data: pd.DataFrame, low: str = "positive",
              high: str = "negative") -> pd.DataFrame:
    """Turn raw readings into a percentage of the untreated control.

    100 means the same as the untreated (negative control) wells, 0 means the
    same as the fully affected (positive control) wells. Each plate is
    normalised to its own controls, which is what makes plates comparable.

    If a plate has no positive control, 0 is taken as the floor instead, and
    a note is recorded.
    """
    data = data.copy()
    data["normalised"] = np.nan
    notes: list[str] = []

    roles = data["role"] if "role" in data.columns else pd.Series("sample", index=data.index)

    # Each readout is normalised on its own, because a plate can carry more
    # than one and they do not share a scale.
    keys = ["plate", "readout"] if "readout" in data.columns else ["plate"]
    directions: dict[str, str] = {}

    for key, group in data.groupby(keys, dropna=False):
        plate = key[0] if isinstance(key, tuple) else key
        readout = (key[1] if isinstance(key, tuple) and len(key) > 1 else "value")
        where = f"{plate}" + (f" / {readout}" if readout != "value" else "")

        plate_roles = roles.loc[group.index]
        untreated = group.loc[plate_roles == high, "value"].to_numpy(dtype=float)
        affected = group.loc[plate_roles == low, "value"].to_numpy(dtype=float)

        untreated_mean = np.nanmean(untreated) if len(untreated) else np.nan
        affected_mean = np.nanmean(affected) if len(affected) else np.nan

        # Which way does this readout run? On a viability readout the
        # untreated wells read highest. On a readout that measures death the
        # untreated wells read lowest. Both controls present, this is not a
        # judgement call -- it is simply which one is bigger.
        inverted = (np.isfinite(untreated_mean) and np.isfinite(affected_mean)
                    and affected_mean > untreated_mean)
        if inverted:
            directions[str(readout)] = "rises with effect"
            notes.append(
                f"{where}: the affected control reads higher than the untreated "
                "one, so this readout measures effect rather than survival. It "
                "has been turned around so 100 is untreated, which puts it on "
                "the same scale as the other readings.")
        else:
            directions[str(readout)] = "falls with effect"

        top_mean, floor_mean = untreated_mean, affected_mean
        if np.isnan(top_mean):
            top_mean = (np.nanmin if inverted else np.nanmax)(
                group["value"].to_numpy(dtype=float))
            notes.append(f"{where}: no {high} control, used the most extreme "
                         "reading instead.")
        if np.isnan(floor_mean):
            floor_mean = 0.0 if not inverted else np.nanmax(
                group["value"].to_numpy(dtype=float))
            notes.append(f"{where}: no {low} control, used the plate's own range "
                         "as the floor.")

        span = top_mean - floor_mean
        if not np.isfinite(span) or span == 0:
            notes.append(f"{where}: controls are identical, cannot normalise.")
            continue
        data.loc[group.index, "normalised"] = (
            (group["value"].to_numpy(dtype=float) - floor_mean) / span * 100.0)

    # 100 means untreated on every readout, so "effect" is the same quantity
    # whichever way the instrument happened to measure it.
    data["effect_percent"] = 100.0 - data["normalised"]
    data.attrs["normalisation_notes"] = notes
    data.attrs["readout_directions"] = directions
    return data


def _fit_one(doses: np.ndarray, responses: np.ndarray,
             condition: str, plate: str) -> CurveFit:
    usable = np.isfinite(doses) & np.isfinite(responses) & (doses > 0)
    doses, responses = doses[usable], responses[usable]
    distinct = len(np.unique(doses))

    blank = CurveFit(condition, plate, int(len(doses)), np.nan, np.nan,
                     np.nan, np.nan, None, None, np.nan, "")

    if distinct < 4:
        blank.note = (f"Only {distinct} different dose(s); a curve needs at least 4. "
                      "The points are still plotted.")
        return blank

    order = np.argsort(doses)
    doses, responses = doses[order], responses[order]
    top_guess = float(np.max(responses))
    bottom_guess = float(np.min(responses))
    middle = (top_guess + bottom_guess) / 2
    nearest = int(np.argmin(np.abs(responses - middle)))
    ic50_guess = float(doses[nearest]) or float(np.median(doses))

    lower = [-50, 0, doses.min() * 1e-3, 0.1]
    upper = [120, 300, doses.max() * 1e3, 10]
    try:
        parameters, covariance = curve_fit(
            four_parameter_logistic, doses, responses,
            p0=[bottom_guess, top_guess, ic50_guess, 1.0],
            bounds=(lower, upper), maxfev=20000)
    except (RuntimeError, ValueError) as error:
        blank.note = f"The curve would not fit ({type(error).__name__})."
        return blank

    # A parameter that stops exactly at its limit did not settle there because
    # the data asked it to; the fit ran out of room. That usually means the
    # curve never flattened out, and the IC50 that comes with it can be far
    # from the truth while still looking reasonable.
    # "At its limit" has to be judged on the scale the parameter lives on.
    # Bottom and top move along a line, so a fraction of the range is the
    # right measure there. IC50 and the Hill slope are bounded by multiplying
    # and dividing -- the IC50's range can cover nine orders of magnitude --
    # and on those a fraction of the range is meaningless: it would call a
    # perfectly good IC50 of 1 uM "railed" because the ceiling happens to sit
    # at 10 mM. Those are judged in log space instead.
    names = ("bottom", "top", "IC50", "Hill slope")
    railed = []
    for name, value, low, high in zip(names, parameters, lower, upper):
        if not (high > low):
            continue
        if low > 0 and high / low >= 100:                 # a multiplicative range
            if value <= 0:
                railed.append(name)
                continue
            position, floor, ceiling = (np.log10(value), np.log10(low), np.log10(high))
        else:
            position, floor, ceiling = value, low, high
        if min(position - floor, ceiling - position) <= 1e-3 * (ceiling - floor):
            railed.append(name)

    bottom, top, ic50, hill = (float(value) for value in parameters)
    predicted = four_parameter_logistic(doses, *parameters)
    residual = float(np.sum((responses - predicted) ** 2))
    total = float(np.sum((responses - np.mean(responses)) ** 2))
    r_squared = 1 - residual / total if total > 0 else np.nan

    low = high = None
    if np.all(np.isfinite(covariance)):
        error = float(np.sqrt(np.diag(covariance))[2])
        if np.isfinite(error):
            low, high = max(ic50 - 1.96 * error, 0.0), ic50 + 1.96 * error

    # When the bottom rails, the data never reached the floor, so the bottom is
    # not measurable from this experiment. One assumption rescues it: that a
    # high enough dose kills everything, which is what 0 already means on this
    # scale. Pinning the bottom there and refitting gives a usable IC50 -- but
    # only where the fit failed in the first place. Applied to a curve that did
    # settle it drags the IC50 down by a fifth while R2 barely moves, so the
    # data cannot warn you. Hence: a rescue, never a default.
    bottom_assumed = False
    free_ic50 = ic50
    if "bottom" in railed:
        def pinned(dose, top_, ic50_, hill_):
            return four_parameter_logistic(dose, 0.0, top_, ic50_, hill_)

        try:
            rescue, rescue_covariance = curve_fit(
                pinned, doses, responses,
                p0=[top_guess, ic50_guess, 1.0],
                bounds=([0, doses.min() * 1e-3, 0.1],
                        [upper[1], doses.max() * 1e3, 10]), maxfev=40000)
        except (RuntimeError, ValueError):
            pass
        else:
            rescued = pinned(doses, *rescue)
            rescue_r2 = (1 - float(np.sum((responses - rescued) ** 2)) / total
                         if total > 0 else np.nan)
            # Only accept it if the pinned curve still describes the points.
            if np.isfinite(rescue_r2) and rescue_r2 >= r_squared - 0.05:
                bottom_assumed = True
                bottom, top, ic50, hill = 0.0, *(float(v) for v in rescue)
                r_squared = rescue_r2
                low = high = None
                if np.all(np.isfinite(rescue_covariance)):
                    error = float(np.sqrt(np.diag(rescue_covariance))[1])
                    if np.isfinite(error):
                        low = max(ic50 - 1.96 * error, 0.0)
                        high = ic50 + 1.96 * error

    notes = []
    if bottom_assumed:
        notes.append(
            f"The curve never levelled off, so the bottom could not be measured. "
            f"This IC50 assumes the drug reaches full kill. Without that "
            f"assumption the fit gives {free_ic50:.3g}, which is unreliable. "
            f"Test higher doses to measure it instead of assuming it.")
    elif railed:
        notes.append(
            f"The fit hit its limit for {', '.join(railed)}, which means the curve "
            "never settled. Most often the response had not levelled off at the "
            "doses tested. Treat this IC50 as unreliable until you test further.")
    if ic50 > doses.max():
        notes.append("The IC50 is above the highest dose tested, so it is an "
                     "extrapolation. Test higher doses to measure it.")
    elif ic50 < doses.min():
        notes.append("The IC50 is below the lowest dose tested, so it is an "
                     "extrapolation. Test lower doses to measure it.")
    if r_squared < 0.8:
        notes.append("The curve fits the points poorly. Check the quality report: "
                     "one bad well can move an IC50 a long way.")
    note = " ".join(notes)

    return CurveFit(condition, plate, int(len(doses)), bottom, top, ic50, hill,
                    low, high, float(r_squared), note, bottom_assumed,
                    ic50_absolute=absolute_ic50(bottom, top, ic50, hill))


def fit_dose_response(data: pd.DataFrame, response: str = "normalised",
                      per_plate: bool = False,
                      exclude_outliers: bool = False) -> pd.DataFrame:
    """Fit one curve per condition.

    Args:
        data: wells with ``condition``, ``dose`` and a response column.
        response: which column to fit, normally the normalised one.
        per_plate: fit each plate separately instead of pooling replicates.
        exclude_outliers: leave out wells the quality check flagged. Off by
            default, because dropping data should be a decision you make on
            purpose; when you turn it on, the report records what was dropped.

    Returns:
        One row per condition, with IC50, Hill slope, R-squared and any
        warning about the fit.
    """
    for needed in ("condition", "dose"):
        if needed not in data.columns:
            raise ValueError(
                f"No '{needed}' column. A dose-response needs a plate map that "
                "says which drug and which dose was in each well.")
    if response not in data.columns:
        raise ValueError(f"No '{response}' column; run normalise() first.")

    samples = data[data.get("role", "sample") == "sample"]
    # A combination matrix is not a dose series: fitting one curve through a
    # grid of two drugs gives a meaningless IC50 and a terrible R-squared.
    # Those belong to the synergy models instead.
    if "dose_2" in samples.columns:
        samples = samples[samples["dose_2"].isna()]
    if exclude_outliers:
        from .qc import find_outliers
        flagged = find_outliers(data)
        if len(flagged):
            samples = samples.drop(index=flagged.index, errors="ignore")
    keys = ["condition"]
    if "readout" in samples.columns and samples["readout"].nunique() > 1:
        keys.append("readout")
    if per_plate:
        keys.append("plate")

    fits = []
    for key, group in samples.groupby(keys, dropna=True):
        parts = key if isinstance(key, tuple) else (key,)
        values = dict(zip(keys, parts))
        condition = values.get("condition", "")
        plate = values.get("plate", "all plates")
        fit = _fit_one(group["dose"].to_numpy(dtype=float),
                       group[response].to_numpy(dtype=float),
                       str(condition), str(plate))
        if "readout" in values:
            fit.readout = str(values["readout"])
        fits.append(fit)

    if not fits:
        return pd.DataFrame(columns=[field for field in CurveFit.__dataclass_fields__])
    return pd.DataFrame([fit.as_dict() for fit in fits]).sort_values("condition")


def curve_points(fit_row: pd.Series, doses: np.ndarray, n: int = 200):
    """Smooth x and y values for drawing one fitted curve."""
    usable = doses[np.isfinite(doses) & (doses > 0)]
    if not len(usable) or not np.isfinite(fit_row.get("ic50", np.nan)):
        return np.array([]), np.array([])
    x = np.logspace(np.log10(usable.min()), np.log10(usable.max()), n)
    y = four_parameter_logistic(x, fit_row["bottom"], fit_row["top"],
                                fit_row["ic50"], fit_row["hill"])
    return x, y


def compare_readouts(data: pd.DataFrame, death_readout: str | None = None,
                     clear_margin: float = 0.7,
                     quiet_margin: float = 0.3) -> pd.DataFrame:
    """Ask whether a compound killed the cells or only stopped them.

    One readout on its own cannot answer this. A luminescent survival signal
    falling by eighty per cent looks identical whether the cells died or
    simply stopped dividing -- and those mean very different things for a
    drug. Running a second readout that goes up when cells die separates
    them, which is the reason to run two in the first place.

    The comparison is deliberately crude: how much of the loss of survival is
    matched by a rise in the death signal, at the strongest dose tested. It
    is an indication to follow up, not a result to publish on its own.
    """
    if "readout" not in data.columns or data["readout"].nunique() < 2:
        return pd.DataFrame()

    directions = data.attrs.get("readout_directions", {})
    if death_readout is None:
        rising = [name for name, way in directions.items() if way == "rises with effect"]
        if len(rising) != 1:
            return pd.DataFrame()
        death_readout = rising[0]

    others = [name for name in data["readout"].unique() if name != death_readout]
    if not others:
        return pd.DataFrame()
    survival_readout = others[0]

    samples = data[data.get("role", "sample") == "sample"]
    rows = []
    for condition, group in samples.groupby("condition", dropna=True):
        doses = group["dose"].to_numpy(dtype=float)
        if not len(doses) or not np.isfinite(doses).any():
            continue
        top = np.nanmax(doses)
        at_top = group[group["dose"] == top]

        survival = at_top[at_top["readout"] == survival_readout]["effect_percent"]
        death = at_top[at_top["readout"] == death_readout]["effect_percent"]
        if not len(survival) or not len(death):
            continue
        lost = float(np.nanmean(survival))
        died = float(np.nanmean(death))

        if lost < 20:
            verdict = "little effect at the highest dose"
        else:
            share = died / lost if lost else np.nan
            if share >= clear_margin:
                verdict = "consistent with cells dying"
            elif share <= quiet_margin:
                verdict = ("survival falls with little matching cell death: "
                           "may be stopping growth rather than killing")
            else:
                verdict = "mixed: some cell death, less than the loss of survival"

        rows.append({
            "condition": condition,
            "top_dose": top,
            f"{survival_readout}_effect_percent": round(lost, 1),
            f"{death_readout}_effect_percent": round(died, 1),
            "death_share": round(died / lost, 2) if lost else np.nan,
            "reading": verdict,
        })
    return pd.DataFrame(rows)
