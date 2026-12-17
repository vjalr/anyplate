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

    for plate, group in data.groupby("plate"):
        plate_roles = roles.loc[group.index]
        top_values = group.loc[plate_roles == high, "value"].to_numpy(dtype=float)
        floor_values = group.loc[plate_roles == low, "value"].to_numpy(dtype=float)

        top_mean = np.nanmean(top_values) if len(top_values) else np.nan
        if np.isnan(top_mean):
            top_mean = np.nanmax(group["value"].to_numpy(dtype=float))
            notes.append(f"{plate}: no {high} control, used the highest reading instead.")

        if len(floor_values):
            floor_mean = np.nanmean(floor_values)
        else:
            floor_mean = 0.0
            notes.append(f"{plate}: no {low} control, used zero as the floor.")

        span = top_mean - floor_mean
        if not np.isfinite(span) or span == 0:
            notes.append(f"{plate}: controls are identical, cannot normalise.")
            continue
        data.loc[group.index, "normalised"] = (
            (group["value"].to_numpy(dtype=float) - floor_mean) / span * 100.0)

    data.attrs["normalisation_notes"] = notes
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
    # "At its limit" has to be judged against how far the parameter was free
    # to roam, not against its own size. A bottom of -49.99 against a floor of
    # -50 has plainly run out of room, and an exact-equality test misses it.
    names = ("bottom", "top", "IC50", "Hill slope")
    railed = [name for name, value, low, high in zip(names, parameters, lower, upper)
              if (high - low) > 0
              and min(value - low, high - value) <= 1e-3 * (high - low)]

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
                    low, high, float(r_squared), note, bottom_assumed)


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
    if exclude_outliers:
        from .qc import find_outliers
        flagged = find_outliers(data)
        if len(flagged):
            samples = samples.drop(index=flagged.index, errors="ignore")
    keys = ["condition", "plate"] if per_plate else ["condition"]

    fits = []
    for key, group in samples.groupby(keys, dropna=True):
        condition = key[0] if isinstance(key, tuple) else key
        plate = key[1] if isinstance(key, tuple) and len(key) > 1 else "all plates"
        fits.append(_fit_one(group["dose"].to_numpy(dtype=float),
                             group[response].to_numpy(dtype=float),
                             str(condition), str(plate)))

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
