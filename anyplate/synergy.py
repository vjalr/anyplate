"""Drug combination synergy.

Four reference models, each answering the same question differently: what
would these two drugs have done together if they were not interacting at all?
The difference between that and what actually happened is the synergy score.

    HSA     the better of the two drugs alone
    Bliss   the two acting independently, like independent probabilities
    Loewe   as if the drug were being combined with more of itself
    ZIP     no shift in either drug's potency when the other is present

Scores are percentage points of effect. Positive is synergy, zero is no
interaction, negative is antagonism.

References
----------
Bliss CI (1939) The toxicity of poisons applied jointly. Ann Appl Biol 26:585.
Loewe S (1953) The problem of synergism and antagonism of combined drugs.
    Arzneimittelforschung 3:285.
Berenbaum MC (1989) What is synergy? Pharmacol Rev 41:93.
Yadav B, Wennerberg K, Aittokallio T, Tang J (2015) Searching for drug synergy
    in complex dose-response landscapes using an interaction potency model.
    Comput Struct Biotechnol J 13:504.
Yadav B, Pemovska T, Szwajda A, et al. (2014) Quantitative scoring of
    differential drug sensitivity for individually optimized anticancer
    therapies. Sci Rep 4:5193.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import brentq, curve_fit

MODELS = ("HSA", "Bliss", "Loewe", "ZIP")


class SynergyError(Exception):
    """Raised when a combination cannot be scored, with the reason why."""


# --------------------------------------------------------------------------
# the single-agent curve, written as effect rising from zero
# --------------------------------------------------------------------------

def hill(dose, emax: float, ic50: float, slope: float):
    """Effect rising from 0 at no dose towards ``emax``.

    The same sigmoid as the dose-response fitting, turned the other way up so
    that it describes inhibition rather than survival. Writing it this way
    lets the Loewe dose be inverted in closed form, which matters because
    Loewe has to be solved once per dose pair.
    """
    dose = np.asarray(dose, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return emax * dose ** slope / (dose ** slope + ic50 ** slope)


def _dose_for_effect(effect: float, emax: float, ic50: float,
                     slope: float) -> float:
    """The dose of one drug alone that produces ``effect``. Inverse of ``hill``."""
    if effect <= 0:
        return 0.0
    if effect >= emax:
        return np.inf
    return float(ic50 * (effect / (emax - effect)) ** (1.0 / slope))


def fit_single_agent(doses: np.ndarray, effects: np.ndarray
                     ) -> tuple[float, float, float]:
    """Fit ``hill`` to one drug's own dose series. Returns (emax, ic50, slope)."""
    doses = np.asarray(doses, dtype=float)
    effects = np.asarray(effects, dtype=float)
    keep = np.isfinite(doses) & np.isfinite(effects) & (doses > 0)
    doses, effects = doses[keep], effects[keep]
    if len(doses) < 3:
        raise SynergyError("A single-agent curve needs at least three doses.")

    span = (doses.min(), doses.max())
    guess = [max(float(np.nanmax(effects)), 0.05),
             float(np.sqrt(span[0] * span[1])), 1.0]
    bounds = ([0.0, span[0] * 1e-3, 0.2], [1.5, span[1] * 1e3, 8.0])
    try:
        best, _ = curve_fit(hill, doses, effects, p0=guess, bounds=bounds,
                            maxfev=20000)
    except (RuntimeError, ValueError) as problem:
        raise SynergyError(f"Could not fit a single-agent curve: {problem}")
    return float(best[0]), float(best[1]), float(best[2])


# --------------------------------------------------------------------------
# the reference surfaces
# --------------------------------------------------------------------------

def hsa_reference(effect_a: np.ndarray, effect_b: np.ndarray) -> np.ndarray:
    """The better of the two drugs on its own."""
    return np.maximum(effect_a, effect_b)


def bliss_reference(effect_a: np.ndarray, effect_b: np.ndarray) -> np.ndarray:
    """Two independent events: the chance of escaping both is the product."""
    return effect_a + effect_b - effect_a * effect_b


def loewe_reference(dose_a: np.ndarray, dose_b: np.ndarray,
                    curve_a: tuple[float, float, float],
                    curve_b: tuple[float, float, float]) -> np.ndarray:
    """Dose additivity: solve dA/DA(e) + dB/DB(e) = 1 for the effect e.

    There is no closed form for e, so it is found by bisection for each dose
    pair. Where the pair asks for more effect than one of the drugs can reach
    alone, Loewe is undefined and the cell is left as not-a-number rather than
    quietly capped.
    """
    emax_a, ic50_a, slope_a = curve_a
    emax_b, ic50_b, slope_b = curve_b
    ceiling = min(emax_a, emax_b)
    out = np.full((len(dose_a), len(dose_b)), np.nan)
    if ceiling <= 0:
        return out

    for i, da in enumerate(dose_a):
        for j, db in enumerate(dose_b):
            if da <= 0 or db <= 0:
                continue

            def shortfall(effect: float) -> float:
                need_a = _dose_for_effect(effect, emax_a, ic50_a, slope_a)
                need_b = _dose_for_effect(effect, emax_b, ic50_b, slope_b)
                if not np.isfinite(need_a) or not np.isfinite(need_b):
                    return -1.0
                if need_a <= 0 or need_b <= 0:
                    return 1.0
                return da / need_a + db / need_b - 1.0

            low, high = 1e-9, ceiling * (1 - 1e-9)
            try:
                if shortfall(low) <= 0 or shortfall(high) >= 0:
                    continue       # no crossing: Loewe cannot answer here
                out[i, j] = brentq(shortfall, low, high, xtol=1e-10,
                                   maxiter=200)
            except (ValueError, RuntimeError):
                continue
    return out


def zip_reference(dose_a: np.ndarray, dose_b: np.ndarray,
                  curve_a: tuple[float, float, float],
                  curve_b: tuple[float, float, float]) -> np.ndarray:
    """The ZIP expectation: neither drug shifts the other's potency.

    Yadav et al. show that under zero potency shift the expected surface is
    the Bliss combination of the two *fitted* single-agent curves, which is
    why ZIP and Bliss agree when the curves are clean and differ when they
    are noisy.
    """
    effect_a = hill(dose_a, *curve_a)[:, None]
    effect_b = hill(dose_b, *curve_b)[None, :]
    return bliss_reference(effect_a, effect_b)


def _smooth_observed(dose_a: np.ndarray, dose_b: np.ndarray,
                     observed: np.ndarray,
                     curve_a: tuple[float, float, float],
                     curve_b: tuple[float, float, float]) -> np.ndarray:
    """The observed surface smoothed the way ZIP asks for.

    Each row is refitted as a dose-response curve in drug B that starts from
    what drug A alone already achieved, and each column likewise. The two
    fitted surfaces are averaged. This is what stops a single noisy well
    reading as synergy.
    """
    rows = np.full_like(observed, np.nan, dtype=float)
    columns = np.full_like(observed, np.nan, dtype=float)

    def fit_line(x: np.ndarray, y: np.ndarray, start: float) -> np.ndarray | None:
        keep = np.isfinite(x) & np.isfinite(y) & (x > 0)
        if keep.sum() < 3:
            return None

        def shifted(dose, emax, ic50, slope):
            return start + (emax - start) * dose ** slope / (
                dose ** slope + ic50 ** slope)

        span = (x[keep].min(), x[keep].max())
        try:
            best, _ = curve_fit(
                shifted, x[keep], y[keep],
                p0=[max(float(np.nanmax(y[keep])), start + 0.01),
                    float(np.sqrt(span[0] * span[1])), 1.0],
                bounds=([start, span[0] * 1e-3, 0.2], [1.5, span[1] * 1e3, 8.0]),
                maxfev=20000)
        except (RuntimeError, ValueError):
            return None
        return shifted(x, *best)

    for i, da in enumerate(dose_a):
        line = fit_line(dose_b, observed[i, :], float(hill(da, *curve_a)))
        if line is not None:
            rows[i, :] = line
    for j, db in enumerate(dose_b):
        line = fit_line(dose_a, observed[:, j], float(hill(db, *curve_b)))
        if line is not None:
            columns[:, j] = line

    with np.errstate(invalid="ignore"):
        return np.nanmean(np.stack([rows, columns]), axis=0)


# --------------------------------------------------------------------------
# putting a combination together from the wells
# --------------------------------------------------------------------------

@dataclass
class Synergy:
    """One combination, scored by every model that could be applied."""

    first: str
    second: str
    doses_first: np.ndarray
    doses_second: np.ndarray
    observed: np.ndarray
    reference: dict[str, np.ndarray]
    delta: dict[str, np.ndarray]
    score: dict[str, float]
    curve_first: tuple[float, float, float]
    curve_second: tuple[float, float, float]
    readout: str = ""
    plate: str = ""
    unit_first: str = ""
    unit_second: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.first} + {self.second}"

    def summary(self) -> pd.DataFrame:
        """One row per model, for writing out."""
        return pd.DataFrame([
            {"combination": self.label, "plate": self.plate,
             "readout": self.readout, "model": model,
             "score": self.score.get(model, np.nan),
             "reading": _verdict(self.score.get(model, np.nan))}
            for model in MODELS if model in self.score
        ])

    def matrix_table(self, model: str = "Bliss") -> pd.DataFrame:
        """The score surface as a table, doses down the side and across."""
        if model not in self.delta:
            raise SynergyError(f"{model} was not calculated for this combination.")
        return pd.DataFrame(self.delta[model],
                            index=pd.Index(self.doses_first, name=self.first),
                            columns=pd.Index(self.doses_second, name=self.second))


def _verdict(score: float) -> str:
    """Plain words for a score, using the usual +/-10 rule of thumb."""
    if not np.isfinite(score):
        return "not calculated"
    if score >= 10:
        return "synergy"
    if score <= -10:
        return "antagonism"
    return "no clear interaction"


def find_combinations(data: pd.DataFrame) -> list[tuple[str, str]]:
    """Which two-drug combinations the plate contains."""
    if "condition" not in data.columns or "dose_2" not in data.columns:
        return []
    rows = data[data["dose_2"].notna()]
    found: list[tuple[str, str]] = []
    for name in rows["condition"].dropna().unique():
        parts = [piece.strip() for piece in str(name).split("+")]
        if len(parts) == 2 and all(parts) and (parts[0], parts[1]) not in found:
            found.append((parts[0], parts[1]))
    return found


def _effects(frame: pd.DataFrame, response: str) -> pd.Series:
    """Effect as a fraction, from whichever normalised column is present."""
    if response in frame.columns:
        column = frame[response]
        return column / 100.0 if response == "effect_percent" else column
    raise SynergyError(f"No '{response}' column. Run normalise() first.")


def score_combination(data: pd.DataFrame, first: str, second: str,
                      response: str = "effect_percent",
                      readout: str | None = None,
                      plate: str | None = None) -> Synergy:
    """Score one combination with every model that its data can support."""
    frame = data
    if readout is not None and "readout" in frame.columns:
        frame = frame[frame["readout"] == readout]
    if plate is not None and "plate" in frame.columns:
        frame = frame[frame["plate"] == plate]
    if "dose" not in frame.columns:
        raise SynergyError("The wells have no dose column, so nothing can be scored.")

    combo_name = f"{first} + {second}"
    combo = frame[frame["condition"] == combo_name]
    alone_a = frame[frame["condition"] == first]
    alone_b = frame[frame["condition"] == second]
    if combo.empty:
        raise SynergyError(f"No wells are labelled '{combo_name}'.")
    for who, part in ((first, alone_a), (second, alone_b)):
        if len(part) < 3:
            raise SynergyError(
                f"'{who}' needs its own dose series on the same plate to score "
                f"the combination, and only {len(part)} well(s) were found.")

    notes: list[str] = []
    effect_combo = _effects(combo, response)
    doses_a = np.array(sorted(combo["dose"].dropna().unique()), dtype=float)
    doses_b = np.array(sorted(combo["dose_2"].dropna().unique()), dtype=float)

    observed = np.full((len(doses_a), len(doses_b)), np.nan)
    for i, da in enumerate(doses_a):
        for j, db in enumerate(doses_b):
            cell = combo[np.isclose(combo["dose"], da)
                         & np.isclose(combo["dose_2"], db)]
            if len(cell):
                observed[i, j] = float(np.nanmean(effect_combo.loc[cell.index]))
    if np.isnan(observed).all():
        raise SynergyError("Every cell of the combination matrix is empty.")

    curve_a = fit_single_agent(alone_a["dose"].to_numpy(),
                               _effects(alone_a, response).to_numpy())
    curve_b = fit_single_agent(alone_b["dose"].to_numpy(),
                               _effects(alone_b, response).to_numpy())

    # measured single-agent effects at exactly the matrix doses, where the
    # plate has them; the fitted curve fills in the rest
    def measured(part: pd.DataFrame, want: np.ndarray,
                 curve: tuple[float, float, float]) -> np.ndarray:
        values = hill(want, *curve)
        column = _effects(part, response)
        for k, dose in enumerate(want):
            cell = part[np.isclose(part["dose"], dose)]
            if len(cell):
                values[k] = float(np.nanmean(column.loc[cell.index]))
        return values

    effect_a = measured(alone_a, doses_a, curve_a)[:, None]
    effect_b = measured(alone_b, doses_b, curve_b)[None, :]

    reference = {
        "HSA": np.broadcast_to(hsa_reference(effect_a, effect_b),
                               observed.shape).copy(),
        "Bliss": np.broadcast_to(bliss_reference(effect_a, effect_b),
                                 observed.shape).copy(),
        "Loewe": loewe_reference(doses_a, doses_b, curve_a, curve_b),
        "ZIP": zip_reference(doses_a, doses_b, curve_a, curve_b),
    }

    smoothed = _smooth_observed(doses_a, doses_b, observed, curve_a, curve_b)
    delta: dict[str, np.ndarray] = {}
    score: dict[str, float] = {}
    for model, expected in reference.items():
        actual = smoothed if model == "ZIP" else observed
        difference = (actual - expected) * 100.0
        # a dose pair with a zero concentration is not a combination
        for k, dose in enumerate(doses_a):
            if dose <= 0:
                difference[k, :] = 0.0
        for k, dose in enumerate(doses_b):
            if dose <= 0:
                difference[:, k] = 0.0
        delta[model] = difference
        inner = difference[np.ix_(doses_a > 0, doses_b > 0)]
        score[model] = (float(np.nanmean(inner))
                        if np.isfinite(inner).any() else np.nan)

    undefined = int(np.sum(np.isnan(reference["Loewe"])
                           & (doses_a[:, None] > 0) & (doses_b[None, :] > 0)))
    if undefined:
        notes.append(
            f"Loewe could not be worked out for {undefined} of "
            f"{int(np.sum((doses_a[:, None] > 0) & (doses_b[None, :] > 0)))} "
            "dose pairs, because they ask for more effect than one of the drugs "
            "reaches on its own. Those cells are blank rather than guessed.")
    for who, curve in ((first, curve_a), (second, curve_b)):
        if curve[0] < 0.25:
            notes.append(
                f"'{who}' only reaches {curve[0] * 100:.0f}% effect on its own, "
                "so every model here is extrapolating. Treat the score as a hint.")
    if np.isnan(observed).any():
        notes.append(f"{int(np.isnan(observed).sum())} cell(s) of the matrix had "
                     "no wells, and were left out of the score.")

    return Synergy(first=first, second=second, doses_first=doses_a,
                   doses_second=doses_b, observed=observed, reference=reference,
                   delta=delta, score=score, curve_first=curve_a,
                   curve_second=curve_b,
                   readout=str(readout or ""), plate=str(plate or ""),
                   unit_first=_unit(combo, "unit"),
                   unit_second=_unit(combo, "unit_2"), notes=notes)


def _unit(frame: pd.DataFrame, column: str) -> str:
    if column not in frame.columns:
        return ""
    values = frame[column].dropna().unique()
    return str(values[0]) if len(values) else ""


def score_all(data: pd.DataFrame, response: str = "effect_percent"
              ) -> list[Synergy]:
    """Score every combination on every plate and readout in the data."""
    results: list[Synergy] = []
    plates = (list(data["plate"].dropna().unique())
              if "plate" in data.columns else [None])
    readouts = (list(data["readout"].dropna().unique())
                if "readout" in data.columns and data["readout"].nunique() > 1
                else [None])
    for plate in plates:
        for readout in readouts:
            subset = data
            if plate is not None and "plate" in subset.columns:
                subset = subset[subset["plate"] == plate]
            if readout is not None and "readout" in subset.columns:
                subset = subset[subset["readout"] == readout]
            for first, second in find_combinations(subset):
                try:
                    results.append(score_combination(
                        data, first, second, response=response,
                        readout=readout, plate=plate))
                except SynergyError:
                    continue
    return results


# --------------------------------------------------------------------------
# drug sensitivity score
# --------------------------------------------------------------------------

def drug_sensitivity_score(emax: float, ic50: float, slope: float,
                           lowest_dose: float, highest_dose: float,
                           threshold: float = 10.0) -> dict[str, float]:
    """DSS for one fitted single-agent curve, after Yadav et al. (2014).

    A normalised area under the dose-response curve above an activity
    threshold, which says more than an IC50 alone: a drug that only works at
    the very top of the range scores lower than one that works across it.

    ``emax`` is a fraction, doses are in the plate's own units, and the
    threshold is a percentage of effect. Returns DSS1, DSS2 and DSS3, with
    the dose window that produced them.
    """
    if not (highest_dose > lowest_dose > 0):
        raise SynergyError("DSS needs a positive dose range.")
    if emax > 1.0:
        # emax is a fraction here while the threshold is a percentage, which
        # is a trap worth closing: 90 instead of 0.90 runs straight through
        # the arithmetic and returns about 50, for a score whose ceiling is
        # 1. A number nobody can tell is wrong is worse than an error.
        raise SynergyError(
            f"DSS takes emax as a fraction between 0 and 1, and was given "
            f"{emax:g}. If that is a percentage, divide it by 100.")
    top = emax * 100.0
    if top <= threshold:
        return {"dss1": 0.0, "dss2": 0.0, "dss3": 0.0,
                "window_low": np.nan, "window_high": np.nan}

    # work in log10 dose, as the published score does
    c_min, c_max = np.log10(lowest_dose), np.log10(highest_dose)
    crossing = _dose_for_effect(threshold / 100.0, emax, ic50, slope)
    x1 = max(c_min, np.log10(crossing)) if np.isfinite(crossing) else c_min
    x2 = c_max
    if x2 <= x1:
        return {"dss1": 0.0, "dss2": 0.0, "dss3": 0.0,
                "window_low": np.nan, "window_high": np.nan}

    grid = np.linspace(x1, x2, 2001)
    response = hill(10.0 ** grid, emax, ic50, slope) * 100.0
    area = float(np.trapezoid(response, grid))

    dss1 = (area - threshold * (x2 - x1)) / ((100.0 - threshold) * (c_max - c_min))
    dss2 = dss1 / np.log10(top) if top > 1 else 0.0
    dss3 = dss2 * (x2 - x1) / (c_max - c_min)
    return {"dss1": float(dss1), "dss2": float(dss2), "dss3": float(dss3),
            "window_low": float(10.0 ** x1), "window_high": float(10.0 ** x2)}


def sensitivity_table(data: pd.DataFrame, response: str = "effect_percent",
                      threshold: float = 10.0) -> pd.DataFrame:
    """DSS for every single compound in the data."""
    if "condition" not in data.columns or "dose" not in data.columns:
        return pd.DataFrame()
    rows = []
    singles = data[data.get("dose_2", pd.Series(index=data.index,
                                                dtype=float)).isna()]
    for name in singles["condition"].dropna().unique():
        part = singles[(singles["condition"] == name)
                       & singles["dose"].notna() & (singles["dose"] > 0)]
        if len(part) < 3:
            continue
        try:
            curve = fit_single_agent(part["dose"].to_numpy(),
                                     _effects(part, response).to_numpy())
            scores = drug_sensitivity_score(
                *curve, float(part["dose"].min()), float(part["dose"].max()),
                threshold=threshold)
        except SynergyError:
            continue
        rows.append({"condition": name, "emax_percent": curve[0] * 100,
                     "ic50": curve[1], "hill": curve[2], **scores})
    return pd.DataFrame(rows)
