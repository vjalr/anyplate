"""Turn a plate design into a transfer list for an acoustic dispenser.

An acoustic dispenser moves liquid in fixed droplets -- 2.5 nanolitres on the
common machines -- so it cannot deliver an arbitrary volume. It delivers a
whole number of droplets and nothing in between.

That is the part people get wrong when they write these lists by hand in a
spreadsheet. The spreadsheet happily says 0.75 nL, the machine rounds it to
one droplet, and the well receives a third more compound than the protocol
says it did. Nothing warns you, the plate looks fine, and the number goes
into a paper.

So this module's real job is not writing a CSV. It is telling you, before you
run anything, which of your requested concentrations the machine can actually
reach and what it will deliver instead.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .layout import _canonical
from .read import PlateReadError, _sheet_rows

# Droplet size of the usual acoustic dispensers, in nanolitres. Configurable
# because not every machine agrees.
DROPLET_NL = 2.5

# Above about one per cent, the solvent itself starts affecting the cells.
VEHICLE_WARN_PERCENT = 1.0

# How far off a requested concentration may land before it is worth saying so.
DOSE_ERROR_WARN_PERCENT = 5.0

# Molar units, as a multiple of 1 M.
MOLAR = {"m": 1.0, "mm": 1e-3, "um": 1e-6, "µm": 1e-6, "μm": 1e-6,
         "nm": 1e-9, "pm": 1e-12, "fm": 1e-15}

# Volume units, as a multiple of 1 litre.
VOLUME = {"l": 1.0, "ml": 1e-3, "ul": 1e-6, "µl": 1e-6, "μl": 1e-6,
          "nl": 1e-9, "pl": 1e-12}

SOURCE_COLUMNS = {
    "well": {"well", "sourcewell", "source_well", "position", "src_well"},
    "compound": {"compound", "condition", "drug", "sample", "agent", "name",
                 "treatment", "item"},
    "stock": {"stock", "concentration", "conc", "stock_conc", "stockconc",
              "stock_concentration", "conc_mm", "concentration_mm"},
    "volume": {"volume", "vol", "available", "fill", "fill_volume",
               "source_volume", "volume_ul"},
    "plate": {"plate", "barcode", "source_plate", "sourceplate", "plate_name"},
}

DESTINATION_COLUMNS = {
    "well": {"well", "destinationwell", "destination_well", "dest_well",
             "position", "dst_well"},
    "compound": {"compound", "condition", "drug", "sample", "agent", "name",
                 "treatment", "item"},
    "dose": {"dose", "concentration", "conc", "final", "final_conc",
             "final_concentration", "target", "conc_um", "dose_um"},
    "assay_volume": {"assay_volume", "well_volume", "final_volume", "volume",
                     "vol", "assayvolume"},
    "plate": {"plate", "barcode", "destination_plate", "destinationplate",
              "plate_name"},
    "role": {"role", "type", "welltype", "well_type", "category", "class"},
}


class TransferError(PlateReadError):
    """Raised when a design cannot be turned into a transfer list at all."""


@dataclass
class TransferPlan:
    """A finished transfer list, with everything that is wrong with it."""

    transfers: pd.DataFrame
    doses: pd.DataFrame                       # requested vs delivered
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    settings: dict = field(default_factory=dict)

    @property
    def total_nl(self) -> float:
        return float(self.transfers["Transfer Volume"].sum()) if len(self.transfers) else 0.0


# ------------------------------------------------------------------ parsing

def _split_value_and_unit(text) -> tuple[float | None, str | None]:
    """Pull '10 mM' apart into 10.0 and 'mm'. Bare numbers get no unit."""
    if text is None:
        return None, None
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return (None, None) if pd.isna(text) else (float(text), None)

    raw = str(text).strip().replace(",", ".")
    if not raw:
        return None, None
    match = re.fullmatch(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*([a-zA-Zµμ/%]*)", raw)
    if not match:
        return None, None
    value = float(match.group(1))
    unit = match.group(2).lower() or None
    return value, unit


def _to_molar(value: float | None, unit: str | None, fallback: str,
              where: str) -> float:
    """Convert a concentration to molar. No unit anywhere means we must stop."""
    if value is None:
        return float("nan")
    unit = (unit or fallback or "").lower().strip()
    if not unit:
        raise TransferError(
            f"No concentration unit given for {where}. Write it next to the "
            "number (for example '10 mM') or add a unit column, because "
            "guessing it would change every volume in the list.")
    if unit in {"%", "percent", "v/v", "%v/v", "neat"}:
        # Vehicles are stocked as a percentage, not a molarity: DMSO at 100%.
        # That is a real source plate, not a mistake, so it is not an error.
        # The well simply cannot serve a dose given in molar, and the
        # unreachable-dose check will say so by name if anything asks it to.
        return float("nan")
    if unit not in MOLAR:
        raise TransferError(
            f"Concentration unit '{unit}' for {where} is not one anyplate "
            f"knows. Use one of: {', '.join(sorted(set(MOLAR)))}, "
            "or a percentage for a neat vehicle.")
    return value * MOLAR[unit]


def _to_litres(value: float | None, unit: str | None, fallback: str,
               where: str) -> float:
    if value is None:
        return float("nan")
    unit = (unit or fallback or "").lower().strip()
    if not unit:
        raise TransferError(
            f"No volume unit given for {where}. Write it next to the number "
            "(for example '25 ul') or pass it as a setting.")
    if unit not in VOLUME:
        raise TransferError(
            f"Volume unit '{unit}' for {where} is not one anyplate knows. "
            f"Use one of: {', '.join(sorted(set(VOLUME)))}.")
    return value * VOLUME[unit]


def _as_frame(path: str | Path, mapping: dict, what: str) -> pd.DataFrame:
    """Read a plate design table, matching column names loosely."""
    path = Path(path)
    sheets = _sheet_rows(path)
    for rows in sheets:
        header_at = None
        for index, row in enumerate(rows[:40]):
            names = {_canonical(str(cell)) for cell in row if cell is not None}
            if names & mapping["well"] and names & mapping["compound"]:
                header_at = index
                break
        if header_at is None:
            continue

        header = [str(cell).strip() if cell is not None else ""
                  for cell in rows[header_at]]
        body = [row for row in rows[header_at + 1:]
                if any(cell is not None and str(cell).strip() for cell in row)]
        frame = pd.DataFrame(body, columns=header[:len(body[0])] if body else header)

        renamed = {}
        for column in frame.columns:
            key = _canonical(str(column))
            for target, words in mapping.items():
                if key in words:
                    renamed.setdefault(column, target)
                    break
        frame = frame.rename(columns=renamed)
        frame = frame.loc[:, ~frame.columns.duplicated()]
        if "well" in frame.columns and "compound" in frame.columns:
            frame["well"] = frame["well"].astype(str).str.strip().str.upper()
            frame = frame[frame["well"].str.match(r"^[A-Z]{1,2}\d{1,2}$", na=False)]
            # A01 and A1 are the same well.
            frame["well"] = frame["well"].str.replace(
                r"^([A-Z]{1,2})0*(\d+)$", r"\1\2", regex=True)
            return frame.reset_index(drop=True)

    raise TransferError(
        f"Could not find a {what} table in {path.name}. anyplate needs a row "
        "per well with at least a well column and a compound column.")


def read_source_plate(path: str | Path, stock_unit: str = "",
                      volume_unit: str = "ul") -> pd.DataFrame:
    """Read a source plate: what is in each well, how strong, and how much."""
    frame = _as_frame(path, SOURCE_COLUMNS, "source plate")
    out = pd.DataFrame({
        "source_well": frame["well"],
        "compound": frame["compound"].astype(str).str.strip(),
        "source_plate": (frame["plate"].astype(str).str.strip()
                         if "plate" in frame.columns else "Source"),
    })
    stocks = []
    for index, cell in enumerate(frame.get("stock", pd.Series(dtype=object))):
        value, unit = _split_value_and_unit(cell)
        stocks.append(_to_molar(value, unit, stock_unit,
                                f"source well {out['source_well'][index]}"))
    out["stock_molar"] = stocks if stocks else float("nan")

    if "volume" in frame.columns:
        volumes = []
        for index, cell in enumerate(frame["volume"]):
            value, unit = _split_value_and_unit(cell)
            volumes.append(_to_litres(value, unit, volume_unit,
                                      f"source well {out['source_well'][index]}"))
        out["available_l"] = volumes
    else:
        out["available_l"] = float("nan")

    out = out[out["compound"].str.lower().isin({"", "nan", "none"}) == False]
    return out.reset_index(drop=True)


def read_destination_design(path: str | Path, dose_unit: str = "",
                            assay_volume: str = "") -> pd.DataFrame:
    """Read a destination design: what each well should end up containing.

    A combination is simply two rows sharing a destination well, which is how
    people already lay them out.
    """
    frame = _as_frame(path, DESTINATION_COLUMNS, "destination design")
    out = pd.DataFrame({
        "destination_well": frame["well"],
        "compound": frame["compound"].astype(str).str.strip(),
        "destination_plate": (frame["plate"].astype(str).str.strip()
                              if "plate" in frame.columns else "Destination"),
        "role": (frame["role"].astype(str).str.strip().str.lower()
                 if "role" in frame.columns else ""),
    })

    doses = []
    for index, cell in enumerate(frame.get("dose", pd.Series(dtype=object))):
        value, unit = _split_value_and_unit(cell)
        doses.append(_to_molar(value, unit, dose_unit,
                               f"destination well {out['destination_well'][index]}"))
    out["dose_molar"] = doses if doses else float("nan")

    default_value, default_unit = _split_value_and_unit(assay_volume)
    if "assay_volume" in frame.columns:
        volumes = []
        for index, cell in enumerate(frame["assay_volume"]):
            value, unit = _split_value_and_unit(cell)
            if value is None:
                value, unit = default_value, default_unit
            volumes.append(_to_litres(value, unit, default_unit or "ul",
                                      f"destination well {out['destination_well'][index]}"))
        out["assay_l"] = volumes
    elif default_value is not None:
        out["assay_l"] = _to_litres(default_value, default_unit, "ul", "the assay volume")
    else:
        raise TransferError(
            "No assay volume given. Either add an assay volume column to the "
            "destination design or pass one (for example 25 ul), because the "
            "transfer volume cannot be worked out without it.")

    out = out[out["compound"].str.lower().isin({"", "nan", "none"}) == False]
    return out.reset_index(drop=True)


# ------------------------------------------------------------------ planning

def _well_sort_key(well: str) -> tuple:
    match = re.fullmatch(r"([A-Z]{1,2})(\d+)", str(well))
    if not match:
        return (99, 999, str(well))
    letters, number = match.groups()
    row = 0
    for character in letters:
        row = row * 26 + (ord(character) - 64)
    return (row, int(number), "")


def _best_stock(wells: list, requested: float, assay: float,
                droplet_nl: float):
    """Pick which source well to draw from, when a compound has several.

    A lab plates the same drug at more than one strength precisely because no
    single stock covers a whole dose series: too strong and the bottom doses
    fall below one droplet and get nothing, too weak and the top dose cannot
    be reached at all. Always taking the first well throws that away, so each
    dose is matched to the stock that lands closest to it in whole droplets.
    """
    usable = [w for w in wells if float(w["stock_molar"]) > 0]
    if not usable:
        return wells[0]
    if not (requested > 0) or not (assay > 0):
        return usable[0]

    def judge(well):
        stock = float(well["stock_molar"])
        if requested > stock:
            return (3, 0.0, 0.0)                  # cannot reach this dose
        exact = (requested * assay / stock) / 1e-9
        droplets = int(round(exact / droplet_nl))
        if droplets < 1:
            return (2, -stock, 0.0)               # would deliver nothing
        delivered = (droplets * droplet_nl * 1e-9) * stock / assay
        error = abs((delivered - requested) / requested)
        return (0 if error <= 0.05 else 1, error, exact)

    return min(usable, key=judge)


def plan_transfers(source: pd.DataFrame, destination: pd.DataFrame, *,
                   droplet_nl: float = DROPLET_NL,
                   dead_volume_ul: float = 15.0,
                   vehicle_compound: str | None = None,
                   backfill: bool = False) -> TransferPlan:
    """Work out every transfer, and everything wrong with the plan.

    The volume for one well is simply dose x assay volume / stock strength.
    The interesting part is what happens next: the machine can only deliver
    whole droplets, so that volume is rounded, and the well ends up at a
    concentration that is not the one written in the protocol.
    """
    if droplet_nl <= 0:
        raise TransferError("Droplet volume must be greater than zero.")

    stocks = {}
    for _, row in source.iterrows():
        stocks.setdefault(row["compound"].lower(), []).append(row)

    transfers, doses, problems, notes = [], [], [], []
    too_small: dict[str, list] = {}
    no_stock: set[str] = set()
    # Wells that are meant to receive nothing are not missing compounds.
    # An untreated control has no drug by definition, and saying it "cannot be
    # transferred" buries the problems that matter underneath a non-problem.
    NOTHING_TO_TRANSFER = {"untreated", "blank", "none", "empty", "media",
                           "medium", "no treatment", "nontreated", "untreated control"}
    unknown = sorted({row["compound"] for _, row in destination.iterrows()
                      if row["compound"].lower() not in stocks
                      and row["compound"].lower() not in NOTHING_TO_TRANSFER})
    if unknown:
        problems.append(
            f"{len(unknown)} compound(s) in the destination design are not on "
            f"the source plate and cannot be transferred: {', '.join(unknown[:6])}"
            + (" ..." if len(unknown) > 6 else ""))

    drawn_from = {}
    for _, want in destination.iterrows():
        key = want["compound"].lower()
        if key not in stocks:
            continue
        requested = float(want["dose_molar"])
        assay = float(want["assay_l"])
        well = _best_stock(stocks[key], requested, assay, droplet_nl)
        stock = float(well["stock_molar"])

        if requested != requested or assay != assay:
            continue
        if requested == 0:
            # A vehicle or untreated well. Nothing is transferred into it on
            # purpose, so this is not a problem to report.
            continue
        if not (stock > 0):
            no_stock.add(want["compound"])
            continue
        if requested > stock:
            problems.append(
                f"{want['destination_well']}: {want['compound']} is asked for at "
                f"{requested * 1e6:.3g} uM but the stock is only "
                f"{stock * 1e6:.3g} uM. No volume of it can reach that.")
            continue

        exact_nl = (requested * assay / stock) / 1e-9
        droplets = int(round(exact_nl / droplet_nl))
        actual_nl = droplets * droplet_nl
        delivered = (actual_nl * 1e-9) * stock / assay if assay else float("nan")
        error = ((delivered - requested) / requested * 100) if requested else 0.0

        doses.append({
            "destination_well": want["destination_well"],
            "compound": want["compound"],
            "requested_uM": requested * 1e6,
            "delivered_uM": delivered * 1e6,
            "error_percent": error,
            "exact_nL": exact_nl,
            "droplets": droplets,
            "transfer_nL": actual_nl,
        })

        if droplets == 0 and requested > 0:
            # Collected and reported per compound below. One line per well
            # would bury the only thing worth knowing: the floor this stock
            # can reach, and the dilution that fixes it.
            too_small.setdefault(want["compound"], []).append(
                (want["destination_well"], requested, stock, assay))
            continue

        transfers.append({
            "Source Plate Name": well["source_plate"],
            "Source Well": well["source_well"],
            "Destination Plate Name": want["destination_plate"],
            "Destination Well": want["destination_well"],
            "Transfer Volume": actual_nl,
            "Compound": want["compound"],
        })
        drawn_from[(well["source_plate"], well["source_well"])] = (
            drawn_from.get((well["source_plate"], well["source_well"]), 0.0) + actual_nl)

    for compound in sorted(no_stock):
        problems.append(
            f"{compound} is asked for at a real concentration but has no usable "
            "stock strength on the source plate, so no volume can be worked out "
            "for it.")

    dose_frame = pd.DataFrame(doses)
    if len(dose_frame):
        # This file is read by people, so floating-point dust is noise.
        for column, places in (("requested_uM", 6), ("delivered_uM", 6),
                               ("error_percent", 2), ("exact_nL", 3),
                               ("transfer_nL", 3)):
            dose_frame[column] = dose_frame[column].round(places) + 0.0

    # --- doses below what one droplet can deliver, grouped by compound ---
    for compound, entries in sorted(too_small.items()):
        wells = [well for well, *_ in entries]
        _, _, stock, assay = entries[0]
        floor = (droplet_nl * 1e-9) * stock / assay          # molar
        lowest_wanted = min(req for _, req, *_ in entries)
        # The floor scales with the stock, so diluting the stock by this
        # factor brings the floor down to the lowest dose being asked for.
        needed = floor / lowest_wanted if lowest_wanted > 0 else float("nan")
        problems.append(
            f"{compound}: {len(wells)} well(s) ask for less than one "
            f"{droplet_nl} nL droplet, so they would receive nothing at all "
            f"({', '.join(wells[:6])}{' ...' if len(wells) > 6 else ''}). "
            f"From a {stock * 1e3:.3g} mM stock into {assay / 1e-6:.0f} uL, the "
            f"lowest reachable concentration is {floor * 1e6:.3g} uM. To reach "
            f"the bottom of this series you need an intermediate dilution of "
            f"about 1 in {max(2, round(needed)):d}.")

    # --- did any requested concentration land somewhere else entirely? ---
    if len(dose_frame):
        landed = dose_frame[dose_frame["droplets"] >= 1]
        off = landed[landed["error_percent"].abs() > DOSE_ERROR_WARN_PERCENT]
        if len(off):
            worst = off.reindex(off["error_percent"].abs().sort_values(
                ascending=False).index).iloc[0]
            problems.append(
                f"{len(off)} well(s) cannot be hit exactly with whole "
                f"{droplet_nl} nL droplets. The worst is "
                f"{worst['destination_well']} ({worst['compound']}): asked for "
                f"{worst['requested_uM']:.4g} uM, will get "
                f"{worst['delivered_uM']:.4g} uM, off by "
                f"{worst['error_percent']:+.1f}%. Report the delivered "
                "concentrations, not the requested ones.")

    # --- will any source well run dry? ---
    checked_any = False
    for _, well in source.iterrows():
        used = drawn_from.get((well["source_plate"], well["source_well"]), 0.0)
        available = float(well["available_l"])
        if available != available:
            continue
        checked_any = True
        usable_nl = (available / 1e-9) - dead_volume_ul * 1000
        if used > usable_nl:
            problems.append(
                f"Source well {well['source_well']} ({well['compound']}) is asked "
                f"for {used / 1000:.1f} uL but only holds {usable_nl / 1000:.1f} uL "
                f"above its {dead_volume_ul:.0f} uL dead volume. Split it across "
                "more wells or refill it.")
    if not checked_any:
        notes.append(
            "The source plate has no volume column, so nothing was checked "
            "against how much liquid each well actually holds.")

    # --- how much solvent does each destination well end up with? ---
    assay_by_well = {row["destination_well"]: float(row["assay_l"])
                     for _, row in destination.iterrows()}
    per_well = {}
    for item in transfers:
        per_well[item["Destination Well"]] = (
            per_well.get(item["Destination Well"], 0.0) + item["Transfer Volume"])

    vehicle_rows = []
    if per_well:
        highest_nl = max(per_well.values())
        worst_well = max(per_well, key=per_well.get)
        assay_nl = assay_by_well.get(worst_well, float("nan")) / 1e-9
        if assay_nl == assay_nl and assay_nl > 0:
            percent = highest_nl / assay_nl * 100
            if percent >= VEHICLE_WARN_PERCENT - 1e-9:
                problems.append(
                    f"Well {worst_well} receives {highest_nl:.0f} nL in total, "
                    f"which is {percent:.2f}% of its {assay_nl / 1000:.0f} uL. "
                    f"At about {VEHICLE_WARN_PERCENT:.0f}% and above, the solvent "
                    "itself starts affecting the cells.")

        # --- backfill so every well carries the same solvent load ---
        if backfill:
            if not vehicle_compound:
                problems.append(
                    "Backfill was asked for but no vehicle compound was named, "
                    "so no backfill transfers were added.")
            else:
                vehicle = source[source["compound"].str.lower()
                                 == vehicle_compound.lower()]
                if not len(vehicle):
                    problems.append(
                        f"Backfill was asked for but '{vehicle_compound}' is not "
                        "on the source plate.")
                else:
                    well = vehicle.iloc[0]
                    for destination_well in sorted(
                            set(assay_by_well) | set(per_well), key=_well_sort_key):
                        have = per_well.get(destination_well, 0.0)
                        short = highest_nl - have
                        drops = int(round(short / droplet_nl))
                        if drops <= 0:
                            continue
                        vehicle_rows.append({
                            "Source Plate Name": well["source_plate"],
                            "Source Well": well["source_well"],
                            "Destination Plate Name": destination.iloc[0]["destination_plate"],
                            "Destination Well": destination_well,
                            "Transfer Volume": drops * droplet_nl,
                            "Compound": well["compound"],
                        })
                    if vehicle_rows:
                        notes.append(
                            f"{len(vehicle_rows)} backfill transfer(s) added so "
                            f"every well carries {highest_nl:.0f} nL of solvent.")

    frame = pd.DataFrame(transfers + vehicle_rows)
    if len(frame):
        frame = frame.sort_values(
            by="Destination Well", key=lambda s: s.map(_well_sort_key)
        ).reset_index(drop=True)

    return TransferPlan(
        transfers=frame,
        doses=dose_frame,
        problems=problems,
        notes=notes,
        settings={
            "droplet volume": f"{droplet_nl} nL",
            "dead volume assumed": f"{dead_volume_ul} uL",
            "transfers": len(frame),
            "total volume moved": f"{frame['Transfer Volume'].sum() / 1000:.2f} uL"
                                  if len(frame) else "0 uL",
            "backfill": "yes" if backfill else "no",
        })
