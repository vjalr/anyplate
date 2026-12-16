"""Make example files that look like real instrument exports.

Every number here is computed, not measured: a four-parameter logistic curve
plus random noise from a fixed seed. No real experiment, no real laboratory
and no real data are involved. The drugs are three reference compounds that
appear in every pharmacology textbook, chosen precisely because they say
nothing about anyone's research.

Because the data is built from IC50 values we choose, the answer is knowable
in advance, which is what makes it useful for testing as well as for showing
anyone what anyplate does without needing a plate reader.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .fit import four_parameter_logistic
from .read import index_to_row_label

# Invented IC50 values for the demo, in micromolar. Doses are a three-fold series.
DRUGS = {"Doxorubicin": 4.5, "Paclitaxel": 1.2, "Cisplatin": 0.35}
DOSES = [50.0, 12.5, 3.125, 0.781, 0.195, 0.0488, 0.0122, 0.00305,
         0.000763, 0.000191]  # four-fold series from 50 uM


def _demo_wells(seed: int = 7, edge_effect: bool = True,
                bad_well: bool = True) -> pd.DataFrame:
    """A 96-well plate: 3 drugs x 8 doses x 3 replicates, plus controls."""
    rng = np.random.default_rng(seed)
    untreated, fully_killed = 52000.0, 3000.0
    records = []

    for row in range(8):
        for col in range(1, 13):
            well = f"{index_to_row_label(row)}{col}"
            if col == 1:
                condition, dose, role = "DMSO", None, "negative"
                signal = untreated
            elif col == 12:
                condition, dose, role = "Staurosporine", None, "positive"
                signal = fully_killed
            else:
                drug = list(DRUGS)[row % 3]
                dose = DOSES[col - 2]
                condition, role = drug, "sample"
                survival = four_parameter_logistic(dose, 2.0, 100.0, DRUGS[drug], 1.4)
                signal = fully_killed + (untreated - fully_killed) * survival / 100.0

            signal *= rng.normal(1.0, 0.045)                 # pipetting and cells
            if edge_effect and (row in (0, 7) or col in (1, 12)):
                signal *= 0.93                               # outer wells dry out
            records.append({"well": well, "row": row, "col": col,
                            "condition": condition, "dose": dose, "role": role,
                            "value": round(float(signal))})

    wells = pd.DataFrame(records)
    if bad_well:
        # One well with a bubble in it, so the outlier check finds something.
        wells.loc[(wells["well"] == "D5"), "value"] = 6100
    return wells


# ---------------------------------------------------------------- writers

def _grid(wells: pd.DataFrame, column: str) -> list[list]:
    grid = []
    for row in range(8):
        line = [index_to_row_label(row)]
        for col in range(1, 13):
            cell = wells.loc[(wells["row"] == row) & (wells["col"] == col), column]
            value = cell.iloc[0] if len(cell) else None
            line.append("" if value is None or pd.isna(value) else value)
        grid.append(line)
    return grid


def _write_csv(path: Path, lines: list[list]) -> None:
    path.write_text("\n".join(",".join(str(cell) for cell in line)
                              for line in lines) + "\n", encoding="utf-8")


def write_examples(folder: str | Path = "examples") -> list[Path]:
    """Write one example of each file shape anyplate understands."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    wells = _demo_wells()
    written = []

    # 1. A grid with the machine's usual pile of settings on top.
    preamble = [
        ["Software Version", "3.12.08"],
        ["Experiment File Path:", r"C:\Users\lab\Desktop\viability_assay.dat"],
        ["Protocol File Path:", r"C:\Protocols\Luminescence_Endpoint.prt"],
        [], ["Plate Number", "Plate 1"],
        ["Date", "16/12/2026"], ["Time", "14:22:51"],
        ["Reader Type:", "Microplate Reader"], ["Reader Serial Number:", "00000000"],
        ["Reading Type", "Reader"], [],
        ["Procedure Details"], ["Plate Type", "96 WELL PLATE"],
        ["Luminescence Endpoint"], ["Full Plate"],
        ["Integration Time: 0:01.00 (MM:SS.ss)"], ["Filter Set 1"], [],
        ["Results"], [],
        ["", *range(1, 13)],
    ] + _grid(wells, "value")
    _write_csv(folder / "grid_with_preamble.csv", preamble)
    written.append(folder / "grid_with_preamble.csv")

    # 2. Tab-separated, European decimal commas, two plates in one file.
    lines = ["Application: Reader Control", "Device: Plate Reader",
             "Firmware: V_3.43", "", "Plate 1 - Luminescence", ""]
    header = "\t".join(["<>"] + [str(c) for c in range(1, 13)])
    for name, scale in (("Plate 1 - Luminescence", 1.0), ("Plate 2 - Luminescence", 0.97)):
        if name not in lines:
            lines += ["", name, ""]
        lines.append(header)
        for line in _grid(wells, "value"):
            scaled = [str(round(float(cell) * scale, 1)).replace(".", ",")
                      if cell != "" else "" for cell in line[1:]]
            lines.append("\t".join([str(line[0])] + scaled))
    (folder / "tabs_two_plates.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(folder / "tabs_two_plates.txt")

    # 3. The long form some software exports.
    long_form = [["WellPosition", "RLU", "Flags"]]
    for _, well in wells.iterrows():
        long_form.append([well["well"], well["value"], ""])
    _write_csv(folder / "long_format.csv", long_form)
    written.append(folder / "long_format.csv")

    # 4. The plate map, as two grids of labels.
    layout = [["Plate layout: condition"], ["", *range(1, 13)]]
    layout += _grid(wells, "condition")
    layout += [[], ["Plate layout: dose"], ["", *range(1, 13)]]
    layout += _grid(wells, "dose")
    _write_csv(folder / "layout_grid.csv", layout)
    written.append(folder / "layout_grid.csv")

    # 5. The same map as a table, the shape a liquid handler transfer list has.
    table = [["Destination Well", "Compound", "Concentration (uM)", "Well Type"]]
    for _, well in wells.iterrows():
        dose = "" if pd.isna(well["dose"]) else well["dose"]
        table.append([well["well"], well["condition"], dose, well["role"]])
    _write_csv(folder / "layout_table.csv", table)
    written.append(folder / "layout_table.csv")

    # 6. An Excel workbook, because half of all lab data lives in one.
    with pd.ExcelWriter(folder / "plate.xlsx", engine="openpyxl") as workbook:
        frame = pd.DataFrame(_grid(wells, "value"),
                             columns=["", *[str(c) for c in range(1, 13)]])
        frame.to_excel(workbook, sheet_name="Raw data", index=False)
    written.append(folder / "plate.xlsx")

    return written


def truth() -> pd.DataFrame:
    """The IC50 values the demo data was built from, for checking the answers."""
    return pd.DataFrame([{"condition": drug, "true_ic50_uM": ic50}
                         for drug, ic50 in DRUGS.items()])
