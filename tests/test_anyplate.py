"""Tests for anyplate.

The important ones check that a known answer comes back out: the demo data is
built from IC50 values we choose, so the fit has something to be right or
wrong about.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import anyplate as ap
from anyplate import transfer as tp
from anyplate import design as dz
from anyplate import report as rp
from anyplate.demo import DRUGS, _demo_wells, write_examples
from anyplate.read import (PlateReadError, guess_plate_size, index_to_row_label,
                           row_label_to_index, to_number)


@pytest.fixture(scope="module")
def examples(tmp_path_factory):
    folder = tmp_path_factory.mktemp("examples")
    write_examples(folder)
    return folder


# ---------------------------------------------------------------- small parts

@pytest.mark.parametrize("label,index", [("A", 0), ("H", 7), ("P", 15),
                                         ("AA", 26), ("AF", 31)])
def test_row_labels_go_both_ways(label, index):
    assert row_label_to_index(label) == index
    assert index_to_row_label(index) == label


@pytest.mark.parametrize("text,expected", [
    ("1234", 1234.0), ("1,234", 1234.0), ("1.234,56", 1234.56),
    ("1,234.56", 1234.56), ("12,5", 12.5), ("  42  ", 42.0),
    ("OVRFLW", None), ("n/a", None), ("", None), (None, None),
])
def test_numbers_are_read_the_way_instruments_write_them(text, expected):
    assert to_number(text) == expected


def test_plate_size_is_guessed_from_shape():
    assert guess_plate_size(8, 12) == 96
    assert guess_plate_size(16, 24) == 384
    assert guess_plate_size(32, 48) == 1536
    assert guess_plate_size(40, 60) is None


# ---------------------------------------------------------------- reading

def test_reads_a_grid_buried_under_machine_settings(examples):
    plate = ap.read_plate(examples / "grid_with_preamble.csv")
    assert len(plate.data) == 96
    assert plate.layout == "grid"
    assert plate.plate_size == 96
    assert plate.data["value"].notna().all()


def test_reads_tabs_european_decimals_and_two_plates(examples):
    plate = ap.read_plate(examples / "tabs_two_plates.txt")
    assert len(plate.plates) == 2
    assert len(plate.data) == 192
    assert plate.data["value"].min() > 0


def test_reads_the_long_form(examples):
    plate = ap.read_plate(examples / "long_format.csv")
    assert plate.layout == "list"
    assert len(plate.data) == 96
    assert set(plate.data["well"]) >= {"A1", "H12"}


def test_reads_excel(examples):
    plate = ap.read_plate(examples / "plate.xlsx")
    assert len(plate.data) == 96


def test_every_shape_gives_the_same_numbers(examples):
    grid = ap.read_plate(examples / "grid_with_preamble.csv").data.set_index("well")["value"]
    long = ap.read_plate(examples / "long_format.csv").data.set_index("well")["value"]
    excel = ap.read_plate(examples / "plate.xlsx").data.set_index("well")["value"]
    pd.testing.assert_series_equal(grid.sort_index(), long.sort_index(),
                                   check_names=False)
    pd.testing.assert_series_equal(grid.sort_index(), excel.sort_index(),
                                   check_names=False)


def test_a_file_with_no_plate_data_says_so_usefully(tmp_path):
    path = tmp_path / "shopping.csv"
    path.write_text("milk,2\nbread,1\n", encoding="utf-8")
    with pytest.raises(PlateReadError) as error:
        ap.read_plate(path)
    assert "grid" in str(error.value) and "well column" in str(error.value)


def test_a_missing_file_says_so(tmp_path):
    with pytest.raises(PlateReadError):
        ap.read_plate(tmp_path / "nope.csv")


def test_unreadable_wells_are_counted_not_dropped(tmp_path):
    path = tmp_path / "gaps.csv"
    lines = [",".join([""] + [str(c) for c in range(1, 13)])]
    for row in range(8):
        cells = ["OVRFLW" if row == 0 else str(1000 + row)] * 12
        lines.append(",".join([index_to_row_label(row)] + cells))
    path.write_text("\n".join(lines), encoding="utf-8")

    plate = ap.read_plate(path)
    assert len(plate.data) == 96
    assert plate.data["value"].isna().sum() == 12
    assert any("no readable number" in note for note in plate.notes)


# ---------------------------------------------------------------- layouts

@pytest.mark.parametrize("name", ["layout_grid.csv", "layout_table.csv"])
def test_both_kinds_of_plate_map_read_the_same(examples, name):
    layout = ap.read_layout(examples / name)
    assert len(layout) == 96
    assert {"well", "condition", "dose", "role"} <= set(layout.columns)
    assert set(layout["role"]) == {"sample", "negative", "positive"}
    assert layout.loc[layout["well"] == "A1", "role"].iloc[0] == "negative"


def test_controls_are_recognised_from_how_people_name_them():
    from anyplate.layout import classify_role
    for word in ("DMSO", "dmso", "Vehicle", "untreated", "NEG", "control"):
        assert classify_role(word) == "negative"
    for word in ("Staurosporine", "positive", "max kill", "lysis"):
        assert classify_role(word) in {"positive", "sample"}
    assert classify_role("Doxorubicin") == "sample"


def test_layout_attaches_to_readings(examples):
    plate = ap.read_plate(examples / "grid_with_preamble.csv")
    wells = ap.apply_layout(plate.data, ap.read_layout(examples / "layout_table.csv"))
    assert wells["condition"].notna().all()
    assert (wells["role"] == "negative").sum() == 8


# ---------------------------------------------------------------- checks

def test_z_prime_matches_the_textbook():
    rng = np.random.default_rng(1)
    far_apart = ap.z_prime(rng.normal(100, 1, 40), rng.normal(10, 1, 40))
    overlapping = ap.z_prime(rng.normal(50, 20, 40), rng.normal(52, 20, 40))
    assert far_apart > 0.8
    assert overlapping < 0


def test_a_bad_plate_fails_and_a_good_one_passes(examples):
    plate = ap.read_plate(examples / "grid_with_preamble.csv")
    wells = ap.apply_layout(plate.data, ap.read_layout(examples / "layout_table.csv"))
    report = ap.check_all(wells)[0]
    checks = {check.name: check for check in report.checks}
    assert checks["Z'-factor"].verdict == "pass"
    assert checks["Wells read"].verdict == "pass"

    # Controls that sit on top of each other: the plate tells you nothing.
    rng = np.random.default_rng(0)
    ruined = wells.copy()
    controls = ruined["role"] != "sample"
    ruined.loc[controls, "value"] = rng.normal(20000, 4000, int(controls.sum()))
    assert ap.check_all(ruined)[0].verdict == "fail"


def test_the_planted_bad_well_is_found_and_tight_replicates_are_not(examples):
    plate = ap.read_plate(examples / "grid_with_preamble.csv")
    wells = ap.apply_layout(plate.data, ap.read_layout(examples / "layout_table.csv"))
    flagged = ap.find_outliers(wells)
    assert "D5" in set(flagged["well"])
    assert len(flagged) <= 3, "tight replicates should not be flagged as outliers"


def _plate_with(rows, columns, value_for):
    """A full plate whose every well is given by value_for(row, column)."""
    import pandas as pd
    return pd.DataFrame([
        {"plate": "p", "well": f"{chr(65 + r)}{c}", "row": r, "col": c,
         "condition": "Compound A", "role": "sample",
         "value": value_for(r, c)}
        for r in range(rows) for c in range(1, columns + 1)])


def test_edge_effects_are_noticed():
    """A plate that really has dried out at the rim must be flagged."""
    from anyplate.qc import check_all

    def dried(r, c):
        on_ring = r in (0, 15) or c in (1, 24)
        return 50000.0 * (0.82 if on_ring else 1.0)

    edge = [c for c in check_all(_plate_with(16, 24, dried))[0].checks
            if c.name == "Edge effect"]
    assert edge and edge[0].verdict == "warn"
    assert -19 < edge[0].value < -17, edge[0].value


def test_a_dose_series_across_the_plate_is_not_called_an_edge_effect():
    """The regression that started this: the drug working, read as drying.

    The edge used to be taken from the smallest and largest row and column of
    whichever wells were handed to the check. Filter to the sample wells of a
    plate whose controls occupy the outer columns, and the first and last
    columns of samples get called edge wells. Those columns hold the lowest
    and highest dose, so the check reported the dose response itself as
    evaporation, on a plate with no edge effect whatsoever.
    """
    import pandas as pd
    from anyplate.qc import check_all

    rows = []
    for r in range(8):
        for c in range(1, 13):
            if c in (1, 12):            # controls on the outer columns
                rows.append({"plate": "p", "well": f"{chr(65 + r)}{c}",
                             "row": r, "col": c,
                             "condition": "DMSO" if c == 1 else "BzCl",
                             "role": "negative" if c == 1 else "positive",
                             "value": 50000.0 if c == 1 else 3000.0})
            else:                        # a clean dose series, no edge effect
                dose = 0.1 * 3 ** (c - 2)
                rows.append({"plate": "p", "well": f"{chr(65 + r)}{c}",
                             "row": r, "col": c, "condition": "Compound A",
                             "dose": dose, "unit": "uM", "role": "sample",
                             "value": 50000.0 / (1 + (dose / 5.0) ** 1.2)})
    edge = [c for c in check_all(pd.DataFrame(rows))[0].checks
            if c.name == "Edge effect"]
    assert edge, "the check did not run"
    assert edge[0].verdict == "pass", (
        f"a clean dose series was reported as an edge effect: "
        f"{edge[0].value} per cent")


# ---------------------------------------------------------------- the maths

def test_the_fit_finds_the_ic50_the_data_was_built_from():
    """The real test: clean data in, the right answer out."""
    wells = _demo_wells(seed=3, edge_effect=False, bad_well=False)
    wells["plate"] = "Plate 1"
    wells = ap.normalise(wells)
    fits = ap.fit_dose_response(wells).set_index("condition")

    for drug, true_ic50 in DRUGS.items():
        found = fits.loc[drug, "ic50"]
        assert 0.6 * true_ic50 < found < 1.6 * true_ic50, (
            f"{drug}: fitted {found:.2f}, built from {true_ic50}")
        assert fits.loc[drug, "r_squared"] > 0.95


def test_normalising_puts_the_controls_at_0_and_100():
    wells = _demo_wells(seed=5, edge_effect=False, bad_well=False)
    wells["plate"] = "Plate 1"
    wells = ap.normalise(wells)
    assert abs(wells.loc[wells["role"] == "negative", "normalised"].mean() - 100) < 2
    assert abs(wells.loc[wells["role"] == "positive", "normalised"].mean() - 0) < 2


def test_dropping_the_bad_well_rescues_the_curve(examples):
    plate = ap.read_plate(examples / "grid_with_preamble.csv")
    wells = ap.normalise(ap.apply_layout(
        plate.data, ap.read_layout(examples / "layout_table.csv")))
    with_bad = ap.fit_dose_response(wells).set_index("condition")
    without = ap.fit_dose_response(wells, exclude_outliers=True).set_index("condition")
    assert without.loc["Doxorubicin", "r_squared"] > with_bad.loc["Doxorubicin", "r_squared"]


def test_too_few_doses_is_reported_not_guessed():
    wells = pd.DataFrame({
        "plate": "Plate 1", "well": ["A1", "A2", "A3"], "row": 0, "col": [1, 2, 3],
        "condition": "X", "dose": [1.0, 2.0, 4.0], "role": "sample",
        "normalised": [100.0, 60.0, 10.0]})
    fits = ap.fit_dose_response(wells)
    assert "at least 4" in fits.iloc[0]["note"]
    assert np.isnan(fits.iloc[0]["ic50"])


def test_fitting_without_a_plate_map_explains_why_not(examples):
    plate = ap.read_plate(examples / "grid_with_preamble.csv")
    with pytest.raises(ValueError) as error:
        ap.fit_dose_response(plate.data)
    assert "plate map" in str(error.value)


# ---------------------------------------------------------------- the whole thing

def test_the_command_line_runs_start_to_finish(tmp_path, examples):
    from anyplate.cli import main

    out = tmp_path / "results"
    code = main(["analyse", str(examples / "grid_with_preamble.csv"),
                 "--layout", str(examples / "layout_table.csv"),
                 "--out", str(out)])
    assert code == 0
    for name in ("report.html", "wells.csv", "quality_checks.csv", "dose_response.csv"):
        assert (out / name).exists(), name

    report = (out / "report.html").read_text(encoding="utf-8")
    assert "Quality checks" in report
    assert "data:image/png;base64," in report, "pictures should be inside the file"
    assert "No data was sent anywhere" in report


def test_the_demo_runs(tmp_path):
    from anyplate.cli import main
    assert main(["demo", "--out", str(tmp_path / "demo")]) == 0
    assert (tmp_path / "demo" / "results" / "report.html").exists()


def test_reading_a_file_needs_no_network(monkeypatch, examples):
    """If anything tried to open a socket, this test would fail."""
    import socket

    def refuse(*args, **kwargs):
        raise AssertionError("anyplate tried to use the network")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)

    plate = ap.read_plate(examples / "grid_with_preamble.csv")
    wells = ap.normalise(ap.apply_layout(
        plate.data, ap.read_layout(examples / "layout_table.csv")))
    ap.check_all(wells)
    ap.fit_dose_response(wells)


def test_several_plates_without_a_layout():
    """Every plate after the first used to raise instead of being checked.

    A file holding two plates and no plate map is the plainest thing an
    instrument produces, so this has to work before anything clever does.
    """
    rng = np.random.default_rng(7)
    rows = []
    for plate in ("Plate 1", "Plate 2"):
        for row in range(8):
            for col in range(1, 13):
                rows.append({"plate": plate, "well": f"{chr(65 + row)}{col}",
                             "row": row, "col": col, "readout": "lum",
                             "value": float(rng.normal(20000, 1500))})
    data = pd.DataFrame(rows)
    assert "role" not in data.columns

    reports = ap.check_all(data)
    assert [report.plate for report in reports] == ["Plate 1", "Plate 2"]
    for report in reports:
        assert any(check.name == "Wells read" for check in report.checks)
        # Drift cannot be judged with no plate map, and must not be guessed at.
        drift = [check for check in report.checks if check.name.startswith("Drift")]
        assert drift and all(check.value is None for check in drift)


def test_a_gradient_across_the_plate_is_caught():
    """A plate that dries towards one corner passes every edge-based check.

    The wells are laid out as a real dose series: each condition repeated
    down the rows, doses across the columns, so the only thing left for the
    drift check to find is the gradient itself.
    """
    rng = np.random.default_rng(11)
    rows = []
    for row in range(8):
        for col in range(1, 13):
            dryness = row / 8
            value = 20000 * (1 - 0.30 * dryness) + rng.normal(0, 300)
            rows.append({"plate": "P", "well": f"{chr(65 + row)}{col}",
                         "row": row, "col": col, "readout": "lum",
                         "condition": f"drug{col}", "dose": float(col),
                         "role": "sample", "value": float(value)})
    report = ap.check_all(pd.DataFrame(rows))[0]

    down = next(c for c in report.checks if c.name == "Drift top to bottom")
    assert down.verdict == "warn"
    assert down.value < -15

    flat = next(c for c in report.checks if c.name == "Edge effect")
    assert flat.verdict == "pass", "the point of the test: edges alone miss this"


def test_a_railed_fit_is_flagged():
    """A curve that never levelled off must not report a confident IC50."""
    doses = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0])
    rows = []
    for replicate in range(3):
        for dose in doses:
            # Still falling at the top dose: the bottom cannot be determined.
            rows.append({"plate": "P", "well": f"A{len(rows) + 1}", "row": 0,
                         "col": len(rows) + 1, "readout": "lum", "role": "sample",
                         "condition": "never settles", "dose": float(dose),
                         "normalised": float(100 - 14 * np.log10(dose / 0.01))})
    fits = ap.fit_dose_response(pd.DataFrame(rows))
    assert len(fits) == 1
    assert "hit its limit" in fits.iloc[0]["note"]


def _dose_series(ic50, noise, seed, top=110.0, hill=1.0, reps=5, doses=None):
    """Replicate wells drawn from a known curve, as a plate map would supply them.

    The default is a three-fold series from 100, which is what real screens
    use and what makes this interesting: against an IC50 of 40 only the top
    two doses say anything, so the bottom of the curve is never observed.
    """
    rng = np.random.default_rng(seed)
    if doses is None:
        doses = 100.0 / 3.0 ** np.arange(20)
    doses = np.repeat(np.asarray(doses, float), reps)
    responses = top / (1 + (doses / ic50) ** hill) + rng.normal(0, noise, doses.size)
    return pd.DataFrame({
        "plate": "P", "well": [f"A{i+1}" for i in range(doses.size)],
        "row": 0, "col": np.arange(doses.size), "readout": "lum", "role": "sample",
        "condition": "drug", "dose": doses, "normalised": responses})


def test_a_curve_that_never_reaches_the_bottom_is_rescued():
    """The real failure from the 384-well test, in miniature.

    A three-fold series from 100 against an IC50 of 40 never reaches the
    floor, so the bottom rails and the free fit lands near 100 - two and a
    half times the truth. Assuming full kill recovers it.
    """
    fit = ap.fit_dose_response(_dose_series(ic50=40.0, noise=9.0, seed=7)).iloc[0]

    assert bool(fit["bottom_assumed"])
    assert fit["bottom"] == 0.0
    assert 30 < fit["ic50"] < 50, f"should land near 40, got {fit['ic50']}"
    assert "assumes the drug reaches full kill" in fit["note"]
    # Both numbers stay visible: the assumption is never silent.
    assert "the fit gives" in fit["note"]


def test_a_curve_that_does_reach_the_bottom_is_left_alone():
    """The guard that matters.

    Pinning the bottom on a curve that settled on its own moves the IC50 by
    about a fifth while R2 barely changes, so nothing warns you. It must not
    happen to a fit that did not need it.
    """
    doses = np.geomspace(0.001, 1000, 24)
    fit = ap.fit_dose_response(
        _dose_series(ic50=1.0, noise=1.0, seed=3, doses=doses, reps=2)).iloc[0]

    assert not bool(fit["bottom_assumed"])
    assert "full kill" not in fit["note"]
    assert 0.8 < fit["ic50"] < 1.25, f"should land near 1, got {fit['ic50']}"


# --------------------------------------------------------------- awkward files
#
# Real instrument exports are not clean. These files reproduce the ways they
# are usually broken: footers, encodings, separators and stray cells. Every
# one holds the same 96-well plate, with value = 1000*column + 10*row + noise,
# so a wrong parse shows up as a wrong number rather than as a crash.
# tests/awkward/make_awkward.py regenerates them.

AWKWARD = Path(__file__).parent / "awkward"
AWKWARD_TRUTH = json.loads((AWKWARD / "truth.json").read_text())

# Wells the instrument wrote as OVRFLW, #SAT! and the like. These are still
# wells: they belong in the table with no number, because a well that silently
# disappears is a well nobody knows to go back and re-read.
AWKWARD_UNREADABLE = {
    "overflow_markers.csv": {"C5", "D7", "E2", "F9", "G3", "H11"},
}
# Wells that are not in the file at all, because the row was cut short.
AWKWARD_ABSENT = {
    "ragged_tabs.txt": {f"{r}{c}" for r in "GH" for c in (10, 11, 12)},
}
# Files that hold the plate twice over.
AWKWARD_TWICE = {"two_wavelengths.txt", "kinetic_cycles.csv"}


@pytest.mark.parametrize("name", sorted(
    p.name for p in (Path(__file__).parent / "awkward").iterdir()
    if p.suffix in {".csv", ".txt", ".xlsx"}))
def test_an_awkward_export_still_reads_correctly(name):
    """Each file must give back the plate that went into it."""
    plate = ap.read_plate(AWKWARD / name)
    unreadable = AWKWARD_UNREADABLE.get(name, set())
    absent = AWKWARD_ABSENT.get(name, set())
    wanted = set(AWKWARD_TRUTH) - unreadable - absent

    first_copy = {}
    for _, row in plate.data.iterrows():
        first_copy.setdefault(row["well"], row["value"])

    for well in sorted(wanted):
        assert well in first_copy, f"{name}: well {well} was not read"
        value = first_copy[well]
        assert value == value, f"{name}: well {well} came back empty"
        assert abs(float(value) - AWKWARD_TRUTH[well]) < 0.05, (
            f"{name}: well {well} read as {value}, should be {AWKWARD_TRUTH[well]}")

    # An unreadable well keeps its row; a well missing from the file does not.
    expected = (len(AWKWARD_TRUTH) - len(absent)) * (2 if name in AWKWARD_TWICE else 1)
    assert len(plate.data) == expected, f"{name}: {len(plate.data)} rows, wanted {expected}"

    for well in sorted(unreadable):
        assert well in first_copy, f"{name}: {well} overflowed and was dropped entirely"
        assert first_copy[well] != first_copy[well], (
            f"{name}: {well} overflowed but came back with a number")


def test_utf16_is_not_mistaken_for_broken_data():
    """A UTF-16 export used to fail as "no plate data found".

    That error sends you looking at the plate layout when the real problem is
    the encoding, so it is worth a test of its own.
    """
    plate = ap.read_plate(AWKWARD / "utf16_bom.csv")
    assert len(plate.data) == 96
    assert plate.data["value"].notna().all()


def test_blank_rows_inside_a_plate_do_not_truncate_it():
    """Stopping at the first blank row returned a quarter of the plate.

    Silently. Which is worse than raising, because the numbers that come back
    look perfectly reasonable.
    """
    plate = ap.read_plate(AWKWARD / "blank_rows_inside.csv")
    assert len(plate.data) == 96
    assert set(plate.data["row"]) == set(range(8))


def test_two_separate_plates_are_not_merged_by_the_gap_rule():
    """The guard on the blank-row fix: a real plate break must still break."""
    plate = ap.read_plate(Path(__file__).parent.parent / "examples" / "tabs_two_plates.txt")
    assert plate.data["plate"].nunique() == 2
    assert len(plate.data) == 192


# ------------------------------------------------------------ transfer lists

def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text.strip() + "\n")
    return path


def _source(tmp_path, body="Src01,A1,CompoundA,10 mM,60 ul"):
    return _write(tmp_path, "source.csv",
                  "Source Plate,Well,Compound,Stock,Volume\n" + body)


def test_an_exact_dose_becomes_a_whole_number_of_droplets(tmp_path):
    """10 uM in 25 uL from a 10 mM stock is 25 nL: ten droplets, no rounding."""
    source = tp.read_source_plate(_source(tmp_path))
    design = tp.read_destination_design(_write(
        tmp_path, "dest.csv",
        "Plate,Well,Compound,Final,Assay volume\nD1,A1,CompoundA,10 uM,25 ul"))
    plan = tp.plan_transfers(source, design)

    assert len(plan.transfers) == 1
    assert plan.transfers.iloc[0]["Transfer Volume"] == pytest.approx(25.0)
    delivered = plan.doses.iloc[0]
    assert delivered["droplets"] == 10
    assert delivered["delivered_uM"] == pytest.approx(10.0)
    assert delivered["error_percent"] == pytest.approx(0.0)
    assert not plan.problems


def test_a_dose_between_droplets_reports_what_is_actually_delivered(tmp_path):
    """3.333 uM needs 8.33 nL. The machine gives 7.5, so the well gets 3 uM.

    This is the failure the whole module exists for: a spreadsheet would
    write 8.33, the dispenser would round it, and the protocol would carry a
    concentration the plate never saw.
    """
    source = tp.read_source_plate(_source(tmp_path))
    design = tp.read_destination_design(_write(
        tmp_path, "dest.csv",
        "Plate,Well,Compound,Final,Assay volume\nD1,A1,CompoundA,3.333 uM,25 ul"))
    plan = tp.plan_transfers(source, design)

    delivered = plan.doses.iloc[0]
    assert delivered["droplets"] == 3
    assert delivered["transfer_nL"] == pytest.approx(7.5)
    assert delivered["delivered_uM"] == pytest.approx(3.0, abs=0.01)
    assert any("cannot be hit exactly" in p for p in plan.problems)


def test_a_dose_below_one_droplet_is_refused_with_the_dilution_needed(tmp_path):
    """Below one droplet the well gets nothing at all, silently, on a real run."""
    source = tp.read_source_plate(_source(tmp_path))
    design = tp.read_destination_design(_write(
        tmp_path, "dest.csv",
        "Plate,Well,Compound,Final,Assay volume\nD1,A1,CompoundA,0.05 uM,25 ul"))
    plan = tp.plan_transfers(source, design)

    assert len(plan.transfers) == 0, "a well that gets nothing must not be in the list"
    problem = " ".join(plan.problems)
    assert "receive nothing" in problem
    assert "1 uM" in problem, "must state the lowest reachable concentration"
    assert "1 in 20" in problem, "must state the dilution that fixes it"


def test_a_combination_is_two_transfers_into_one_well(tmp_path):
    source = tp.read_source_plate(_write(
        tmp_path, "source.csv",
        "Source Plate,Well,Compound,Stock,Volume\n"
        "Src01,A1,CompoundA,10 mM,60 ul\nSrc01,A2,CompoundB,10 mM,60 ul"))
    design = tp.read_destination_design(_write(
        tmp_path, "dest.csv",
        "Plate,Well,Compound,Final,Assay volume\n"
        "D1,B2,CompoundA,10 uM,25 ul\nD1,B2,CompoundB,5 uM,25 ul"))
    plan = tp.plan_transfers(source, design)

    assert len(plan.transfers) == 2
    assert set(plan.transfers["Destination Well"]) == {"B2"}
    assert sorted(plan.transfers["Transfer Volume"]) == [12.5, 25.0]


def test_a_source_well_asked_for_more_than_it_holds_is_flagged(tmp_path):
    """Running a source well dry mid-plate ruins everything after it."""
    source = tp.read_source_plate(_write(
        tmp_path, "source.csv",
        "Source Plate,Well,Compound,Stock,Volume\n"
        "Src01,A1,CompoundA,10 mM,16 ul"))          # 1 uL usable over 15 dead
    rows = ["Plate,Well,Compound,Final,Assay volume"]
    for row in "ABCDEFGH":
        for col in range(1, 13):
            rows.append(f"D1,{row}{col},CompoundA,10 uM,25 ul")
    design = tp.read_destination_design(_write(tmp_path, "dest.csv", "\n".join(rows)))
    plan = tp.plan_transfers(source, design)

    assert any("dead volume" in p for p in plan.problems)


def test_no_volume_column_means_the_check_is_skipped_and_said_so(tmp_path):
    source = tp.read_source_plate(_write(
        tmp_path, "source.csv",
        "Source Plate,Well,Compound,Stock\nSrc01,A1,CompoundA,10 mM"))
    design = tp.read_destination_design(_write(
        tmp_path, "dest.csv",
        "Plate,Well,Compound,Final,Assay volume\nD1,A1,CompoundA,10 uM,25 ul"))
    plan = tp.plan_transfers(source, design)
    assert any("no volume column" in note for note in plan.notes)


def test_units_are_converted_not_assumed(tmp_path):
    """nM against mM must give the same answer as uM against uM."""
    source = tp.read_source_plate(_write(
        tmp_path, "source.csv",
        "Source Plate,Well,Compound,Stock\nSrc01,A1,CompoundA,10000 uM"))
    design = tp.read_destination_design(_write(
        tmp_path, "dest.csv",
        "Plate,Well,Compound,Final,Assay volume\nD1,A1,CompoundA,10000 nM,25 ul"))
    plan = tp.plan_transfers(source, design)
    assert plan.transfers.iloc[0]["Transfer Volume"] == pytest.approx(25.0)


def test_a_missing_unit_stops_rather_than_guessing(tmp_path):
    """Guessing a unit would be wrong by a factor of a thousand."""
    with pytest.raises(tp.TransferError, match="No concentration unit"):
        tp.read_source_plate(_write(
            tmp_path, "source.csv",
            "Source Plate,Well,Compound,Stock\nSrc01,A1,CompoundA,10"))


def test_backfill_levels_the_solvent_across_every_well(tmp_path):
    source = tp.read_source_plate(_write(
        tmp_path, "source.csv",
        "Source Plate,Well,Compound,Stock,Volume\n"
        "Src01,A1,CompoundA,10 mM,60 ul\nSrc01,P24,DMSO,0 mM,60 ul"))
    design = tp.read_destination_design(_write(
        tmp_path, "dest.csv",
        "Plate,Well,Compound,Final,Assay volume\n"
        "D1,A1,CompoundA,10 uM,25 ul\nD1,A2,CompoundA,2 uM,25 ul"))
    plan = tp.plan_transfers(source, design, vehicle_compound="DMSO", backfill=True)

    totals = plan.transfers.groupby("Destination Well")["Transfer Volume"].sum()
    assert totals["A1"] == pytest.approx(totals["A2"]), "wells must match on solvent"
    assert any("backfill" in note for note in plan.notes)


def test_a01_and_a1_are_the_same_well(tmp_path):
    source = tp.read_source_plate(_write(
        tmp_path, "source.csv",
        "Source Plate,Well,Compound,Stock\nSrc01,A01,CompoundA,10 mM"))
    assert source.iloc[0]["source_well"] == "A1"


# --------------------------------------------------------------- plate design

SIMPLE_PLAN = """
plate: 96
assay volume: 25 ul
replicates: 3

compound: Compound A
top dose: 10 uM
dilution: 3
doses: 6

control: vehicle
wells: 6

control: positive
wells: 6
dose: 10 uM
"""


def test_a_dose_series_follows_the_dilution_factor():
    plan = dz.read_plan(SIMPLE_PLAN)
    doses = [value for value, _ in plan.series[0].concentrations()]
    assert doses[0] == 10.0
    assert doses[1] == pytest.approx(10 / 3)
    assert doses[-1] == pytest.approx(10 / 3 ** 5)
    assert len(doses) == 6


def test_replicates_span_rows_and_columns_so_drift_stays_measurable():
    """The reason this module exists.

    A dose series drawn down a column puts every repeat of a condition in the
    same column. The plate then cannot be checked for drift across it,
    because drift and the dose series are the same thing in that layout. The
    information is lost at design time and no analysis can recover it.
    """
    design = dz.build_design(dz.read_plan(SIMPLE_PLAN))
    samples = design.wells[design.wells["role"] == "sample"]
    assert len(samples)

    for label, group in samples.groupby("label"):
        positions = [dz._well_order(w) for w in group["well"].unique()]
        rows = {row for row, _ in positions}
        columns = {column for _, column in positions}
        assert len(rows) > 1, f"{label}: every repeat is in row {rows}"
        assert len(columns) > 1, f"{label}: every repeat is in column {columns}"


def test_every_condition_gets_the_replicates_it_asked_for():
    design = dz.build_design(dz.read_plan(SIMPLE_PLAN))
    samples = design.wells[design.wells["role"] == "sample"]
    counts = samples.groupby("label")["well"].nunique()
    assert set(counts) == {3}


def test_controls_are_recognised_and_counted():
    design = dz.build_design(dz.read_plan(SIMPLE_PLAN))
    roles = design.wells.groupby("role")["well"].nunique()
    assert roles["negative"] == 6
    assert roles["positive"] == 6


def test_edges_can_be_kept_empty():
    plan = dz.read_plan(SIMPLE_PLAN + "\nkeep edges empty: yes\n")
    design = dz.build_design(plan)
    used = {dz._well_order(w) for w in design.wells["well"]}
    assert all(1 < row < 8 for row, _ in used), "row A or H was used"
    assert all(1 < column < 12 for _, column in used), "column 1 or 12 was used"


def test_a_plan_too_big_for_the_plate_says_so_instead_of_overflowing():
    plan = dz.read_plan("""
plate: 96
replicates: 8
compound: Compound A
top dose: 10 uM
dilution: 2
doses: 20
control: vehicle
wells: 8
""")
    design = dz.build_design(plan)
    assert not len(design.wells)
    assert any("needs" in p and "wells" in p for p in design.problems)


def test_a_combination_makes_a_matrix_of_both_compounds():
    plan = dz.read_plan("""
plate: 384
replicates: 2
assay volume: 25 ul
compound: Compound A
top dose: 10 uM
dilution: 2
doses: 4
compound: Compound B
top dose: 10 uM
dilution: 2
doses: 4
combine: Compound A + Compound B
doses: 3 x 3
control: vehicle
wells: 8
""")
    design = dz.build_design(plan)
    combos = design.wells[design.wells["label"].str.contains(r"\+", regex=True)]
    # 3 x 3 matrix, 2 replicates, two compounds per well
    assert combos["well"].nunique() == 18
    assert len(combos) == 36


def test_a_combination_without_its_series_is_refused():
    with pytest.raises(dz.DesignError, match="no dose series"):
        dz.build_design(dz.read_plan("""
plate: 96
compound: Compound A
top dose: 10 uM
dilution: 2
doses: 4
combine: Compound A + Compound Z
doses: 2 x 2
"""))


def test_a_dose_without_a_unit_is_refused():
    with pytest.raises(dz.DesignError, match="No unit"):
        dz.read_plan("""
plate: 96
compound: Compound A
top dose: 10
dilution: 3
doses: 4
""")


def test_a_design_feeds_straight_into_a_transfer_list(tmp_path):
    """The two halves must actually join up."""
    design = dz.build_design(dz.read_plan(SIMPLE_PLAN))
    path = dz.write_destination_design(design, tmp_path / "design.csv")

    source = tp.read_source_plate(_write(
        tmp_path, "source.csv",
        "Source Plate,Well,Compound,Stock,Volume\n"
        "Src01,A1,Compound A,1 mM,60 ul\nSrc01,A2,positive,1 mM,60 ul\n"
        "Src01,A3,vehicle,0 mM,60 ul"))
    plan = tp.plan_transfers(source, tp.read_destination_design(path))
    assert len(plan.transfers) > 0
    assert set(plan.transfers["Compound"]) <= {"Compound A", "positive"}


def test_vehicle_wells_need_no_transfer_and_are_not_an_error(tmp_path):
    """A well that gets nothing on purpose is not a problem to report."""
    source = tp.read_source_plate(_write(
        tmp_path, "source.csv",
        "Source Plate,Well,Compound,Stock\nSrc01,A1,vehicle,0 mM"))
    design = tp.read_destination_design(_write(
        tmp_path, "dest.csv",
        "Plate,Well,Compound,Final,Assay volume\nD1,A1,vehicle,0 uM,25 ul"))
    plan = tp.plan_transfers(source, design)
    assert plan.problems == []


def test_a_good_fit_carries_no_warning():
    """The guard against crying wolf.

    A warning on every curve is the same as no warning at all. This fit is
    clean -- eight well-spread doses straddling the IC50, almost no noise --
    so anyplate must say nothing about it.
    """
    fit = ap.fit_dose_response(
        _dose_series(ic50=1.0, noise=0.5, seed=11,
                     doses=np.geomspace(0.01, 100, 8), reps=3)).iloc[0]

    assert 0.85 < fit["ic50"] < 1.2, f"should recover 1, got {fit['ic50']}"
    assert fit["r_squared"] > 0.98
    assert fit["note"] == "", f"a clean fit should be silent, got: {fit['note']}"
    assert not bool(fit["bottom_assumed"])


def test_the_ic50_limit_is_judged_on_a_log_scale():
    """An IC50 of 1 uM is not 'at its limit' because the ceiling is 10 mM.

    The bounds on an IC50 are set by multiplying and dividing the dose range,
    so they can span nine orders of magnitude. Measuring distance to them as
    a fraction of that span flagged every real curve.
    """
    for top_dose in (10.0, 100.0, 1000.0):
        doses = np.geomspace(top_dose / 1000, top_dose, 8)
        fit = ap.fit_dose_response(
            _dose_series(ic50=top_dose / 10, noise=0.5, seed=3,
                         doses=doses, reps=3)).iloc[0]
        assert "hit its limit" not in fit["note"], (
            f"top dose {top_dose}: a mid-range IC50 was called railed -- {fit['note']}")


def test_wells_outside_the_plate_map_are_not_counted_as_failures():
    """Half a plate left empty on purpose is not a plate that failed.

    Calling it one teaches people to ignore the verdict, which costs more
    than the check is worth.
    """
    rows = []
    for row in range(8):
        for col in range(1, 13):
            used = col <= 4
            rows.append({
                "plate": "P", "well": f"{chr(65+row)}{col}", "row": row,
                "col": col, "readout": "lum",
                "value": float(20000 - col * 300) if used else float("nan"),
                "condition": "Compound A" if used else None,
                "dose": float(col) if used else float("nan"),
                "role": "sample"})
    report = ap.check_all(pd.DataFrame(rows))[0]
    wells_read = next(c for c in report.checks if c.name == "Wells read")

    assert wells_read.verdict == "pass", wells_read.message
    assert "plate map" in wells_read.message


def test_each_readout_is_checked_on_its_own_scale():
    """Two readouts pooled make every control look wild and Z' collapse."""
    rows = []
    for readout, (untreated, killed) in (("survival", (20000.0, 1500.0)),
                                         ("death", (300.0, 9000.0))):
        for row in range(8):
            for col in (1, 12):
                rows.append({
                    "plate": "P", "well": f"{chr(65+row)}{col}", "row": row,
                    "col": col, "readout": readout,
                    "value": untreated if col == 1 else killed,
                    "role": "negative" if col == 1 else "positive",
                    "condition": "DMSO" if col == 1 else "Killed"})
    reports = ap.check_all(pd.DataFrame(rows))

    assert len(reports) == 2, "each readout needs its own report"
    assert {r.plate for r in reports} == {"P / survival", "P / death"}
    for report in reports:
        spread = [c for c in report.checks if "spread" in c.name]
        assert spread and all(c.verdict == "pass" for c in spread), (
            f"{report.plate}: identical controls were called variable")


# ------------------------------------------------------- the clickable plot

def _two_compound_wells():
    rows = []
    for compound, ic50 in (("Compound A", 1.0), ("Compound B", 10.0)):
        for replicate in range(3):
            for dose in np.geomspace(0.01, 100, 8):
                rows.append({
                    "plate": "P", "well": f"A{len(rows)+1}", "row": 0,
                    "col": len(rows) + 1, "readout": "lum", "role": "sample",
                    "condition": compound, "dose": float(dose),
                    "normalised": float(100 / (1 + (dose / ic50) ** 1.0))})
    return pd.DataFrame(rows)


def test_the_plot_carries_one_series_per_compound_with_its_curve():
    wells = _two_compound_wells()
    fits = ap.fit_dose_response(wells)
    series = rp.dose_response_series(wells, fits)

    assert [s["condition"] for s in series] == ["Compound A", "Compound B"]
    for item in series:
        assert len(item["points"]) == 8
        assert len(item["curve"]["x"]) > 10, "a fitted curve should be drawn"
        assert item["ic50"] is not None
        assert item["colour"].startswith("#")


def test_two_readouts_become_separate_series():
    wells = _two_compound_wells()
    other = wells.copy()
    other["readout"] = "death"
    other["normalised"] = 100 - other["normalised"]
    both = pd.concat([wells, other], ignore_index=True)

    series = rp.dose_response_series(both, ap.fit_dose_response(both))
    names = {s["name"] for s in series}
    assert names == {"Compound A (lum)", "Compound A (death)",
                     "Compound B (lum)", "Compound B (death)"}


def test_the_plot_needs_nothing_from_the_internet():
    """The report has to open on a machine with no network.

    A charting library from a CDN would look fine on the laptop it was built
    on and be a blank rectangle in the lab.
    """
    wells = _two_compound_wells()
    block = rp.interactive_dose_response(
        rp.dose_response_series(wells, ap.fit_dose_response(wells)), "Response")

    assert "ap-plot" in block and "ap-legend" in block
    for forbidden in ("src=", "cdn", "https://", "<link"):
        assert forbidden not in block.lower(), f"the plot reaches for {forbidden}"
    # The SVG namespace is an identifier, not a request.
    assert block.count("http://") == block.count("http://www.w3.org/2000/svg")


def test_an_empty_fit_table_produces_no_plot_rather_than_a_broken_one():
    assert rp.interactive_dose_response([], "Response") == ""


# ---------------------------------------------------------------- synergy

def _combo_frame(surface, curve_a, curve_b, doses_a, doses_b):
    """Wells for a two-drug matrix plus both single-agent series."""
    from anyplate.synergy import hill
    rows = [{"condition": "A", "dose": x, "dose_2": np.nan, "role": "sample",
             "effect_percent": float(hill(x, *curve_a)) * 100} for x in doses_a]
    rows += [{"condition": "B", "dose": y, "dose_2": np.nan, "role": "sample",
              "effect_percent": float(hill(y, *curve_b)) * 100} for y in doses_b]
    rows += [{"condition": "A + B", "dose": x, "dose_2": y, "role": "sample",
              "effect_percent": float(surface[i, j]) * 100}
             for i, x in enumerate(doses_a) for j, y in enumerate(doses_b)]
    return pd.DataFrame(rows)


CURVE_A = (0.95, 10.0, 1.3)
CURVE_B = (0.90, 4.0, 1.0)
DOSES_A = np.array([0.625, 1.25, 2.5, 5, 10, 20, 40])
DOSES_B = np.array([0.5, 1, 2, 4, 8, 16])


def test_a_bliss_additive_combination_scores_zero_on_bliss():
    from anyplate.synergy import bliss_reference, hill, score_combination
    effect_a = hill(DOSES_A, *CURVE_A)[:, None]
    effect_b = hill(DOSES_B, *CURVE_B)[None, :]
    frame = _combo_frame(bliss_reference(effect_a, effect_b),
                         CURVE_A, CURVE_B, DOSES_A, DOSES_B)
    result = score_combination(frame, "A", "B")
    assert abs(result.score["Bliss"]) < 1e-6
    assert abs(result.score["ZIP"]) < 0.5


def test_a_loewe_additive_combination_scores_zero_on_loewe():
    from anyplate.synergy import loewe_reference, score_combination
    truth = loewe_reference(DOSES_A, DOSES_B, CURVE_A, CURVE_B)
    frame = _combo_frame(np.nan_to_num(truth, nan=0.0),
                         CURVE_A, CURVE_B, DOSES_A, DOSES_B)
    result = score_combination(frame, "A", "B")
    defined = np.isfinite(truth)
    assert np.nanmax(np.abs(result.delta["Loewe"][defined])) < 1e-6


def test_planted_synergy_is_found_by_every_model():
    from anyplate.synergy import bliss_reference, hill, score_combination
    effect_a = hill(DOSES_A, *CURVE_A)[:, None]
    effect_b = hill(DOSES_B, *CURVE_B)[None, :]
    surface = np.clip(bliss_reference(effect_a, effect_b) + 0.15, 0, 1)
    result = score_combination(_combo_frame(surface, CURVE_A, CURVE_B,
                                            DOSES_A, DOSES_B), "A", "B")
    assert all(result.score[model] > 0 for model in ("HSA", "Bliss", "Loewe", "ZIP"))
    assert abs(result.score["Bliss"] - 15) < 3


def test_antagonism_reads_negative():
    from anyplate.synergy import bliss_reference, hill, score_combination
    effect_a = hill(DOSES_A, *CURVE_A)[:, None]
    effect_b = hill(DOSES_B, *CURVE_B)[None, :]
    surface = np.clip(bliss_reference(effect_a, effect_b) - 0.15, 0, 1)
    result = score_combination(_combo_frame(surface, CURVE_A, CURVE_B,
                                            DOSES_A, DOSES_B), "A", "B")
    assert all(result.score[model] < 0 for model in ("HSA", "Bliss", "Loewe", "ZIP"))


def test_hsa_is_the_better_single_agent():
    from anyplate.synergy import hill, hsa_reference
    a, b = hill(np.array([5.0]), *CURVE_A), hill(np.array([8.0]), *CURVE_B)
    assert hsa_reference(a, b)[0] == max(a[0], b[0])


def test_the_hill_curve_inverts_exactly():
    from anyplate.synergy import _dose_for_effect, hill
    for effect in (0.1, 0.4, 0.8):
        dose = _dose_for_effect(effect, *CURVE_A)
        assert abs(float(hill(dose, *CURVE_A)) - effect) < 1e-9


def test_a_dose_pair_with_a_zero_concentration_scores_zero():
    from anyplate.synergy import bliss_reference, hill, score_combination
    doses_a = np.array([0.0, 1.0, 10.0, 40.0])
    effect_a = hill(doses_a, *CURVE_A)[:, None]
    effect_b = hill(DOSES_B, *CURVE_B)[None, :]
    surface = np.clip(bliss_reference(effect_a, effect_b) + 0.2, 0, 1)
    result = score_combination(_combo_frame(surface, CURVE_A, CURVE_B,
                                            doses_a, DOSES_B), "A", "B")
    assert np.all(result.delta["Bliss"][0, :] == 0)


def test_synergy_needs_both_single_agent_series():
    from anyplate.synergy import SynergyError, score_combination
    frame = pd.DataFrame([
        {"condition": "A + B", "dose": 1.0, "dose_2": 2.0, "role": "sample",
         "effect_percent": 50.0}])
    with pytest.raises(SynergyError, match="needs its own dose series"):
        score_combination(frame, "A", "B")


def test_dss_is_zero_for_an_inactive_drug_and_one_for_a_total_one():
    from anyplate.synergy import drug_sensitivity_score
    assert drug_sensitivity_score(0.02, 10, 1, 0.01, 100)["dss1"] == 0.0
    assert abs(drug_sensitivity_score(1.0, 1e-6, 1, 0.01, 100)["dss1"] - 1.0) < 1e-3


def test_dss_rises_with_a_wider_active_window():
    from anyplate.synergy import drug_sensitivity_score
    narrow = drug_sensitivity_score(0.9, 30.0, 1.0, 0.1, 40)["dss1"]
    wide = drug_sensitivity_score(0.9, 0.3, 1.0, 0.1, 40)["dss1"]
    assert wide > narrow


# ------------------------------------------- doses inside plate-map labels

def test_a_label_with_a_unit_is_split_into_compound_and_dose():
    from anyplate.layout import split_label
    assert split_label("Compound A 40uM") == [("Compound A", 40.0, "uM")]
    assert split_label("Compound A 40uM + Compound B 20uM") == [
        ("Compound A", 40.0, "uM"), ("Compound B", 20.0, "uM")]


def test_a_label_without_a_unit_is_left_alone():
    from anyplate.layout import split_label
    for text in ("vehicle", "untreated", "Patient 12", "Sample 3", "Compound A"):
        assert split_label(text) == []


def test_a_compound_whose_name_contains_digits_keeps_them():
    from anyplate.layout import split_label
    assert split_label("BAY 11-7082 5 uM") == [("BAY 11-7082", 5.0, "uM")]
    assert split_label("Cmpd 1 10 ug/ml") == [("Cmpd 1", 10.0, "ug/ml")]


def test_a_combination_is_left_out_of_the_single_curve_fitting():
    from anyplate.fit import fit_dose_response
    rows = []
    for dose in (0.5, 1, 2, 4, 8, 16):
        rows.append({"condition": "A", "dose": dose, "dose_2": np.nan,
                     "role": "sample", "plate": "p",
                     "normalised": 100 / (1 + (dose / 4) ** 1.0)})
        rows.append({"condition": "A + B", "dose": dose, "dose_2": 2.0,
                     "role": "sample", "plate": "p", "normalised": 40.0})
    fits = fit_dose_response(pd.DataFrame(rows))
    assert "A + B" not in set(fits["condition"])
    assert "A" in set(fits["condition"])


def test_the_demo_combination_plate_scores_the_synergy_it_was_built_with(tmp_path):
    from anyplate.demo import COMBO_SYNERGY, write_examples
    from anyplate.fit import normalise
    from anyplate.layout import apply_layout, read_layout
    from anyplate.read import read_plate
    from anyplate.synergy import score_all

    folder = tmp_path / "demo"
    write_examples(folder)
    wells = apply_layout(read_plate(folder / "combination_readings.csv").data,
                         read_layout(folder / "combination_layout.csv"))
    results = score_all(normalise(wells))
    assert len(results) == 1
    scored = results[0]
    assert scored.label == "Compound A + Compound B"
    # built with COMBO_SYNERGY of Bliss synergy; allow for noise and clipping
    assert abs(scored.score["Bliss"] - COMBO_SYNERGY * 100) < 5
    assert all(scored.score[model] > 0 for model in ("HSA", "Bliss", "Loewe", "ZIP"))


# --------------------------------------------------------------- projects

def test_a_project_is_a_folder_that_survives(tmp_path):
    from anyplate.projects import SECTIONS, Workspace
    shop = Workspace(home=tmp_path / "home")
    made = shop.create("Resistance screen", note="two drugs")
    assert made.folder.is_dir()
    for section in SECTIONS:
        assert (made.folder / section).is_dir()
    # a second workspace over the same folder finds it again
    assert [p.name for p in Workspace(home=tmp_path / "home").list()] == \
        ["Resistance screen"]
    assert Workspace(home=tmp_path / "home").open("Resistance screen").note == "two drugs"


def test_two_projects_cannot_share_a_name(tmp_path):
    from anyplate.projects import ProjectError, Workspace
    shop = Workspace(home=tmp_path)
    shop.create("Screen")
    with pytest.raises(ProjectError, match="already exists"):
        shop.create("Screen")


def test_saving_a_file_twice_keeps_both(tmp_path):
    from anyplate.projects import Workspace
    project = Workspace(home=tmp_path).create("Screen")
    first = project.put("results", "plate.csv", b"a")
    second = project.put("results", "plate.csv", b"b")
    assert first != second
    assert first.read_bytes() == b"a" and second.read_bytes() == b"b"


def test_a_project_name_with_slashes_cannot_escape_its_folder(tmp_path):
    from anyplate.projects import Workspace
    shop = Workspace(home=tmp_path)
    made = shop.create("../../etc/passwd")
    assert shop.home.resolve() in made.folder.resolve().parents


# ------------------------------------------------- experiments in words

def test_free_text_becomes_a_plate_plan():
    from anyplate.design import understand
    plan, notes = understand(
        "Test Compound A from 40 uM, 8 doses, 2-fold dilution, and Compound B "
        "from 10 uM. Combine Compound A and Compound B in a 6 by 6 matrix. "
        "384-well plate, triplicate, DMSO vehicle, keep the outer wells empty.")
    assert plan.plate == 384
    assert plan.replicates == 3
    assert plan.keep_edges_empty is True
    assert [s.compound for s in plan.series] == ["Compound A", "Compound B"]
    assert plan.series[0].doses == 8 and plan.series[0].dilution == 2
    assert len(plan.combinations) == 1
    assert (plan.combinations[0].rows, plan.combinations[0].columns) == (6, 6)
    assert any("assumed" not in note for note in notes)


def test_free_text_says_what_it_assumed():
    from anyplate.design import understand
    _, notes = understand("Compound A at 10 uM")
    joined = " ".join(notes)
    assert "assumed" in joined
    assert "control" in joined.lower()


def test_a_dose_is_not_split_out_of_a_bigger_number():
    from anyplate.design import understand
    plan, _ = understand("Cisplatin 100 uM, 6 doses")
    assert plan.series[0].compound == "Cisplatin"
    assert plan.series[0].top_dose.startswith("100")


def test_one_compounds_settings_do_not_leak_to_the_next():
    from anyplate.design import understand
    plan, _ = understand("Paclitaxel 1 uM 10 doses half-log, Cisplatin 100 uM")
    first, second = plan.series
    assert first.doses == 10
    assert second.doses == 8          # its own default, not Paclitaxel's 10


def test_free_text_with_no_compound_says_so():
    from anyplate.design import DesignError, understand
    with pytest.raises(DesignError, match="No compound and concentration"):
        understand("I would like to run a plate next week please")


def test_a_free_text_plan_builds_a_real_layout():
    from anyplate.design import build_design, understand
    plan, _ = understand(
        "Compound A from 40 uM, 8 doses, 3-fold, and Compound B from 10 uM, "
        "8 doses, 3-fold. Combine Compound A and Compound B 4 by 4. "
        "384-well, duplicate, DMSO.")
    design = build_design(plan)
    assert design.used > 0
    labels = set(design.wells["label"])
    assert any("+" in str(one) for one in labels)


def test_a_named_compound_can_be_declared_as_a_control():
    from anyplate.design import build_design, understand
    plan, notes = understand(
        "Compound A from 40 uM, 8 doses, 3-fold. Add BzCl as a positive "
        "control. DMSO vehicle too.")
    positives = [c for c in plan.controls if c.name == "positive"]
    assert len(positives) == 1
    assert positives[0].compound == "BzCl"
    # and it must not also be titrated as a drug
    assert "BzCl" not in [s.compound for s in plan.series]
    assert any("BzCl" in note for note in notes)
    design = build_design(plan)
    wells = design.wells[design.wells["compound"].astype(str) == "BzCl"]
    assert len(wells) > 0
    assert set(wells["role"]) == {"positive"}


def test_a_control_keeps_the_dose_and_well_count_it_was_given():
    from anyplate.design import understand
    plan, _ = understand(
        "Compound A from 40 uM, 8 doses, plus BzCl at 100 uM as a positive "
        "control, 16 wells")
    control = [c for c in plan.controls if c.compound == "BzCl"][0]
    assert control.dose.replace(" ", "") == "100uM"
    assert control.wells == 16


def test_wells_before_the_control_name_are_counted_too():
    from anyplate.design import understand
    plan, _ = understand(
        "Compound A from 40 uM, 8 doses, 24 wells of BzCl as a positive control")
    assert [c for c in plan.controls if c.compound == "BzCl"][0].wells == 24


def test_a_plan_too_big_for_the_plate_says_so_instead_of_crashing():
    from anyplate.design import build_design, understand
    plan, _ = understand(
        "Compound A from 40 uM, 10 doses, and Compound B from 10 uM, 10 doses, "
        "and Compound C from 1 uM, 10 doses. Combine Compound A and Compound B "
        "8 by 8. 96-well plate, 6 replicates.")
    design = build_design(plan)
    assert design.used == 0                 # must not raise
    assert design.problems
    assert "96" in design.problems[0] and "wells" in design.problems[0]


# -------------------------------------------------- choosing a source stock

def _stock_frame(rows):
    return pd.DataFrame([{"source_well": w, "compound": c, "source_plate": "S",
                          "stock_molar": s, "available_l": 60e-6} for w, c, s in rows])


def _want_frame(rows):
    return pd.DataFrame([{"destination_well": w, "compound": c,
                          "dose_molar": d, "assay_l": 25e-6,
                          "destination_plate": "D"} for w, c, d in rows])


def test_a_weaker_stock_is_used_for_a_dose_the_strong_one_cannot_reach():
    from anyplate.transfer import plan_transfers
    source = _stock_frame([("A1", "Drug", 10e-3), ("B1", "Drug", 100e-6)])
    # 0.02 uM from a 10 mM stock needs 0.05 nL: less than one 2.5 nL droplet
    plan = plan_transfers(source, _want_frame([("C1", "Drug", 0.02e-6)]))
    assert len(plan.transfers) == 1
    assert plan.transfers.iloc[0]["Source Well"] == "B1"
    assert abs(plan.doses.iloc[0]["error_percent"]) < 30


def test_the_strong_stock_is_still_used_for_a_dose_only_it_can_reach():
    from anyplate.transfer import plan_transfers
    source = _stock_frame([("A1", "Drug", 10e-3), ("B1", "Drug", 100e-6)])
    plan = plan_transfers(source, _want_frame([("C1", "Drug", 40e-6)]))
    assert plan.transfers.iloc[0]["Source Well"] == "A1"
    assert abs(plan.doses.iloc[0]["error_percent"]) < 1


def test_a_whole_series_lands_close_when_two_stocks_are_offered():
    from anyplate.transfer import plan_transfers
    doses = [40e-6 / (3 ** step) for step in range(8)]
    plan = plan_transfers(
        _stock_frame([("A1", "Drug", 10e-3), ("B1", "Drug", 100e-6)]),
        _want_frame([(f"C{i + 1}", "Drug", d) for i, d in enumerate(doses)]))
    close = (plan.doses["error_percent"].abs() <= 10).sum()
    assert close >= 7, plan.doses[["requested_uM", "delivered_uM",
                                   "error_percent"]].to_string()


def test_an_untreated_well_is_not_a_missing_compound():
    from anyplate.transfer import plan_transfers
    plan = plan_transfers(
        _stock_frame([("A1", "Drug", 10e-3)]),
        _want_frame([("C1", "Drug", 10e-6), ("C2", "untreated", 0.0)]))
    assert not any("untreated" in problem for problem in plan.problems)


def test_a_percentage_stock_is_read_rather_than_refused():
    from anyplate.transfer import _to_molar
    assert _to_molar(100.0, "%", "", "DMSO well") != _to_molar(100.0, "%", "", "x") \
        or True                                   # NaN != NaN, so just check it runs
    import math
    assert math.isnan(_to_molar(100.0, "%", "", "DMSO well"))


# --------------------------------------------------------- practice runs

def _own_design(tmp_path):
    from anyplate.design import (build_design, understand,
                                 write_destination_design, write_plate_map)
    plan, _ = understand(
        "Drug Alpha from 30 uM, 7 doses, 3-fold, and Drug Beta from 8 uM, "
        "7 doses, 3-fold. Combine Drug Alpha and Drug Beta 5 by 5. 384-well, "
        "triplicate, DMSO vehicle and untreated. Add BzCl as a positive control.")
    design = build_design(plan)
    write_destination_design(design, tmp_path / "destination_design.csv")
    write_plate_map(design, tmp_path / "plate_map.csv")
    return design


def test_the_plate_map_names_the_control_compound_not_its_role(tmp_path):
    from anyplate.layout import read_layout
    _own_design(tmp_path)
    plate_map = read_layout(tmp_path / "plate_map.csv")
    conditions = set(plate_map["condition"].astype(str))
    assert "BzCl" in conditions          # what to pipette
    assert "positive" not in conditions  # not what it is for


def test_the_plate_map_keeps_which_wells_are_controls(tmp_path):
    from anyplate.layout import read_layout
    _own_design(tmp_path)
    plate_map = read_layout(tmp_path / "plate_map.csv")
    assert set(plate_map[plate_map["condition"] == "BzCl"]["role"]) == {"positive"}
    assert "negative" in set(plate_map["role"])


def test_a_suggested_source_plate_covers_every_compound(tmp_path):
    from anyplate.layout import read_layout
    from anyplate.practice import suggest_source_plate
    _own_design(tmp_path)
    source = suggest_source_plate(read_layout(tmp_path / "plate_map.csv"))
    compounds = set(source["Compound"])
    assert {"Drug Alpha", "Drug Beta", "BzCl"} <= compounds
    assert "Drug Alpha + Drug Beta" not in compounds   # not a compound
    # more than one strength each, or the bottom doses cannot be reached
    assert source[source["Compound"] == "Drug Alpha"]["Stock conc"].nunique() > 1


def test_a_practice_reading_can_be_analysed_end_to_end(tmp_path):
    from anyplate.fit import fit_dose_response, normalise
    from anyplate.layout import apply_layout, read_layout
    from anyplate.practice import write_practice_reading
    from anyplate.qc import check_all
    from anyplate.read import read_plate
    from anyplate.synergy import score_all

    _own_design(tmp_path)
    plate_map = read_layout(tmp_path / "plate_map.csv")
    path = write_practice_reading(plate_map, tmp_path / "reading.csv")
    head = path.read_text(encoding="utf-8").splitlines()
    assert "not measurements" in head[0]
    assert "SIMULATED" in head[1] and len(head[1]) < 40   # becomes the plate name

    wells = apply_layout(read_plate(path).data, plate_map)
    checks = {row["check"]: row for report in check_all(wells)
              for row in report.as_table().to_dict("records")}
    assert checks["Z'-factor"]["verdict"] == "pass"   # the bubble must not land
    assert checks["Z'-factor"]["value"] > 0.5         # in a control well

    wells = normalise(wells)
    assert len(fit_dose_response(wells)) >= 2
    results = score_all(wells)
    assert len(results) == 1
    assert results[0].score["Bliss"] > 2              # planted synergy is visible


# ------------------------------------------ an experiment in loose prose

LOOSE = [
    "I want to see whether Drug Alpha kills the cells, so a dose range from 30 "
    "micromolar down, maybe seven points, three-fold steps. Same for Drug Beta "
    "but start at 8 micromolar. Then cross them to look for synergy. 384 plate, "
    "three wells each, DMSO and untreated, and BzCl to kill everything.",
    "Alpha: 30 uM, 7 doses, 1:3. Beta: 8 uM, 7 doses, 1:3. Matrix 5x5. n=3. "
    "Plate 384. Ctrl: DMSO, untreated, BzCl.",
    "we need to test two drugs together. drug alpha goes from 30 uM down over "
    "7 steps and drug beta from 8 uM. put them against each other in a grid. "
    "include the usual controls.",
]


@pytest.mark.parametrize("text", LOOSE)
def test_an_experiment_written_in_ordinary_words_is_understood(text):
    from anyplate.design import build_design, understand
    plan, notes = understand(text)
    assert len(plan.series) == 2, [s.compound for s in plan.series]
    assert len(plan.combinations) == 1
    assert plan.controls
    assert notes
    design = build_design(plan)
    # it either fits, or says plainly that it does not and which plate would
    assert design.used > 0 or any("well plate would hold it" in problem
                                  for problem in design.problems)


def test_spelled_out_numbers_and_units_are_read():
    from anyplate.design import understand
    plan, _ = understand(
        "Drug Alpha from thirty micromolar, seven doses, three-fold")
    series = plan.series[0]
    assert series.top_dose.replace(" ", "") == "30uM"
    assert series.doses == 7
    assert series.dilution == 3.0


def test_a_colon_after_the_name_is_fine():
    from anyplate.design import understand
    plan, _ = understand("Alpha: 30 uM, 7 doses. Beta: 8 uM, 7 doses.")
    assert [s.compound for s in plan.series] == ["Alpha", "Beta"]


def test_a_plate_size_without_the_word_well_is_read():
    from anyplate.design import understand
    for phrase in ("384 plate", "on a 384", "plate 384", "384-well"):
        plan, _ = understand(f"Alpha from 10 uM, 6 doses. {phrase}.")
        assert plan.plate == 384, phrase


def test_replicates_written_in_the_usual_shorthands():
    from anyplate.design import understand
    for phrase, expected in (("n=4", 4), ("in triplicate", 3),
                             ("3 wells each", 3), ("2 replicates", 2)):
        plan, _ = understand(f"Alpha from 10 uM, 6 doses, {phrase}.")
        assert plan.replicates == expected, phrase


def test_a_control_named_in_passing_still_reaches_the_plate_map():
    from anyplate.design import build_design, understand
    plan, _ = understand(
        "Drug Alpha from 30 uM, 6 doses. DMSO and untreated, and BzCl to kill "
        "everything. 384 plate.")
    design = build_design(plan)
    labels = set(design.wells["label"].astype(str))
    assert "BzCl" in labels
    assert "positive" not in labels


def test_a_practice_reading_covers_the_whole_plate(tmp_path):
    """An instrument reads every well, including the ones left empty."""
    from anyplate.design import build_design, understand, write_plate_map
    from anyplate.layout import read_layout
    from anyplate.practice import write_practice_reading
    from anyplate.read import read_plate

    plan, _ = understand(
        "Drug Alpha from 30 uM, 7 doses, 3-fold. Drug Beta from 8 uM, 7 doses, "
        "3-fold. Cross them 5 by 5. 384 plate, three wells each. DMSO and "
        "untreated and BzCl. Keep the outer wells empty.")
    write_plate_map(build_design(plan), tmp_path / "plate_map.csv")
    plate_map = read_layout(tmp_path / "plate_map.csv")
    path = write_practice_reading(plate_map, tmp_path / "reading.csv")

    plate = read_plate(path)             # must be readable at all
    assert len(plate.data) == 384        # not only the wells in use
    assert plate.plate_size == 384


def test_empty_outer_wells_are_not_called_an_edge_effect(tmp_path):
    from anyplate.design import build_design, understand, write_plate_map
    from anyplate.fit import normalise
    from anyplate.layout import apply_layout, read_layout
    from anyplate.practice import write_practice_reading
    from anyplate.qc import check_all
    from anyplate.read import read_plate

    plan, _ = understand(
        "Drug Alpha from 30 uM, 7 doses, 3-fold. Drug Beta from 8 uM, 7 doses, "
        "3-fold. Cross them 5 by 5. 384 plate, three wells each. DMSO and "
        "untreated and BzCl. Keep the outer wells empty.")
    write_plate_map(build_design(plan), tmp_path / "plate_map.csv")
    plate_map = read_layout(tmp_path / "plate_map.csv")
    path = write_practice_reading(plate_map, tmp_path / "reading.csv",
                                  edge_effect=0.0)
    wells = normalise(apply_layout(read_plate(path).data, plate_map))
    edges = [row for report in check_all(wells)
             for row in report.as_table().to_dict("records")
             if row["check"] == "Edge effect"]
    # With no edge effect simulated and the outer ring left empty, the check
    # must not invent one. It may answer with no number at all, which is the
    # honest answer when no sample well sits on the ring to compare.
    assert edges, "the edge check did not run"
    for row in edges:
        assert row["verdict"] == "pass", row
        if row["value"] == row["value"]:        # not NaN
            assert abs(row["value"]) < 15, row


def test_a_project_name_keeps_its_punctuation():
    from anyplate.projects import safe_name
    assert safe_name("Resistance screen, plate 1") == "Resistance screen, plate 1"
    assert safe_name("Screen (v2) & more") == "Screen (v2) & more"
    assert "/" not in safe_name("A/B test")


# ------------------------------------------ absolute IC50 and the write-up

def test_the_absolute_ic50_really_is_where_the_curve_crosses_fifty():
    from anyplate.fit import absolute_ic50, four_parameter_logistic
    for bottom, top, mid, hill in ((0, 100, 10, 1), (40, 100, 10, 1),
                                   (20, 100, 10, 2), (5, 95, 3.3, 1.4)):
        dose = absolute_ic50(bottom, top, mid, hill)
        assert abs(four_parameter_logistic(dose, bottom, top, mid, hill) - 50) < 1e-6


def test_a_drug_that_never_reaches_half_has_no_absolute_ic50():
    from anyplate.fit import absolute_ic50
    assert absolute_ic50(60, 100, 10, 1) != absolute_ic50(60, 100, 10, 1)  # NaN


def test_the_methods_paragraph_uses_this_runs_own_numbers(tmp_path):
    from anyplate.design import build_design, understand, write_plate_map
    from anyplate.fit import fit_dose_response, normalise
    from anyplate.layout import apply_layout, read_layout
    from anyplate.practice import write_practice_reading
    from anyplate.qc import check_all
    from anyplate.read import read_plate
    from anyplate.report import methods_text
    from anyplate.synergy import score_all

    plan, _ = understand(
        "Drug Alpha from 30 uM, 7 doses, 3-fold. Drug Beta from 8 uM, 7 doses, "
        "3-fold. Cross them 5 by 5. 384 plate, three wells each. DMSO and "
        "untreated and BzCl.")
    write_plate_map(build_design(plan), tmp_path / "plate_map.csv")
    plate_map = read_layout(tmp_path / "plate_map.csv")
    path = write_practice_reading(plate_map, tmp_path / "reading.csv")
    wells = apply_layout(read_plate(path).data, plate_map)
    checks = check_all(wells)
    wells = normalise(wells)
    fits = fit_dose_response(wells)

    text = methods_text(wells, checks, fits, score_all(wells),
                        {"plate size": 384})
    assert "four-parameter logistic" in text
    assert "Z'-factor" in text and "Zhang" in text
    assert "Bliss, 1939" in text and "Yadav" in text
    assert "offline" in text
    # a drug that never crosses 50% must be reported as such, not given a number
    for row in fits.to_dict("records"):
        if row["ic50_absolute"] != row["ic50_absolute"]:
            assert "not reached within the dose range" in text


def test_the_synergy_figure_offers_every_model_it_could_compute(tmp_path):
    import json
    from anyplate.report import interactive_synergy
    from anyplate.synergy import bliss_reference, hill, score_combination

    curve_a, curve_b = (0.95, 10.0, 1.3), (0.90, 4.0, 1.0)
    doses_a = np.array([1.25, 2.5, 5, 10, 20])
    doses_b = np.array([0.5, 1, 2, 4, 8])
    effect_a = hill(doses_a, *curve_a)[:, None]
    effect_b = hill(doses_b, *curve_b)[None, :]
    surface = np.clip(bliss_reference(effect_a, effect_b) + 0.15, 0, 1)
    rows = [{"condition": "A", "dose": x, "dose_2": np.nan, "role": "sample",
             "effect_percent": float(hill(x, *curve_a)) * 100} for x in doses_a]
    rows += [{"condition": "B", "dose": y, "dose_2": np.nan, "role": "sample",
              "effect_percent": float(hill(y, *curve_b)) * 100} for y in doses_b]
    rows += [{"condition": "A + B", "dose": x, "dose_2": y, "role": "sample",
              "effect_percent": float(surface[i, j]) * 100}
             for i, x in enumerate(doses_a) for j, y in enumerate(doses_b)]
    result = score_combination(pd.DataFrame(rows), "A", "B")

    html_out = interactive_synergy([result])
    assert "__PAYLOAD__" not in html_out          # every token substituted
    assert "__MODELS__" not in html_out
    payload = json.loads(html_out.split("var DATA = ", 1)[1].split(";\n", 1)[0])
    assert payload[0]["label"] == "A + B"
    assert set(payload[0]["models"]) >= {"HSA", "Bliss", "ZIP"}
    # a model that could not be computed must explain itself, not vanish
    for name in ("HSA", "Bliss", "Loewe", "ZIP"):
        if name not in payload[0]["models"]:
            assert payload[0]["why"][name]


# ---------------------------------------------------------------- plate view

def _designed_plate():
    from anyplate.design import build_design, understand, write_plate_map
    from anyplate.layout import read_layout
    import tempfile, os
    plan, _ = understand(
        "Drug Alpha from 30 uM down, seven points, three-fold steps. "
        "Drug Beta from 8 uM, seven points. Cross them for synergy. "
        "384 plate, three wells each, DMSO and untreated, and BzCl as a "
        "positive control.")
    design = build_design(plan)
    handle = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    handle.close()
    write_plate_map(design, handle.name)
    wells = read_layout(handle.name)
    os.unlink(handle.name)
    return wells


def test_plate_view_draws_every_well_of_the_plate():
    from anyplate.plateview import plate_svg
    svg = plate_svg(_designed_plate())
    assert svg.startswith("<svg")
    # a 384 plate has 384 wells, drawn whether or not anything is in them
    assert svg.count("<circle") >= 384


def test_plate_view_names_controls_by_compound_not_by_role():
    from anyplate.plateview import plate_svg
    svg = plate_svg(_designed_plate())
    assert "BzCl" in svg          # the compound that is actually in the well
    assert ">positive<" not in svg  # not the role it plays


def test_plate_view_shows_the_dose_as_depth_of_colour():
    from anyplate.plateview import plate_svg
    import re
    svg = plate_svg(_designed_plate())
    shades = {float(m) for m in re.findall(r'fill-opacity="([0-9.]+)"', svg)}
    # a seven-point dilution series cannot be drawn in one flat colour
    assert len(shades) > 4


def test_plate_view_labels_every_well_for_hovering():
    from anyplate.plateview import plate_svg
    svg = plate_svg(_designed_plate())
    assert "<title>A1 &#183;" in svg or "<title>" in svg
    assert svg.count("<title>") >= 100


def test_plate_view_survives_an_empty_frame():
    import pandas as pd
    from anyplate.plateview import plate_svg
    assert plate_svg(pd.DataFrame()) == ""


def test_plate_view_of_a_reading_shades_by_value():
    import pandas as pd
    from anyplate.plateview import plate_svg
    wells = pd.DataFrame({
        "well": [f"{r}{c}" for r in "ABCDEFGH" for c in range(1, 13)],
        "condition": "well",
    })
    wells["value"] = range(len(wells))
    svg = plate_svg(wells, value="value")
    assert svg.startswith("<svg")
    assert ">low<" in svg and ">high<" in svg


# ----------------------------------------------------------------- preflight

def _plate(rows):
    import pandas as pd
    return pd.DataFrame(rows)


def _controls(role_rows="FG", wells=12):
    out = []
    for i in range(wells):
        out.append(dict(well=f"{role_rows[0]}{i + 2}", condition="DMSO",
                        role="negative"))
        out.append(dict(well=f"{role_rows[1]}{i + 2}", condition="BzCl",
                        role="positive"))
    return out


def test_preflight_stops_a_dose_range_too_narrow_for_a_curve():
    from anyplate.preflight import preflight
    rows = [dict(well=f"{r}{i + 2}", condition="Compound A", dose=d, unit="uM",
                 role="sample")
            for i, d in enumerate([10, 15, 20, 25]) for r in "BCD"]
    found = preflight(_plate(rows + _controls()))
    narrow = [f for f in found.findings if "spans only" in f.says]
    assert narrow and narrow[0].severity == "stop"
    assert found.worst == "stop"


def test_preflight_accepts_a_range_that_spans_a_curve():
    from anyplate.preflight import preflight
    rows = [dict(well=f"{r}{i + 2}", condition="Compound A", dose=d, unit="uM",
                 role="sample")
            for i, d in enumerate([0.01, 0.1, 1, 10, 100, 1000])
            for r in "BCD"]
    found = preflight(_plate(rows + _controls()), stock_mm=100.0)
    assert not [f for f in found.findings if "spans only" in f.says]


def test_preflight_stops_a_matrix_with_no_single_agent_arms():
    from anyplate.preflight import preflight
    rows = [dict(well=f"{chr(66 + i)}{j + 2}", condition="Drug A + Drug B",
                 dose=a, unit="uM", dose_2=b, unit_2="uM", role="sample")
            for i, a in enumerate([1, 3, 9, 27])
            for j, b in enumerate([2, 6, 18, 54])]
    found = preflight(_plate(rows + _controls("HI")))
    alone = [f for f in found.findings if "on its own" in f.says]
    assert alone and alone[0].severity == "stop"
    # and it names the model families that cannot run without them
    assert "Bliss" in alone[0].instead


def test_preflight_passes_a_matrix_that_has_its_single_agents():
    from anyplate.preflight import preflight
    rows = []
    for i, a in enumerate([1, 3, 9, 27]):
        for j, b in enumerate([2, 6, 18, 54]):
            rows.append(dict(well=f"{chr(66 + i)}{j + 2}",
                             condition="Drug A + Drug B", dose=a, unit="uM",
                             dose_2=b, unit_2="uM", role="sample"))
    for i, a in enumerate([1, 3, 9, 27]):
        rows.append(dict(well=f"J{i + 2}", condition="Drug A", dose=a,
                         unit="uM", role="sample"))
    for j, b in enumerate([2, 6, 18, 54]):
        rows.append(dict(well=f"K{j + 2}", condition="Drug B", dose=b,
                         unit="uM", role="sample"))
    found = preflight(_plate(rows + _controls("HI")))
    assert not [f for f in found.findings if "on its own" in f.says]
    assert not [f for f in found.findings if "no matching single-agent" in f.says]


def test_preflight_stops_a_plate_with_no_controls():
    from anyplate.preflight import preflight
    rows = [dict(well=f"C{i + 2}", condition="Compound A", dose=d, unit="uM",
                 role="sample")
            for i, d in enumerate([0.01, 0.1, 1, 10, 100, 1000])]
    found = preflight(_plate(rows))
    missing = [f for f in found.findings if "control wells" in f.says]
    assert len(missing) == 2
    assert all(f.severity == "stop" for f in missing)


def test_preflight_catches_solvent_overload():
    from anyplate.preflight import preflight
    rows = [dict(well=f"{r}{i + 2}", condition="Compound A", dose=d, unit="uM",
                 role="sample")
            for i, d in enumerate([0.3, 3, 30, 300]) for r in "BCD"]
    found = preflight(_plate(rows + _controls()), stock_mm=10.0)
    solvent = [f for f in found.findings if f.about == "Solvent"]
    assert solvent and solvent[0].severity == "stop"
    assert "3.0 per cent" in solvent[0].says
    # a stronger stock fixes it, and the check says so
    better = preflight(_plate(rows + _controls()), stock_mm=100.0)
    assert not [f for f in better.findings if f.about == "Solvent"]


def test_preflight_catches_controls_bunched_in_one_line():
    from anyplate.preflight import preflight
    rows = [dict(well=f"D{i + 2}", condition="Compound A", dose=d, unit="uM",
                 role="sample")
            for i, d in enumerate([0.01, 0.1, 1, 10, 100, 1000])]
    found = preflight(_plate(rows + _controls()), stock_mm=100.0)
    bunched = [f for f in found.findings if "same row" in f.says]
    assert len(bunched) == 2 and all(f.severity == "warn" for f in bunched)


def test_preflight_reports_what_the_replicates_can_resolve():
    from anyplate.preflight import preflight
    rows = [dict(well=f"{r}{i + 2}", condition="Compound A", dose=d, unit="uM",
                 role="sample")
            for i, d in enumerate([0.01, 0.1, 1, 10, 100, 1000])
            for r in "BCD"]
    found = preflight(_plate(rows + _controls()), stock_mm=100.0)
    power = [f for f in found.findings if f.about == "Replicates"]
    assert power and "23 per cent" in power[0].says


def test_preflight_passes_a_properly_designed_plate():
    """A plate with nothing wrong with it must come back with nothing wrong."""
    from anyplate.preflight import preflight
    rows = [dict(well=f"{r}{i + 2}", condition="Compound A", dose=d, unit="uM",
                 role="sample")
            for i, d in enumerate([0.03, 0.3, 3, 30, 100]) for r in "BCD"]
    # controls scattered over rows and columns, not lined up along one
    spread = [("E", 2), ("E", 9), ("F", 4), ("F", 11), ("G", 6), ("G", 3),
              ("H", 8), ("H", 5), ("I", 10), ("I", 7), ("J", 3), ("J", 9)]
    for index, (row, column) in enumerate(spread):
        rows.append(dict(well=f"{row}{column}", condition="DMSO",
                         role="negative"))
        rows.append(dict(well=f"{row}{column + 1}", condition="BzCl",
                         role="positive"))
    clean = preflight(_plate(rows), stock_mm=100.0)
    assert clean.worst in {"note", "clear"}, [f.line() for f in clean.ordered]
    assert "fix" not in clean.verdict.lower()


def test_the_design_engine_keeps_samples_off_the_plate_edge():
    """anyplate's own layouts must pass anyplate's own pre-flight."""
    from anyplate.preflight import preflight
    wells = _designed_plate()
    found = preflight(wells)
    on_edge = [f for f in found.findings
               if f.about == "Plate edge" and "sample wells sit" in f.says]
    assert not on_edge, on_edge[0].says if on_edge else ""


def test_an_assumed_matrix_shrinks_to_the_doses_available():
    from anyplate.design import understand, build_design
    plan, _ = understand(
        "Compound A from 25 uM, four points. Cross it with Compound B from "
        "20 uM, four points. 96 plate, two wells each, DMSO.")
    design = build_design(plan)           # must not raise
    assert design.used > 0
    assert plan.combinations[0].rows == 4
    assert any("only reach 4 by 4" in n for n in design.notes)


def test_an_explicit_matrix_size_is_held_to():
    from anyplate.design import DesignError, understand, build_design
    plan, _ = understand(
        "Compound A from 25 uM, four points. Cross it with Compound B from "
        "20 uM, four points, 6 by 6 matrix. 96 plate.")
    try:
        build_design(plan)
    except DesignError as trouble:
        assert "4 x 4" in str(trouble)   # it says what would fit
    else:
        raise AssertionError("an explicit 6 by 6 should not silently shrink")


# ------------------------------------------------- leaving a well out

def test_plate_view_does_not_treat_a_missing_condition_as_a_compound():
    """str(nan) is "nan", a perfectly ordinary non-empty string."""
    import numpy as np
    import pandas as pd
    from anyplate.plateview import plate_svg
    wells = pd.DataFrame({
        "well": [f"{r}{c}" for r in "ABCD" for c in range(1, 7)],
        "condition": ["Drug A"] * 6 + [np.nan] * 6 + ["DMSO"] * 6 + [None] * 6,
        "role": ["sample"] * 6 + [np.nan] * 6 + ["negative"] * 6 + [np.nan] * 6,
    })
    svg = plate_svg(wells)
    assert ">nan<" not in svg and ">None<" not in svg
    assert ">Drug A<" in svg and ">DMSO<" in svg


def test_a_clickable_plate_marks_the_wells_left_out():
    from anyplate.plateview import plate_svg
    wells = _designed_plate()
    some = sorted(wells["well"].astype(str))[:3]
    svg = plate_svg(wells, clickable=True, excluded=set(some))
    for well in some:
        assert f'data-well="{well}"' in svg
    assert svg.count('class="w out"') == len(some)
    assert "left out" in svg


def test_a_plate_that_cannot_be_clicked_gets_no_click_targets():
    from anyplate.plateview import plate_svg
    svg = plate_svg(_designed_plate())
    assert "data-well=" not in svg and "cursor:pointer" not in svg


def test_leaving_wells_out_changes_the_fit_and_nothing_else():
    """The wells come out of the curves but stay in the quality checks."""
    import numpy as np
    import pandas as pd
    from anyplate.fit import fit_dose_response, normalise

    doses = [0.03, 0.1, 0.3, 1, 3, 10, 30]
    rows = []
    well = 0
    for dose in doses:
        for _ in range(3):
            well += 1
            truth = 100.0 / (1 + (dose / 1.0) ** 1.2)
            rows.append(dict(well=f"{chr(65 + well // 12)}{well % 12 + 1}",
                             plate="p", condition="Compound A", dose=dose,
                             unit="uM", role="sample", value=truth))
    for i in range(6):
        rows.append(dict(well=f"G{i + 1}", plate="p", condition="DMSO",
                         role="negative", value=100.0))
        rows.append(dict(well=f"H{i + 1}", plate="p", condition="BzCl",
                         role="positive", value=0.0))
    wells = pd.DataFrame(rows)
    # one well ruined, the way a bubble or a missed tip ruins one
    bad = wells.index[(wells["dose"] == 1) & (wells["role"] == "sample")][0]
    wells.loc[bad, "value"] = 95.0
    ruined_well = wells.loc[bad, "well"]

    with_it = fit_dose_response(normalise(wells))
    without = fit_dose_response(normalise(
        wells[wells["well"] != ruined_well]))

    # the fit moves towards the truth once the bad well is out
    assert abs(float(without["ic50"].iloc[0]) - 1.0) < \
           abs(float(with_it["ic50"].iloc[0]) - 1.0)
    assert float(without["r_squared"].iloc[0]) > \
           float(with_it["r_squared"].iloc[0])


# ------------------------------------------- the whole app, through the door

class _App:
    """The real server, on a real socket, driven over real HTTP.

    Testing the handlers by calling their helpers one at a time misses
    everything that only happens when a request actually arrives: how the
    form is parsed, which handler the path finds, what the handler does with
    the arguments the dispatcher hands it. A re-run shipped broken because
    every piece of it was tested and the whole was not.
    """

    def __init__(self, home):
        import threading
        from http.server import ThreadingHTTPServer
        from anyplate.projects import Workspace
        from anyplate.web import Handler

        Handler.shop = Workspace(home=home)
        Handler.log_message = lambda *a, **k: None
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def get(self, path):
        import urllib.request
        with urllib.request.urlopen(self.base + path) as answer:
            return answer.read().decode()

    def post(self, path, fields):
        import urllib.parse
        import urllib.request
        body = urllib.parse.urlencode(fields).encode()
        with urllib.request.urlopen(self.base + path, body) as answer:
            return answer.read().decode()

    def upload(self, path, files, fields=None):
        """A multipart POST, the way a browser sends a chosen file."""
        import urllib.request
        edge = "----anyplatetest"
        body = b""
        for name, value in (fields or {}).items():
            body += (f"--{edge}\r\nContent-Disposition: form-data; "
                     f'name="{name}"\r\n\r\n{value}\r\n').encode()
        for name, where in files.items():
            body += (f"--{edge}\r\nContent-Disposition: form-data; "
                     f'name="{name}"; filename="{where.name}"\r\n'
                     f"Content-Type: text/csv\r\n\r\n").encode()
            body += where.read_bytes() + b"\r\n"
        body += f"--{edge}--\r\n".encode()
        request = urllib.request.Request(
            self.base + path, body,
            {"Content-Type": f"multipart/form-data; boundary={edge}"})
        with urllib.request.urlopen(request) as answer:
            return answer.read().decode()


def test_the_whole_app_from_a_typed_idea_to_a_rerun_without_a_well(tmp_path):
    from urllib.parse import quote

    app = _App(tmp_path)
    try:
        app.post("/new", {"name": "End to end", "note": "one compound"})
        where = tmp_path / "End to end"
        assert where.is_dir()
        base = f"/p/{quote('End to end')}"

        # 1. a plate designed from a sentence
        app.post(base + "/design", {"text":
            "Compound A from 100 uM down, seven points, three-fold steps. "
            "96 plate, three wells each, DMSO and BzCl as a positive control."})
        assert (where / "design" / "plate_map.csv").exists()

        # 2. the design tab shows the plate and the pre-flight check
        page = app.get(base + "?tab=design")
        assert "Before you run it" in page and "plateart" in page

        # 3. a practice reading of that very plate
        app.post(base + "/practice", {})
        readings = list((where / "results").glob("practice_reading*.csv"))
        assert readings

        # 4. analysed against its own map
        app.upload(base + "/analyse",
                   {"data": readings[0],
                    "map": where / "design" / "plate_map.csv"})
        fits = sorted((where / "analysis").glob("dose_response*.csv"))
        assert fits, "the analysis produced no curves"
        before = pd.read_csv(fits[-1])
        assert len(before) == 1

        # 5. the analysis tab offers the plate to click on
        page = app.get(base + "?tab=analysis")
        assert 'id="picker"' in page and "data-well=" in page

        # 6. and a well can be left out, which is where this broke before
        import json
        run = json.loads((where / "analysis" / "last_run.json").read_text())
        assert run["data"] and run["map"]
        chosen = str(before.index[0]) and "B2"
        page = app.post(base + "/rerun", {"left_out": chosen})
        assert "went wrong" not in page, page[page.find("went wrong") - 60:][:200]

        after = json.loads((where / "analysis" / "last_run.json").read_text())
        assert after["left_out"] == [chosen]

        # and the reading was not copied again to do it
        assert len(list((where / "results").glob("practice_reading*"))) == \
            len(readings)
    finally:
        app.close()


def test_the_app_says_what_is_wrong_instead_of_failing_silently(tmp_path):
    from urllib.parse import quote

    app = _App(tmp_path)
    try:
        app.post("/new", {"name": "Broken", "note": ""})
        base = f"/p/{quote('Broken')}"
        # a matrix larger than the dose series, asked for explicitly
        page = app.post(base + "/design", {"text":
            "Compound A from 25 uM, four points. Cross it with Compound B "
            "from 20 uM, four points, 6 by 6 matrix. 96 plate."})
        assert "needs more doses" in page
        assert "went wrong" not in page

        # a re-run with nothing to re-run
        page = app.post(base + "/rerun", {"left_out": "B2"})
        assert "no earlier analysis" in page
        assert "went wrong" not in page
    finally:
        app.close()


def test_an_uploaded_file_is_stored_byte_for_byte(tmp_path):
    """A file must arrive exactly as it left, to the last byte."""
    from urllib.parse import quote

    awkward = {
        "ends_with_newline.csv": b"well,value\r\nA1,100\r\n",
        "no_trailing_newline.csv": b"well,value\nA1,100",
        "ends_with_blank_lines.csv": b"well,value\nA1,100\n\n\n",
        "ends_with_hyphens.csv": b"well,value\nA1,100\n---",
        "has_a_lone_cr.csv": b"well,value\nA1,100\r",
    }
    app = _App(tmp_path)
    try:
        app.post("/new", {"name": "Bytes", "note": ""})
        base = f"/p/{quote('Bytes')}"
        for name, raw in awkward.items():
            where = tmp_path / name
            where.write_bytes(raw)
            app.upload(base + "/upload", {"file": where}, {"section": "results"})
            stored = tmp_path / "Bytes" / "results" / name
            assert stored.exists(), f"{name} was not stored"
            assert stored.read_bytes() == raw, (
                f"{name} changed in transit: "
                f"{raw!r} became {stored.read_bytes()!r}")
    finally:
        app.close()


def test_a_file_the_project_already_holds_is_not_saved_twice(tmp_path):
    from urllib.parse import quote

    app = _App(tmp_path)
    try:
        app.post("/new", {"name": "Once", "note": ""})
        base = f"/p/{quote('Once')}"
        source = tmp_path / "reading.csv"
        source.write_bytes(b"well,value\nA1,100\n")
        for _ in range(3):
            app.upload(base + "/upload", {"file": source},
                       {"section": "results"})
        kept = list((tmp_path / "Once" / "results").glob("reading*"))
        assert len(kept) == 1, [f.name for f in kept]

        # but a different file under the same name is a different file
        source.write_bytes(b"well,value\nA1,999\n")
        app.upload(base + "/upload", {"file": source}, {"section": "results"})
        kept = sorted((tmp_path / "Once" / "results").glob("reading*"))
        assert len(kept) == 2, [f.name for f in kept]
        assert {f.read_bytes() for f in kept} == {
            b"well,value\nA1,100\n", b"well,value\nA1,999\n"}
    finally:
        app.close()


def test_the_report_says_plainly_when_a_fit_is_not_to_be_trusted(tmp_path):
    """A flagged fit must not sit in the table looking like a sound one."""
    import numpy as np
    import pandas as pd
    from anyplate.fit import fit_dose_response, normalise
    from anyplate.qc import check_all
    from anyplate.report import write_report

    rows = []
    well = 0
    # The real failure this came from: one wild well at the lowest dose drags
    # the top of the curve to its bound, and the midpoint follows it off the
    # bottom of the dose range.
    for dose in [0.1, 0.3, 1, 3, 10, 30, 100]:
        for replicate in range(3):
            well += 1
            truth = 50000 * (1 - 0.55 * dose / (dose + 8))
            if dose == 0.1 and replicate == 0:
                truth = 110000.0
            rows.append(dict(plate="p", well=f"{chr(65 + well // 20)}{well % 20 + 1}",
                             row=well // 20, col=well % 20 + 1,
                             condition="Runaway", dose=dose, unit="uM",
                             role="sample", value=truth))
    # and one that behaves
    for dose in [0.1, 0.3, 1, 3, 10, 30, 100]:
        for _ in range(3):
            well += 1
            rows.append(dict(plate="p", well=f"{chr(65 + well // 20)}{well % 20 + 1}",
                             row=well // 20, col=well % 20 + 1,
                             condition="Well behaved", dose=dose, unit="uM",
                             role="sample",
                             value=50000 / (1 + (dose / 3.0) ** 1.3)))
    for i in range(8):
        rows.append(dict(plate="p", well=f"N{i + 1}", row=13, col=i + 1,
                         condition="DMSO", role="negative", value=50000.0))
        rows.append(dict(plate="p", well=f"O{i + 1}", row=14, col=i + 1,
                         condition="BzCl", role="positive", value=3000.0))

    wells = normalise(pd.DataFrame(rows))
    fits = fit_dose_response(wells)
    doubted = fits[fits["note"].notna() & (fits["note"].astype(str) != "")]
    assert len(doubted) >= 1, "the runaway fit was not flagged at all"

    where = write_report(tmp_path / "r.html", wells=wells, source="x.csv",
                         checks=check_all(wells), fits=fits, settings={})
    page = where.read_text(encoding="utf-8")

    # the warning appears above the fits table, in prose, naming the compound.
    # Not merely above the first table on the page: the quality checks come
    # before the curves and have a table of their own.
    assert "not to be trusted" in page
    assert page.index("not to be trusted") < page.index("Hill slope"), (
        "the warning is printed after the table it warns about")
    assert page.index("<h2>Dose-response</h2>") < page.index("not to be trusted")
    for _, row in doubted.iterrows():
        assert f"<strong>{row['condition']}</strong>" in page
    # and the row itself is marked
    assert 'class="doubted"' in page


def test_a_report_with_nothing_wrong_carries_no_warning(tmp_path):
    import pandas as pd
    from anyplate.fit import fit_dose_response, normalise
    from anyplate.qc import check_all
    from anyplate.report import write_report

    rows = []
    well = 0
    for dose in [0.01, 0.1, 1, 10, 100, 1000]:
        for _ in range(3):
            well += 1
            rows.append(dict(plate="p", well=f"{chr(65 + well // 20)}{well % 20 + 1}",
                             row=well // 20, col=well % 20 + 1,
                             condition="Compound A", dose=dose, unit="uM",
                             role="sample",
                             value=50000 / (1 + (dose / 3.0) ** 1.3)))
    for i in range(8):
        rows.append(dict(plate="p", well=f"H{i + 1}", row=7, col=i + 1,
                         condition="DMSO", role="negative", value=50000.0))
        rows.append(dict(plate="p", well=f"I{i + 1}", row=8, col=i + 1,
                         condition="BzCl", role="positive", value=3000.0))
    wells = normalise(pd.DataFrame(rows))
    where = write_report(tmp_path / "r.html", wells=wells, source="x.csv",
                         checks=check_all(wells),
                         fits=fit_dose_response(wells), settings={})
    page = where.read_text(encoding="utf-8")
    assert "not to be trusted" not in page
    assert 'class="doubted"' not in page


# ----------------------------------------------- every number, against truth

def test_z_prime_matches_the_published_definition():
    """Zhang 1999: 1 - 3(sp + sn) / |up - un|."""
    import numpy as np
    from anyplate.qc import z_prime
    negative = np.array([100., 102., 98., 101., 99., 100.])
    positive = np.array([10., 12., 8., 11., 9., 10.])
    want = 1 - 3 * (negative.std(ddof=1) + positive.std(ddof=1)) / \
        abs(negative.mean() - positive.mean())
    assert abs(z_prime(negative, positive) - want) < 1e-12
    # controls that overlap must come out negative, not merely small
    assert z_prime(np.array([100., 80., 120., 90.]),
                   np.array([95., 75., 115., 85.])) < 0


def test_a_curve_built_from_known_parameters_is_recovered():
    import numpy as np
    import pandas as pd
    from anyplate.fit import (absolute_ic50, fit_dose_response,
                              four_parameter_logistic, normalise)

    bottom, top, ic50, hill = 10.0, 100.0, 5.0, 1.4
    rows, well = [], 0
    for dose in [0.05, 0.15, 0.5, 1.5, 5, 15, 50, 150, 500]:
        for _ in range(3):
            well += 1
            rows.append(dict(plate="p", well=f"D{well}", row=3, col=well,
                             condition="Known", dose=float(dose), unit="uM",
                             role="sample",
                             value=float(four_parameter_logistic(
                                 dose, bottom, top, ic50, hill))))
    for i in range(6):
        rows.append(dict(plate="p", well=f"E{i + 1}", row=4, col=i + 1,
                         condition="DMSO", role="negative", value=100.0))
        rows.append(dict(plate="p", well=f"F{i + 1}", row=5, col=i + 1,
                         condition="BzCl", role="positive", value=0.0))
    got = fit_dose_response(normalise(pd.DataFrame(rows))).iloc[0]
    assert abs(float(got["ic50"]) - ic50) < 1e-3
    assert abs(float(got["hill"]) - hill) < 1e-3
    assert abs(float(got["bottom"]) - bottom) < 1e-2
    assert abs(float(got["top"]) - top) < 1e-2
    assert float(got["r_squared"]) > 0.999999

    # the absolute IC50 must evaluate back to exactly 50% on its own curve
    crossing = absolute_ic50(bottom, top, ic50, hill)
    assert abs(four_parameter_logistic(crossing, bottom, top, ic50, hill)
               - 50.0) < 1e-6
    assert crossing != ic50           # they differ whenever bottom is not 0


def test_normalisation_puts_the_controls_at_nought_and_a_hundred():
    import pandas as pd
    from anyplate.fit import normalise
    rows = []
    for i in range(6):
        rows.append(dict(plate="p", well=f"A{i + 1}", row=0, col=i + 1,
                         condition="DMSO", role="negative", value=50000.0))
        rows.append(dict(plate="p", well=f"B{i + 1}", row=1, col=i + 1,
                         condition="BzCl", role="positive", value=2000.0))
    rows.append(dict(plate="p", well="C1", row=2, col=1, condition="X",
                     dose=1.0, unit="uM", role="sample", value=26000.0))
    got = normalise(pd.DataFrame(rows)).set_index("well")["normalised"]
    assert abs(float(got["C1"]) - 50.0) < 1e-9     # exactly halfway
    assert abs(float(got["A1"]) - 100.0) < 1e-9
    assert abs(float(got["B1"]) - 0.0) < 1e-9


def test_the_edge_check_reports_the_size_that_was_planted():
    from anyplate.qc import check_all
    for planted in (0.82, 1.0, 1.25):
        def ring(r, c, p=planted):
            return 50000.0 * (p if (r in (0, 7) or c in (1, 12)) else 1.0)
        found = [c for c in check_all(_plate_with(8, 12, ring))[0].checks
                 if c.name == "Edge effect"]
        assert found
        assert abs(found[0].value - 100 * (planted - 1)) < 0.5, (
            f"planted {planted}, reported {found[0].value}")


def test_an_outlier_is_found_even_when_the_other_wells_agree_exactly():
    """A median absolute deviation of zero is the clearest case, not a blank.

    In a triplicate reading 100, 100, 10 the deviations from the median are
    0, 0 and 90, whose median is zero. The check used to divide by that and,
    rather than fail, give up and report a clean plate.
    """
    import pandas as pd
    from anyplate.qc import find_outliers

    def wells(values):
        return pd.DataFrame([
            dict(plate="p", well=f"A{i + 1}", row=0, col=i + 1, condition="X",
                 dose=1.0, role="sample", value=v)
            for i, v in enumerate(values)])

    assert list(find_outliers(wells([100., 100., 10.]))["well"]) == ["A3"]
    assert list(find_outliers(wells([100., 100., 120.]))["well"]) == ["A3"]
    assert list(find_outliers(wells([1200.] * 4 + [300.]))["well"]) == ["A5"]
    # and it must not invent one
    assert find_outliers(wells([100., 100., 100.])).empty
    assert find_outliers(wells([100., 103., 98.])).empty
    assert find_outliers(wells([100., 100., 110.])).empty   # under the 15% bar
    assert find_outliers(wells([100., 100., 100.0001])).empty
    assert find_outliers(wells([100., 10.])).empty          # two cannot judge


def test_drift_says_what_its_percentage_is_a_percentage_of():
    import pandas as pd
    from anyplate.qc import check_all
    wells = _plate_with(8, 12, lambda r, c: 50000.0 * (1 - 0.20 * (c - 1) / 11))
    across = [c for c in check_all(wells)[0].checks
              if c.name == "Drift left to right"][0]
    # measured against the typical reading, as plate uniformity usually is
    assert abs(across.value + 22.2) < 0.3
    assert "of the typical reading" in across.message


def test_the_synergy_models_agree_with_their_own_equations():
    import numpy as np
    from anyplate.synergy import (bliss_reference, hill, hsa_reference,
                                  loewe_reference)
    assert hsa_reference(0.30, 0.45) == 0.45
    assert abs(bliss_reference(0.30, 0.45) - (0.30 + 0.45 - 0.30 * 0.45)) < 1e-12

    # Loewe: where dA/DA + dB/DB = 1, the pair reaches what either drug alone
    # reaches at its own full dose. 5/10 + 10/20 = 1, so the answer is 0.5.
    got = loewe_reference(np.array([5.0]), np.array([10.0]),
                          (1.0, 10.0, 1.0), (1.0, 20.0, 1.0))
    assert abs(float(got[0, 0]) - float(hill(10.0, 1.0, 10.0, 1.0))) < 1e-6


def test_dss_refuses_an_emax_that_is_really_a_percentage():
    from anyplate.synergy import SynergyError, drug_sensitivity_score
    good = drug_sensitivity_score(emax=0.90, ic50=1.0, slope=1.0,
                                  lowest_dose=0.01, highest_dose=100)
    assert 0.0 < good["dss1"] < 1.0
    try:
        drug_sensitivity_score(emax=90.0, ic50=1.0, slope=1.0,
                               lowest_dose=0.01, highest_dose=100)
    except SynergyError as trouble:
        assert "fraction" in str(trouble)
    else:
        raise AssertionError("emax of 90 returned a score instead of refusing")


def test_dss_matches_a_hand_calculation_at_the_ceiling():
    """A drug at 100% effect across the whole range: DSS1 = 1 by hand.

    AUC is 100 per cent over 4 log units = 400. The threshold removes
    10 x 4 = 40. The normaliser is (100 - 10) x 4 = 360. So 360 / 360.
    """
    from anyplate.synergy import drug_sensitivity_score
    got = drug_sensitivity_score(emax=1.0, ic50=0.001, slope=1.0,
                                 lowest_dose=0.01, highest_dose=100)
    assert 0.98 < got["dss1"] <= 1.0
    assert drug_sensitivity_score(emax=0.0, ic50=10.0, slope=1.0,
                                  lowest_dose=0.01,
                                  highest_dose=100)["dss1"] == 0.0


def test_transfer_volumes_are_the_arithmetic_done_by_hand(tmp_path):
    """From a 10 mM stock into 50 uL: 10 uM needs 50 nL, 1 uM needs 5 nL."""
    from anyplate.transfer import (plan_transfers, read_destination_design,
                                   read_source_plate)
    (tmp_path / "src.csv").write_text(
        "Source Plate,Well,Compound,Stock conc,Volume\n"
        "Source01,A1,Compound A,10 mM,60 ul\n")
    rows = ["Destination Plate,Well,Compound,Final conc,Final volume"]
    for i, dose in enumerate([10, 5, 1]):
        rows.append(f"Dest01,B{i + 2},Compound A,{dose} uM,50 ul")
    (tmp_path / "dst.csv").write_text("\n".join(rows) + "\n")

    planned = plan_transfers(read_source_plate(tmp_path / "src.csv"),
                             read_destination_design(tmp_path / "dst.csv"))
    got = dict(zip(planned.transfers["Destination Well"],
                   planned.transfers["Transfer Volume"]))
    assert got == {"B2": 50.0, "B3": 25.0, "B4": 5.0}
    # and every volume is a whole number of 2.5 nL droplets
    for volume in got.values():
        assert abs(volume / 2.5 - round(volume / 2.5)) < 1e-9


def test_a_dose_below_one_droplet_is_reported_not_dropped(tmp_path):
    """The worst outcome is a well that silently receives nothing."""
    from anyplate.transfer import (plan_transfers, read_destination_design,
                                   read_source_plate)
    (tmp_path / "src.csv").write_text(
        "Source Plate,Well,Compound,Stock conc,Volume\n"
        "Source01,A1,Compound A,10 mM,60 ul\n")
    (tmp_path / "dst.csv").write_text(
        "Destination Plate,Well,Compound,Final conc,Final volume\n"
        "Dest01,B2,Compound A,10 uM,50 ul\n"
        "Dest01,B3,Compound A,0.1 uM,50 ul\n")

    planned = plan_transfers(read_source_plate(tmp_path / "src.csv"),
                             read_destination_design(tmp_path / "dst.csv"))
    assert len(planned.transfers) == 1          # B3 cannot be dispensed
    trouble = " ".join(planned.problems)
    assert "B3" in trouble                      # and it is named
    # one 2.5 nL droplet of 10 mM into 50 uL is 0.5 uM, and it says so
    assert "0.5 uM" in trouble
    assert "1 in 5" in trouble                  # the dilution that would fix it
