"""The command line, for people who do not want to write Python.

    anyplate demo                      try it with example files
    anyplate read FILE                 show what anyplate found in a file
    anyplate analyse FILE --layout MAP  the whole thing, into a report
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import pandas as pd

from . import __version__
from .fit import compare_readouts, fit_dose_response, normalise
from .synergy import score_all, sensitivity_table
from .layout import apply_layout, read_layout
from .qc import check_all
from .read import PlateReadError, read_plate
from .design import (build_design, check_doses_are_reachable, read_plan,
                     write_destination_design, write_plate_map)
from .report import write_report
from .transfer import (plan_transfers, read_destination_design,
                        read_source_plate)

TICK, CROSS = "✓", "✗"


def _say(text: str = "") -> None:
    print(text, flush=True)


def _describe(plate) -> None:
    _say(f"{TICK} Read {plate.source.name}")
    _say(f"  Shape      {plate.layout} "
         f"({'a grid like the plate' if plate.layout == 'grid' else 'one row per well'})")
    _say(f"  Plates     {len(plate.plates)}: {', '.join(plate.plates[:4])}"
         + (" ..." if len(plate.plates) > 4 else ""))
    _say(f"  Wells      {len(plate.data)}"
         + (f" ({plate.plate_size}-well plate)" if plate.plate_size else ""))
    values = plate.data["value"].dropna()
    if len(values):
        _say(f"  Readings   {values.min():,.0f} to {values.max():,.0f}")
    for note in plate.notes:
        _say(f"  Note       {note}")


def command_read(args) -> int:
    plate = read_plate(args.file)
    _describe(plate)
    _say()
    _say(plate.data.head(12).to_string(index=False))
    if len(plate.data) > 12:
        _say(f"... and {len(plate.data) - 12} more wells")
    return 0


def command_analyse(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = args.file if isinstance(args.file, list) else [args.file]
    names = [n.strip() for n in args.names.split(",")] if args.names else []
    if names and len(names) != len(files):
        _say(f"  {len(names)} name(s) given for {len(files)} file(s); using the "
             "file names instead.")
        names = []

    pieces, plate = [], None
    for index, path in enumerate(files):
        one = read_plate(path, plate_size=args.plate_size)
        plate = plate or one
        part = one.data.copy()
        if len(files) > 1:
            part["readout"] = names[index] if names else Path(path).stem
        pieces.append(part)
        if len(files) > 1:
            _say(f"{TICK} {Path(path).name}: {len(part)} wells "
                 f"as '{part['readout'].iloc[0]}'")
    _describe(plate)
    wells = pd.concat(pieces, ignore_index=True) if len(pieces) > 1 else pieces[0]

    if len(files) > 1:
        shared = wells.groupby("readout")["well"].apply(set)
        common = set.intersection(*shared) if len(shared) > 1 else set()
        if not common:
            _say("  ! The readouts share no wells. Check they are the same plate.")
        elif any(len(wells_for) != len(common) for wells_for in shared):
            _say(f"  ! The readouts do not cover the same wells; {len(common)} "
                 "well(s) are in all of them.")

    if args.layout:
        layout = read_layout(args.layout)
        wells = apply_layout(wells, layout)
        described = [c for c in layout.columns if c != "well"]
        _say(f"{TICK} Read the plate map ({', '.join(described)})")
    else:
        _say("  No plate map given, so only the quality checks can run.")
        _say("  Add --layout to get normalisation and dose-response curves.")

    _say()
    checks = check_all(wells)
    for report in checks:
        mark = {"pass": TICK, "warn": "!", "fail": CROSS}[report.verdict]
        _say(f"{mark} {report.plate}: {report.verdict.upper()}")
        for check in report.checks:
            if check.verdict != "pass" or args.verbose:
                _say(f"    [{check.symbol}] {check.name}: {check.message}")

    fits = None
    if args.layout and "dose" in wells.columns and not args.no_fit:
        wells = normalise(wells)
        for note in wells.attrs.get("normalisation_notes", []):
            _say(f"  Note: {note}")
        try:
            fits = fit_dose_response(wells, exclude_outliers=args.exclude_outliers)
            _say()
            if len(fits):
                shown = fits[["condition", "n_points", "ic50", "ic50_low",
                              "ic50_high", "hill", "r_squared"]].copy()
                _say(shown.to_string(index=False))
                for _, row in fits.iterrows():
                    if row["note"]:
                        _say(f"  ! {row['condition']}: {row['note']}")
        except ValueError as error:
            _say(f"  Could not fit curves: {error}")

    if fits is not None and len(fits) and (args.only or args.exclude):
        before = fits["condition"].nunique()
        if args.only:
            keep = {name.strip().lower() for name in args.only.split(",")}
            fits = fits[fits["condition"].astype(str).str.lower().isin(keep)]
        if args.exclude:
            drop = {name.strip().lower() for name in args.exclude.split(",")}
            fits = fits[~fits["condition"].astype(str).str.lower().isin(drop)]
        _say(f"{TICK} Curves limited to {fits['condition'].nunique()} of "
             f"{before} condition(s); the checks still cover the whole plate")

    settings = {
        "anyplate version": __version__,
        "data file": ", ".join(Path(f).name for f in files),
        "file read as": plate.layout,
        "plate map": str(Path(args.layout).resolve()) if args.layout else "none",
        "plate size": plate.plate_size or "not recognised",
        "normalised": "yes, to each plate's own controls" if fits is not None else "no",
        "curve model": "four-parameter logistic",
        "flagged wells excluded from fit": "yes" if args.exclude_outliers else "no",
        "run on": "this computer, offline",
    }

    wells.to_csv(out / "wells.csv", index=False)
    pd.concat([report.as_table() for report in checks]).to_csv(
        out / "quality_checks.csv", index=False)
    if fits is not None and len(fits):
        fits.to_csv(out / "dose_response.csv", index=False)

    # One picture per compound, for a figure that needs just the one.
    if fits is not None and len(fits) and "dose" in wells.columns:
        from .report import dose_response_plot
        curves = out / "curves"
        curves.mkdir(exist_ok=True)
        import matplotlib.pyplot as plt
        made = 0
        for condition in sorted(fits["condition"].astype(str).unique()):
            one_wells = wells[wells["condition"].astype(str) == condition]
            one_fits = fits[fits["condition"].astype(str) == condition]
            if not len(one_wells) or not len(one_fits):
                continue
            figure = dose_response_plot(one_wells, one_fits)
            safe = "".join(c if (c.isalnum() or c in " _-") else "_"
                           for c in condition).strip() or "condition"
            figure.savefig(curves / f"{safe}.png", dpi=200, bbox_inches="tight")
            plt.close(figure)
            made += 1
        if made:
            _say(f"{TICK} {made} single-compound figure(s) in {curves}/")

    synergies = []
    sensitivity = pd.DataFrame()
    if fits is not None and "effect_percent" in wells.columns:
        synergies = score_all(wells)
        if synergies:
            pd.concat([r.summary() for r in synergies]).to_csv(
                out / "synergy.csv", index=False)
            frames = []
            for result in synergies:
                for model in result.delta:
                    table = result.matrix_table(model).reset_index()
                    table.insert(0, "model", model)
                    table.insert(0, "combination", result.label)
                    frames.append(table)
            pd.concat(frames).to_csv(out / "synergy_matrices.csv", index=False)
            _say()
            _say(f"{TICK} Combination synergy:")
            for result in synergies:
                scores = "  ".join(
                    f"{m} {result.score[m]:+.1f}" for m in result.score
                    if result.score[m] == result.score[m])
                _say(f"    {result.label}: {scores}")
                agree = [m for m in result.score
                         if result.score[m] == result.score[m]
                         and abs(result.score[m]) >= 10]
                if len(agree) == len([m for m in result.score
                                      if result.score[m] == result.score[m]]):
                    _say("      every model agrees this is a real interaction.")
                elif not agree:
                    _say("      no model calls this an interaction.")
                else:
                    _say(f"      only {', '.join(agree)} call(s) it an "
                         "interaction, so the claim is weak.")
                for note in result.notes:
                    _say(f"      ! {note}")

        sensitivity = sensitivity_table(wells)
        if len(sensitivity):
            sensitivity.to_csv(out / "sensitivity_dss.csv", index=False)

    comparison = pd.DataFrame()
    if fits is not None and "readout" in wells.columns and wells["readout"].nunique() > 1:
        comparison = compare_readouts(wells)
        if len(comparison):
            comparison.to_csv(out / "survival_vs_death.csv", index=False)
            _say()
            _say(f"{TICK} Comparing the readouts:")
            for _, row in comparison.iterrows():
                _say(f"    {row['condition']}: {row['reading']}")
    report_path = write_report(out / "report.html",
                               wells=wells, source=", ".join(Path(f).name for f in files),
                               checks=checks, fits=fits, settings=settings,
                               synergies=synergies)

    _say()
    _say(f"{TICK} Written to {out}/")
    _say(f"    report.html         open this one")
    _say(f"    wells.csv           every well, tidy")
    _say(f"    quality_checks.csv  the checks above")
    if fits is not None and len(fits):
        _say(f"    dose_response.csv   IC50 values")
    if synergies:
        _say(f"    synergy.csv         one score per model")
        _say(f"    synergy_matrices.csv  the score at every dose pair")
    if len(sensitivity):
        _say(f"    sensitivity_dss.csv  DSS per compound")
    return 0 if all(r.verdict != "fail" for r in checks) else 2


def command_demo(args) -> int:
    from .demo import truth, write_examples

    folder = Path(args.out)
    examples = folder / "examples"
    _say("Making example files that look like real instrument exports...")
    for path in write_examples(examples):
        _say(f"  {path}")
    _say()
    _say("Reading each of them, to show that the shape does not matter:")
    for name in ("grid_with_preamble.csv", "tabs_two_plates.txt", "long_format.csv",
                 "plate.xlsx"):
        plate = read_plate(examples / name)
        _say(f"  {TICK} {name:24s} {len(plate.data):4d} wells, "
             f"{len(plate.plates)} plate(s), read as {plate.layout}")
    _say()
    _say("Now the full analysis of the first one:")
    _say()

    arguments = argparse.Namespace(
        file=str(examples / "grid_with_preamble.csv"),
        layout=str(examples / "layout_table.csv"),
        out=str(folder / "results"), plate_size=None, no_fit=False,
        exclude_outliers=args.exclude_outliers, verbose=args.verbose, names=None,
        only=None, exclude=None)
    code = command_analyse(arguments)

    _say()
    _say("The demo data was built from these IC50 values, so you can check the answer:")
    _say(truth().to_string(index=False))
    if not args.exclude_outliers:
        _say()
        _say("One well in the demo has a bubble in it. The quality check finds it.")
        _say("Run `anyplate demo --exclude-outliers` to see what the curve looks")
        _say("like without it.")
    return code


def command_check(args) -> int:
    """Check a plate design before anybody pipettes into it."""
    from .preflight import preflight

    wells = read_layout(args.plate_map)
    found = preflight(wells, stock_mm=args.stock)

    print(f"\n{found.verdict}\n")
    marks = {"stop": "STOP", "warn": "WARN", "note": "note"}
    for item in found.ordered:
        print(f"  {marks.get(item.severity, '    '):>4}  {item.about}: "
              f"{item.says}")
        if item.instead:
            for line in textwrap.wrap(item.instead, 68):
                print(f"        {line}")
        print()

    if args.out:
        found.table().to_csv(args.out, index=False)
        print(f"Written to {args.out}")

    # A plate with something to fix is worth a non-zero exit, so this can sit
    # in a script that refuses to go on.
    return 1 if found.worst == "stop" else 0


def command_design(args: argparse.Namespace) -> int:
    """Turn a written plan into a plate layout."""
    design = build_design(read_plan(args.plan))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not len(design.wells):
        for problem in design.problems:
            print(f"  ! {problem}")
        return 1

    design_path = write_destination_design(design, out / "destination_design.csv")
    map_path = write_plate_map(design, out / "plate_map.csv")
    print(f"{design.used} of {design.plan.plate} wells used")
    print(f"Design for the transfer list: {design_path}")
    print(f"Plate map to look at:         {map_path}")

    for note in design.notes:
        print(f"  - {note}")
    for problem in design.problems:
        print(f"  ! {problem}")

    if args.source:
        print("\nChecking the doses can actually be dispensed:")
        trouble = check_doses_are_reachable(design, args.source, droplet_nl=args.droplet)
        if trouble:
            for problem in trouble:
                print(f"  ! {problem}")
            return 1
        print("  Every dose in this design is reachable with whole droplets.")
    else:
        print("\n  - No source plate given, so nothing was checked against what "
              "a dispenser could actually deliver. Pass --source to check that too.")
    return 1 if design.problems else 0


def command_transfer(args: argparse.Namespace) -> int:
    """Turn a source plate and a destination design into a transfer list."""
    source = read_source_plate(args.source, stock_unit=args.stock_unit)
    destination = read_destination_design(
        args.destination, dose_unit=args.dose_unit, assay_volume=args.assay_volume)
    plan = plan_transfers(source, destination,
                          droplet_nl=args.droplet,
                          dead_volume_ul=args.dead_volume,
                          vehicle_compound=args.vehicle,
                          backfill=args.backfill)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plan.transfers.drop(columns=["Compound"], errors="ignore").to_csv(out, index=False)
    doses_path = out.with_name(out.stem + "_delivered.csv")
    plan.doses.to_csv(doses_path, index=False)

    print(f"{len(plan.transfers)} transfer(s) written to {out}")
    print(f"What each well will actually receive: {doses_path}")
    for key, value in plan.settings.items():
        print(f"  {key}: {value}")

    if plan.problems:
        print("\nRead these before you run the plate:")
        for problem in plan.problems:
            print(f"  ! {problem}")
    for note in plan.notes:
        print(f"  - {note}")
    if not plan.problems:
        print("\nEvery requested concentration is reachable with whole droplets.")
    return 1 if plan.problems else 0


def command_app(args: argparse.Namespace) -> int:
    """Open the drag-and-drop window."""
    from .web import serve
    serve(port=args.port, open_browser=not args.no_browser)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="anyplate",
        description="Read any plate reader file, check it and fit curves. Offline.")
    parser.add_argument("--version", action="version", version=f"anyplate {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    read = commands.add_parser("read", help="show what anyplate finds in a file")
    read.add_argument("file")
    read.set_defaults(run=command_read)

    analyse = commands.add_parser("analyse", help="the whole analysis, into a report")
    analyse.add_argument("file", nargs="+",
                         help="whatever the instrument exported. Give more than "
                              "one file to analyse several readouts together")
    analyse.add_argument("--names", default=None,
                         help="names for the readouts, comma separated, in the "
                              "order the files were given")
    analyse.add_argument("--layout", help="plate map: what was in each well")
    analyse.add_argument("--out", default="anyplate_results", help="where to write results")
    analyse.add_argument("--plate-size", type=int, default=None,
                         help="96, 384, 1536... normally worked out from the file")
    analyse.add_argument("--exclude-outliers", action="store_true",
                         help="leave flagged wells out of the curve fit")
    analyse.add_argument("--no-fit", action="store_true", help="checks only, no curves")
    analyse.add_argument("--only", default=None,
                         help="fit and plot only these conditions, comma separated")
    analyse.add_argument("--exclude", default=None,
                         help="leave these conditions out of the curves")
    analyse.add_argument("-v", "--verbose", action="store_true", help="show every check")
    analyse.set_defaults(run=command_analyse)

    app = commands.add_parser(
        "app", help="open a window and drag your files onto it")
    app.add_argument("--port", type=int, default=8765,
                     help="which port to use, if 8765 is busy")
    app.add_argument("--no-browser", action="store_true",
                     help="start it but do not open the browser")
    app.set_defaults(run=command_app)

    design = commands.add_parser(
        "design", help="turn a written experiment plan into a plate layout")
    design.add_argument("plan", help="the plan, as a text file")
    design.add_argument("--out", default="plate_design", help="where to write it")
    design.add_argument("--source", default=None,
                        help="source plate, to check the doses can be dispensed")
    design.add_argument("--droplet", type=float, default=2.5,
                        help="droplet volume of your dispenser in nL")
    design.set_defaults(run=command_design)

    check = commands.add_parser(
        "check", help="say what will go wrong with a plate before you run it")
    check.add_argument("plate_map", help="the plate map to check")
    check.add_argument("--stock", type=float, default=10.0,
                       help="compound stock strength in mM, for the solvent "
                            "check (default 10)")
    check.add_argument("--out", default=None,
                       help="also write the findings to a CSV")
    check.set_defaults(run=command_check)

    transfer = commands.add_parser(
        "transfer", help="make a dispenser transfer list from a plate design")
    transfer.add_argument("--source", required=True,
                          help="source plate: what is in each well and how strong")
    transfer.add_argument("--destination", required=True,
                          help="destination design: what each well should contain")
    transfer.add_argument("--out", default="transfer_list.csv",
                          help="where to write the list")
    transfer.add_argument("--droplet", type=float, default=2.5,
                          help="droplet volume of your dispenser in nL (default 2.5)")
    transfer.add_argument("--dead-volume", type=float, default=15.0,
                          help="unusable volume left in each source well, in uL")
    transfer.add_argument("--assay-volume", default="",
                          help="volume in each destination well, e.g. '25 ul'")
    transfer.add_argument("--stock-unit", default="",
                          help="unit for source concentrations if not in the file")
    transfer.add_argument("--dose-unit", default="",
                          help="unit for destination concentrations if not in the file")
    transfer.add_argument("--vehicle", default=None,
                          help="compound to use for backfill, e.g. DMSO")
    transfer.add_argument("--backfill", action="store_true",
                          help="add vehicle so every well carries the same solvent")
    transfer.set_defaults(run=command_transfer)

    demo = commands.add_parser("demo", help="try it with example files")
    demo.add_argument("--out", default="anyplate_demo", help="where to write the demo")
    demo.add_argument("--exclude-outliers", action="store_true")
    demo.add_argument("-v", "--verbose", action="store_true")
    demo.set_defaults(run=command_demo)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except PlateReadError as error:
        _say(f"{CROSS} {error}")
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
