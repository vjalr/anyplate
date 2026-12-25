# anyplate

**Read any plate reader file. Check it, fit curves, get a report. All on your own computer.**

Every plate reader exports something different, and usually something awkward:
twenty lines of machine settings on top, a grid in the middle, European decimal
commas, two plates in one file, or a long list of wells. So the first hour of
every analysis is spent reshaping data in Excel before any real tool will touch it.

anyplate starts one step earlier than the other tools: give it whatever the
instrument produced and it works out the shape for itself.

```bash
pip install git+https://github.com/vjalr/anyplate
anyplate app
```

That opens a page in your browser. Drag the file the instrument gave you onto
it, drag your plate map next to it, press Analyse. No command line beyond that
one line, and nothing leaves your computer: the page is served by the program
running on your own machine, and it stops when you close the terminal window.

If you prefer the terminal, `anyplate analyse` does the same thing, and
`anyplate demo` runs a worked example with no files of your own.

**If your shell says `command not found: anyplate`** the package installed
fine; pip just put the command in a folder your shell does not look in. Use
the module instead, which always works:

```bash
python3 -m pip install --upgrade "git+https://github.com/vjalr/anyplate"
python3 -m anyplate app
```

<p align="center">
  <img src="docs/dose_response.png" width="640" alt="Dose-response curves fitted from a 96-well plate">
</p>

## Status: in active development

anyplate is being built in the open, so it is worth being plain about where it
has got to. Everything in the first list is finished and covered by the test
suite; nothing in it is a plan.

**Working and tested today**

- Reading instrument exports: grid or long format, CSV, TSV, TXT and Excel,
  6 to 1536 wells, multiple plates per file, awkward encodings and separators
- Plate maps, with loose column naming and automatic control detection
- Quality checks: Z'-factor, control spread, edge effects, plate-wide drift,
  outlier wells
- Four-parameter logistic dose-response fitting, with IC50, confidence
  interval, Hill slope and R²
- Plate layout design from a written plan, laid out so the quality checks
  stay meaningful
- Transfer lists for acoustic dispensers, with droplet rounding worked out
  before you run the plate
- Two readouts in one analysis: anyplate works out which direction each one
  runs from the controls, and compares them to say whether a compound killed
  the cells or only stopped them growing
- A dose-response plot in the report you can click compounds in and out of,
  plus a separate figure per compound for publication
- A self-contained HTML report and tidy CSV output
- A browser page for people who do not use a terminal

**Recently added**

- An interactive synergy figure: switch between HSA, Bliss, Loewe and ZIP in
  one chart instead of reading four fixed pictures, with a model that could
  not be computed saying why rather than quietly disappearing
- A methods paragraph written from the run itself, with references, ready to
  edit into a paper
- Absolute IC50 alongside the fitted midpoint. A drug that never reaches 50%
  of control is reported as not reaching it, rather than having its midpoint
  quoted as though it were an IC50
- Projects: experiments saved as ordinary folders on your own computer, so the
  app remembers what you were doing. Design, plates, transfer lists, results
  and analysis all live in one place and come back when you open it again
- An app you can do the whole experiment in, from describing it in words to
  reading the result, without the terminal
- Describe an experiment in plain words and get the plate layout: it says what
  it understood and what it had to assume before building anything
- Excel output for plate layouts, transfer lists and every result table
- Combination matrices scored by HSA, Bliss, Loewe and ZIP, with a synergy
  heatmap per model and a plain reading of whether the models agree
- Drug sensitivity scores (DSS1, DSS2, DSS3) per compound
- Doses read out of plate-map labels, so a plate anyplate designed can be
  analysed by anyplate without editing the map by hand
- Two readouts in one analysis, told apart automatically
- A dose-response plot you can click compounds in and out of

**Not there, and not pretended otherwise**

- **No real instrument export has been through the parser yet.** It is tested
  against sixteen files reproducing how exports break, but those were written
  by us. A genuine file from an unfamiliar machine may well find something.
- No kinetics analysis, no hit calling, no imaging data
- No batch mode: one file per run
- No normalisation across plates in a screen, only within a plate

If you are deciding whether to use this on real work: the parts listed as
working are tested and the report records exactly what was done. The parts
listed as missing are missing.

## Designing the plate

Write the experiment as plain text:

```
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
```

```bash
anyplate design experiment_plan.txt --out design/ --source source_plate.csv
```

The outer ring of a plate evaporates faster than the rest, which shifts its
readings by 10 to 20 per cent over a few days and has nothing to do with what
was pipetted into it. So anyplate lays the design out inside the ring whenever
it fits, and tells you. Write `use the edge wells` if you would rather have
the room.

## Before you run it

```bash
anyplate check design/plate_map.csv
```

Says what is going to go wrong while the compounds are still in the freezer:

```
2 things to fix before running this plate.

  STOP  Controls: there are no positive control wells.
        Z' and normalisation both need them. Nothing downstream of the raw
        numbers will run.

  STOP  Compound B: the dose range spans only 27-fold (0.74 to 20 uM), which
        cannot define both ends of a curve.
        Widen it to at least 100-fold, or expect an IC50 with no confidence
        interval worth quoting.

  WARN  Controls: every negative control sits in the same column.
        If the plate drifts across that direction the drift lands entirely on
        the controls, and the normalisation carries it into every sample.
```

It checks the things that ruin a plate quietly:

- a dose range too narrow, or too few points, for a four-parameter curve to
  have two defined ends
- a combination matrix missing the single-agent arms that Bliss, Loewe, HSA
  and ZIP all need, so the synergy matrix would come back empty
- too few control wells for a Z' to mean anything, or controls lined up along
  one row or column where plate drift lands entirely on them
- sample wells on the outer ring when there is room inside
- how small a difference the replicates can actually resolve
- how much solvent the top dose implies, given your stock strength

It exits non-zero when something needs fixing, so it can sit in a script that
refuses to go on.

Out comes the destination design that the transfer list reads, and a plate map
to print and keep on the bench.

A plate map may carry the dose in the label, like `Compound A 40uM` or
`Compound A 40uM + Compound B 20uM`. Those are split into compound and dose
automatically, so the map you print is the map you analyse. A label with no
concentration unit, like `Patient 12`, is never touched.

### Combination synergy

Wells labelled `A 10uM + B 5uM`, with each drug's own dose series on the same
plate, are scored automatically:

```
anyplate analyse readings.csv --layout plate_map.csv --out results/
```

```
Combination synergy:
  Compound A + Compound B: HSA +26.8  Bliss +17.2  Loewe +21.2  ZIP +17.2
    every model agrees this is a real interaction.
```

Scores are points of effect: positive is synergy, negative is antagonism, and
roughly ±10 is the usual threshold for calling it anything at all. The models
are reported together on purpose, because they ask different questions and a
combination only one of them likes is a weak claim. `synergy.csv` has one row
per model and `synergy_matrices.csv` the score at every dose pair.

**It lays the plate out so the quality checks can work later.** A dose series
drawn straight down a column puts every repeat of a condition in the same
column. After the run, nothing can tell drift across the plate apart from the
dose series itself -- they are the same direction. The information needed to
rule out a systematic error was lost at design time, in a spreadsheet, weeks
earlier. anyplate places repeats across both rows and columns on purpose, and
tells you if it could not.

With `--source` it also checks, before anything is seeded, whether a dispenser
could deliver the doses at all:

```
! Compound A: 27 well(s) ask for less than one 2.5 nL droplet, so they would
  receive nothing at all. From a 10 mM stock into 25 uL, the lowest reachable
  concentration is 1 uM. To reach the bottom of this series you need an
  intermediate dilution of about 1 in 219.
```

That is a plate saved, found while it is still a text file.

## Planning the plate

Before the readings exist, anyplate can turn a plate design into a transfer
list for an acoustic dispenser:

```bash
anyplate transfer --source source_plate.csv --destination destination_design.csv \
                  --out transfer_list.csv
```

The source plate says what is in each well and how strong. The destination
design says what each well should end up containing -- a combination is just
two rows sharing a destination well. Out comes the list of transfers, and a
second file saying what each well will **actually** receive.

That second file is the point. These dispensers move liquid in fixed droplets,
2.5 nL on the common machines, so they cannot deliver an arbitrary volume.
Write the list by hand in a spreadsheet and it will happily say 0.75 nL; the
machine rounds that to one droplet and the well gets a third more compound
than the protocol records. Nothing warns you.

anyplate works out the rounding before you run anything and tells you:

- which requested concentrations no whole number of droplets can reach, and
  what the well will get instead
- which doses fall below a single droplet and would receive nothing at all --
  with the intermediate dilution that would fix it
- which source wells are asked for more than they hold above their dead volume
- which destination wells end up over the solvent limit for cells

It can also add vehicle backfill so every well carries the same solvent load.
Droplet size, dead volume and assay volume are all settings, so it is not tied
to one machine.

## What it does

```bash
anyplate app                                  # drag files onto a page, or
anyplate analyse raw_from_the_machine.csv --layout my_plate_map.csv --out results/
```

1. **Reads the file.** Grid or list, CSV, TSV, TXT or Excel, one plate or many,
   96 / 384 / 1536 wells. No reformatting, no template to fill in.
2. **Attaches your plate map.** Written as a grid of labels, or as a table with
   a `well` column (a liquid handler transfer list works as it is). Control wells are
   recognised from the words people actually use: DMSO, vehicle, untreated.
3. **Checks the plate.** Z'-factor, control spread, edge effects, drift across
   the plate, outlier wells, each with a plain-English verdict rather than a
   number you have to interpret. Where a check cannot be made honestly -- drift
   cannot be told apart from your dose series on some layouts -- it says so
   instead of reporting a pass.
4. **Fits dose-response curves.** IC50 with a confidence interval, Hill slope
   and R², using the same four-parameter logistic as GraphPad Prism and the R
   `drc` package, so you can check the answer against either. Where a curve
   never levelled off, the bottom cannot be measured; anyplate refits assuming
   the drug reaches full kill, reports that IC50, and says so in the result
   along with the unconstrained number. It does this only for curves that
   failed -- the same assumption applied to a curve that settled drags its
   IC50 down by a fifth while R² barely moves, so the data cannot warn you.
5. **Writes one report.** A single HTML file with the pictures inside it, plus
   tidy CSVs. It records every setting used, so the analysis can be repeated
   six months later.

## It catches things you would otherwise miss

The demo plate has a bad well hidden in it — D5, the dark square:

<p align="center">
  <img src="docs/plate.png" width="520" alt="Plate heatmap with one obviously bad well">
</p>

anyplate flags it, and that matters more than it sounds. That single well shifts
the Doxorubicin IC50 from **4.6 to 5.4 µM** and drops the fit quality from
R² 0.98 to 0.84. The report tells you, instead of letting a quietly wrong number
reach a figure:

<p align="center">
  <img src="docs/report.png" width="700" alt="The HTML report, showing quality checks and fitted curves">
</p>

Flagged wells are **not** dropped automatically — silently discarding data is
how bad papers happen. Run `--exclude-outliers` when you have decided to
exclude them, and the report records that you did.

The example data is **computer-generated**: a formula plus random noise, built
from IC50 values chosen in advance so the answer is knowable. No real
experiment is involved, and the three drugs are textbook reference compounds.

## Offline, and you can check that it is

anyplate reads files from your disk and writes files to your disk. There is no
account, no upload and no telemetry. Turn your wifi off and it behaves exactly
the same — one of the tests fails if any part of the library so much as opens
a socket.

This matters because unpublished results and patient-derived samples should not
be pasted into a cloud service, and many universities now say so in writing.

## Use it from Python

```python
import anyplate as ap

plate  = ap.read_plate("whatever_the_machine_gave_me.csv")
wells  = ap.apply_layout(plate.data, ap.read_layout("plate_map.csv"))

for report in ap.check_all(wells):
    print(report.plate, report.verdict)

wells = ap.normalise(wells)                 # % of the untreated control
print(ap.fit_dose_response(wells))          # IC50, Hill slope, R²
```

`plate.data` is a tidy table — `plate | well | row | col | readout | value` —
so if you only want the parsing, take that and do the rest yourself.

## How it compares

| | anyplate | GraphPad Prism | Thunor | AutoPlate | SynergyFinder |
|---|---|---|---|---|---|
| Reads raw instrument files as they come | **yes** | no, paste it in | specific formats | specific columns | no, reformat first |
| Runs offline on a laptop | yes | yes | self-hosted server | R / Shiny | web app |
| Automatic quality checks | **yes** | no | some | yes | outlier detection |
| Dose-response curves | yes | yes | yes | yes | yes |
| Drug combination synergy | yes, 4 models | no | no | no | **yes, the best** |
| Cost | free, MIT | ~$260/year | free | free | free |

anyplate is not trying to beat those tools at statistics — they are published,
peer-reviewed and good. It does the unglamorous part none of them do, and then
hands over clean data.

SynergyFinder is still the more thorough synergy tool and is worth using when
you can. anyplate scores combinations so that a plate can be read end to end
without leaving the machine it was measured on, which matters when the data
cannot be uploaded anywhere. The four models are implemented from the original
papers, and the test suite checks them against surfaces whose answer is known:
a Bliss-additive matrix scores zero on Bliss, a Loewe-additive one scores zero
on Loewe. If anyplate and SynergyFinder disagree on your data, trust
SynergyFinder and please open an issue.

## Install

```bash
pip install git+https://github.com/vjalr/anyplate
```

Not on PyPI yet, so install it from here for now.

Python 3.10 or newer. Needs pandas, numpy, scipy, matplotlib and openpyxl —
nothing exotic, no GPU, no AI model, about 150 MB of dependencies.

## If your file does not read

Open an issue with an example file (anonymised if you need to) and the
instrument it came from. The parser is the point of this project, so a format
it cannot read is a bug worth fixing.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

40 tests, including one that builds a plate from known IC50 values and checks
the fit recovers them.

## Licence

MIT. Free for any use, including commercial. If it helps your work, a mention
in the methods section is appreciated but not required.
