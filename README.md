# Hardware-Aware Pareto Dashboard

**Portfolio page:** https://jkhlim125.github.io/project-tool.html

A Pareto dashboard for hardware-aware model choice on HW-NAS-Bench, my UROP1100 runs and your own CSV. It removes every candidate that breaks a hard budget (accuracy, latency, resources), then shows which of the rest no other candidate beats on two chosen objectives (the Pareto front), and why a given candidate is or is not on it. It runs as a browser dashboard and as a tested Python engine that the dashboard is checked against.

**Links:** [Dashboard](https://jkhlim125.github.io/Hardware-Aware-Pareto-Dashboard/) · [Data preparation](data_prep/README.md)

![Dashboard on HW-NAS-Bench](docs/screenshots/dash-hwnas.jpg)

*HW-NAS-Bench, Edge GPU budget, one cell selected. The accuracy cut shown as 86.2% (86.22% exactly) leaves 12,849 cells and 18 on the Edge GPU front; only 4 of those 18 are also on the Raspberry Pi 4 front.*

## Highlights

- Filters and compares 15,625 network cells on six devices from public benchmark data, plus 38 of my UROP1100 training runs or any CSV loaded in the browser.
- Of the 12 cells on the FPGA latency–accuracy front, only 1 is also on the Edge GPU front, which repeats the HW-NAS-Bench finding that the best design depends on the device.
- The browser's Pareto sets are identical to the Python engine's in seven check cases, up to all 15,284 connected cells.
- The Python engine has 44 tests, run in CI.

## Credit

- Personal project. I designed the tool, chose and prepared the data, and set up the checks between the browser and the Python engine.
- External data: [HW-NAS-Bench](https://github.com/RICE-EIC/HW-NAS-Bench) (Li et al., ICLR 2021, MIT) for latency and energy; NAS-Bench-201 (Dong and Yang, ICLR 2020) CIFAR-10 accuracy from the [NASLib](https://github.com/automl/NASLib) copy. The device comparison repeats their finding; it is not a new result.

## Result

| Example (HW-NAS-Bench, CIFAR-10) | Cells left | On the front |
|---|---|---|
| Accuracy ≥ 90.0%, Edge GPU latency | 8,677 | 15 |
| No accuracy cut, FPGA latency | 15,284 | 12 |
| No accuracy cut, Edge GPU latency | 15,284 | 18 (1 shared with FPGA) |
| UROP1100 runs, slice reduction vs accuracy | 38 | 17 |

*In the first example, cell #8008 meets the budget but 35 eligible cells beat it without being worse on either metric. FPGA values are the HW-NAS-Bench authors' estimates.*

## Method

![System: data, preparation, Python engine and browser dashboard, check](figures/system.svg)

*Solid boxes were built for this project; dashed ones are external.*

- **Data:** `data_prep/build_site_data.py` merges the benchmark files and the UROP logs into one row per candidate and writes the dashboard's data files ([details](data_prep/README.md)). Edge GPU, Raspberry Pi 4, Edge TPU and Pixel 3 values were measured by the HW-NAS-Bench authors; ASIC (Eyeriss) and FPGA (ZC706) values are their estimates.
- **Engine:** reads CSV tables, JSON experiment logs and RTL simulation CSVs into one schema (`parsers.py`), filters by constraints while keeping the reason each candidate failed, and finds the Pareto front over any objectives, flagging missing values and keeping ties (`analysis_engine.py`). `recommendation.py` adds recommendation modes and a weight sweep, available only in the Streamlit app.
- **Dashboard:** the same filter and Pareto steps in JavaScript (`docs/`), with device and budget controls, the candidates that dominate a selected one, and the view kept in the address bar. A loaded CSV stays in the browser.
- **Check:** `data_prep/parity_check.py` runs the dashboard's Pareto function and `analysis_engine.compute_pareto_frontier` on the same inputs (random, constrained, missing-value and tie-heavy subsets, all 15,284 connected cells, the UROP runs) and requires identical sets.

## Screenshots

**UROP1100 sweep.** 38 completed runs, 17 on the slice-reduction / accuracy front.

![Dashboard on the UROP1100 sweep](docs/screenshots/dash-urop.jpg)

A loaded CSV: [screenshot](docs/screenshots/dash-csv-result.jpg). Streamlit app on the bundled sample data: `results/`.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py

# tests
pip install -r requirements-dev.txt
python -m pytest

# browser vs Python engine (needs node and the site repository)
python data_prep/parity_check.py <path to jkhlim125.github.io>
```

The dashboard is static: open `docs/index.html`, or serve `docs/` with any web server (needed for the "Try the example file" button).

## Layout

```text
docs/                   browser dashboard (GitHub Pages): dashboard.js, data/, examples/, screenshots/
data_prep/              build dashboard data, browser/Python parity check, copy to the portfolio site
analysis_engine.py      constraints, Pareto, scoring, weight sweep
recommendation.py       recommendation modes and explanations
parsers.py              input detection and normalisation
app.py                  Streamlit front end (local)
figures/                system diagram and the script that draws it
sample_data/            synthetic sample inputs
tests/                  pytest
results/                Streamlit app screenshots
.github/workflows/      CI running pytest
```

## Limits

- Hardware values are HW-NAS-Bench's: measured on four devices, estimated for ASIC and FPGA. None were measured here.
- CIFAR-10 accuracy appears to be one training run per cell, within about 0.1 percentage points of the paper's multi-seed means.
- Edge TPU latency is missing for 4,699 cells; the 341 cells with no path to the output score 10% and are hidden by default.
- UROP slice and pin reductions come from the training script's packing model, not FPGA synthesis.
- `sample_data/` is synthetic and only exercises the pipeline. The tool has not been used for a real design decision.
