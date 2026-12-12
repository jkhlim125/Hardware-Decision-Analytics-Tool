# Hardware Decision Analytics Tool

**Dashboard:** https://jkhlim125.github.io/Hardware-Decision-Analytics-Tool/

A constraint-first tool for choosing between hardware design candidates. It removes every candidate that breaks a hard budget (accuracy, latency, resources), then shows which of the remaining candidates no other candidate beats on two chosen objectives (the Pareto front), and why a given candidate is or is not on it.

The repository has two parts:

- a **browser dashboard** (`docs/`) that runs the constraint and Pareto steps on public benchmark data, on my UROP1100 runs, or on a CSV you load;
- a **Python engine** (`analysis_engine.py`, `recommendation.py`, `parsers.py`) with tests, which the dashboard is checked against, plus a Streamlit front end (`app.py`) for local use.

## Dashboard

Three datasets:

- **NAS-Bench-201 × HW-NAS-Bench:** 15,625 network cells on CIFAR-10 with latency and energy on six devices from [HW-NAS-Bench](https://github.com/RICE-EIC/HW-NAS-Bench) (MIT), and CIFAR-10 test accuracy from the [NASLib](https://github.com/automl/NASLib) copy of NAS-Bench-201. Edge GPU, Raspberry Pi 4, Edge TPU and Pixel 3 values were measured by the HW-NAS-Bench authors; ASIC (Eyeriss) and FPGA (ZC706) values are their estimates. 341 cells have no path to the output and are hidden by default; Edge TPU latency is missing for 4,699 cells.
- **UROP1100 LUT sweep:** 38 completed runs over packing ratio and pruning sparsity. Slice and pin reductions come from the training script's packing model, not FPGA synthesis.
- **Your CSV:** pick the numeric columns and whether higher or lower is better; the file is read in the browser and nothing is uploaded or stored. Example: `docs/examples/sample_tradeoff.csv`.

For each dataset the dashboard shows constraint sliders, the Pareto front on the chosen axes, the candidates that dominate a selected one, and how the front on one metric sits on another (for HW-NAS-Bench: whether the best cells on one device are also the best on another). The address bar keeps the view, so a link reproduces it.

Example from the HW-NAS-Bench data: of the 12 cells on the FPGA latency–accuracy front, only 1 is also on the Edge GPU front. This repeats the HW-NAS-Bench finding that the best design depends on the device; FPGA values are estimates.

**Checks.** `data_prep/parity_check.py` runs the dashboard's Pareto function and `analysis_engine.compute_pareto_frontier` on the same inputs (random, constrained, missing-value and tie-heavy subsets, all 15,284 connected cells, and the UROP runs) and requires identical sets. Rebuilding the data from the original files is described in `data_prep/README.md`.

References: Li et al., *HW-NAS-Bench: Hardware-Aware Neural Architecture Search Benchmark*, ICLR 2021. Dong and Yang, *NAS-Bench-201: Extending the Scope of Reproducible Neural Architecture Search*, ICLR 2020.

## Screenshots

Browser dashboard (https://jkhlim125.github.io/Hardware-Decision-Analytics-Tool/).

**HW-NAS-Bench, Edge GPU budget, one cell selected.** Accuracy ≥ 86.2% leaves 12,849 cells and 18 on the Edge GPU front; only 4 of those 18 are also on the Raspberry Pi 4 front.

![Dashboard on HW-NAS-Bench](docs/screenshots/dash-hwnas.jpg)

**UROP1100 sweep.** 38 completed runs, 17 on the slice-reduction / accuracy front.

![Dashboard on the UROP1100 sweep](docs/screenshots/dash-urop.jpg)

**Your CSV.** The bundled sample file loaded in the browser.

![Dashboard with an uploaded CSV](docs/screenshots/dash-csv-result.jpg)

Screenshots of the local Streamlit app (`streamlit run app.py`) on the bundled sample data are in `results/`.

## Python engine

The engine works on a table of candidates and runs in four steps:

1. **Read and normalise** CSV trade-off tables, JSON experiment logs and RTL simulation CSVs into one candidate schema (`parsers.py`). `pack_ratio` (a run setting, 0 = no packing) and `packing_efficiency` (successful packs / attempted packs) are separate columns.
2. **Filter by constraints**, keeping the reason each rejected candidate failed.
3. **Find the Pareto front** over any set of objectives. Candidates missing an objective value are left out of the front and flagged; ties are kept; ordering is deterministic.
4. **Recommend** a feasible candidate by accuracy, latency, efficiency or a weighted balance, with a written trade-off, and sweep one weight to show where the recommendation changes (`recommendation.py`, `analysis_engine.py`).

The recommendation modes and the weight sweep are available only in the Streamlit app, not in the dashboard.

Tests (`tests/`, 44 cases, run in CI) cover missing values in the Pareto step, ties, baseline detection, empty feasible sets, the balanced weights and an app smoke test. The bundled `sample_data/` is synthetic and only exercises the pipeline. Screenshots of the Streamlit app on that data are in `results/`.

## Project Structure

```text
docs/                   # browser dashboard (GitHub Pages): dashboard.js, data/, examples/, screenshots/
data_prep/              # build dashboard data, browser/Python parity check, copy to the portfolio site
analysis_engine.py      # constraints, Pareto, scoring, weight sweep
recommendation.py       # recommendation modes and explanations
parsers.py              # input detection and normalisation
app.py                  # Streamlit front end (local)
sample_data/            # synthetic sample inputs
tests/                  # pytest
results/                # Streamlit app screenshots
.github/workflows/      # CI running pytest
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py

# tests
pip install -r requirements-dev.txt
python -m pytest
```

The dashboard is static: open `docs/index.html`, or serve `docs/` with any web server (needed for the "Try the example file" button).
