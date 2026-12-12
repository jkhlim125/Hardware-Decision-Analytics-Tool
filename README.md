# Hardware Decision Analytics Tool

https://jkhlim125.github.io/Hardware-Decision-Analytics-Tool/

## Browser dashboard with real data

A static version of the constraint and Pareto logic runs on the portfolio site: https://jkhlim125.github.io/project-tool.html#dashboard

- **Data:** the 15,625 NAS-Bench-201 cells on CIFAR-10 with their hardware cost on six devices from [HW-NAS-Bench](https://github.com/RICE-EIC/HW-NAS-Bench) (MIT), and CIFAR-10 test accuracy from the [NASLib](https://github.com/automl/NASLib) copy of NAS-Bench-201. A second dataset holds 38 completed runs from my UROP1100 LUT-network sweep.
- **Measured vs estimated:** Edge GPU, Raspberry Pi 4, Edge TPU and Pixel 3 values are measurements by the HW-NAS-Bench authors; ASIC (Eyeriss) and FPGA (ZC706) values are their estimates. UROP slice and pin reductions come from the training script's packing model, not FPGA synthesis.
- **Same answers as Python:** `data_prep/parity_check.py` runs the browser's Pareto function and `analysis_engine.compute_pareto_frontier` on the same inputs (random, constrained, missing-value and tie-heavy subsets, and the UROP runs) and requires identical sets.
- **Rebuilding the data:** see `data_prep/README.md`.

The standalone dashboard page also loads your own CSV in the browser (the "Your CSV" tab): pick the numeric columns, say whether higher or lower is better, and it draws the same constraint sliders, Pareto front and dominance views. The file is read locally and nothing is uploaded. An example file is at `docs/examples/sample_tradeoff.csv`. The Streamlit app (`app.py`) remains for local use: `streamlit run app.py`.

References: Li et al., *HW-NAS-Bench: Hardware-Aware Neural Architecture Search Benchmark*, ICLR 2021. Dong and Yang, *NAS-Bench-201: Extending the Scope of Reproducible Neural Architecture Search*, ICLR 2020.

## Overview

This project is a **constraint-aware decision analytics system** for evaluating hardware design trade-offs.

Rather than acting as a generic dashboard, the tool is designed to reflect how real engineering decisions are made:

- Designs must satisfy **hard constraints** before comparison  
- Trade-offs must be evaluated across **multiple conflicting objectives**  
- Final decisions should be **explainable and robust to changing priorities**

The system transforms heterogeneous inputs (experiment logs, structured trade-off tables, and RTL-derived results) into a unified decision pipeline that produces:

- Feasible vs rejected design candidates (with explicit reasons)
- Pareto-optimal configurations
- Interpretable recommendations
- Sensitivity-aware decision boundaries

---

## Motivation

In hardware and systems design, selecting a configuration is not a simple optimization problem.

A design may:
- Achieve higher accuracy but violate latency constraints  
- Reduce resource usage but degrade performance  
- Perform differently depending on changing priorities  

Most tools either:
- Focus on visualization, or  
- Apply fixed scoring without explaining trade-offs  

This project addresses that gap by building a **constraint-first decision system** that prioritizes:

- Explicit feasibility filtering  
- Multi-objective trade-off analysis  
- Explainable recommendation logic  

---

## System Design

The application follows a structured decision pipeline:

1. **Data ingestion and normalization**
   - Supports CSV, JSON, and RTL-derived inputs
   - Converts all inputs into a unified candidate schema
   - `pack_ratio` (a run setting, 0 = no packing) and `packing_efficiency` (an outcome: successful packs / attempted packs) are separate columns

2. **Constraint filtering**
   - Applies hard engineering constraints (e.g., latency, accuracy)
   - Splits candidates into feasible and rejected sets
   - Tracks rejection reasons explicitly

3. **Pareto frontier analysis**
   - Identifies non-dominated configurations
   - Handles partial data without failure
   - Highlights trade-offs across objectives

4. **Recommendation layer**
   - Selects configurations based on decision modes:
     - Accuracy-focused
     - Latency-focused
     - Efficiency-focused
     - Balanced
   - Provides **explicit trade-off explanations**

5. **Sensitivity analysis**
   - Evaluates how decisions change with weight adjustments
   - Identifies **decision boundaries** between configurations

---

## Key Features

### Constraint-First Decision Flow

Unlike typical dashboards, this system enforces feasibility before optimization:

- Infeasible designs are removed early
- Each rejection is traceable to specific constraints

---

### Multi-Source Data Integration

The tool supports multiple input formats:

- Structured trade-off tables (`CSV`)
- Experiment logs (`JSON`)
- RTL simulation outputs (`CSV`)

All inputs are normalized into a unified representation, enabling consistent comparison.

---

### Robust Pareto Analysis

- Works with incomplete or partial data  
- Avoids failure when some metrics are missing  
- Marks Pareto-optimal candidates directly in the dataset  

---

### Explainable Recommendations

Each recommendation includes:

- Why the configuration was selected  
- What trade-offs were made  
- How it compares to alternative candidates  

This shifts the system from **result reporting → decision explanation**

---

### Sensitivity-Aware Decision Making

The system can:

- Sweep decision weights  
- Track configuration changes  
- Identify transition points where optimal choices shift  

This provides insight into **decision robustness**, not just static results.

---

## Example Workflow

1. Load candidate data (e.g., pruning experiments or RTL results)  
2. Apply constraints (e.g., latency ≤ 1500 cycles, accuracy ≥ 90%)  
3. Inspect feasible candidates and rejection reasons  
4. Analyze Pareto-optimal configurations  
5. Select a recommendation mode  
6. Evaluate sensitivity to changing priorities  

---

## Screenshots

Browser dashboard (https://jkhlim125.github.io/Hardware-Decision-Analytics-Tool/).

**HW-NAS-Bench, Edge GPU budget, one cell selected.** Accuracy ≥ 86.2% leaves 12,849 cells and 18 on the Edge GPU front; only 4 of those 18 are also on the Raspberry Pi 4 front.

![Dashboard on HW-NAS-Bench](docs/screenshots/dash-hwnas.jpg)

**UROP1100 sweep.** 38 completed runs, 17 on the slice-reduction / accuracy front.

![Dashboard on the UROP1100 sweep](docs/screenshots/dash-urop.jpg)

**Your CSV.** The bundled sample file loaded in the browser.

![Dashboard with an uploaded CSV](docs/screenshots/dash-csv-result.jpg)

Screenshots of the local Streamlit app (`streamlit run app.py`) on the bundled sample data are in `results/`.

> **Note on data.** The bundled `sample_data/` is synthetic and illustrative — it exercises the
> decision pipeline (feasibility → Pareto → recommendation → sensitivity), it is not a research
> result. Point the tool at your own experiment / RTL outputs for real analysis.

## Project Structure

```text
app.py                  # Streamlit UI (decision flow)
analysis_engine.py      # Constraints, Pareto, scoring
parsers.py              # Data ingestion and normalization
recommendation.py       # Recommendation logic + explanations
requirements.txt
sample_data/            # synthetic, illustrative
  ├── sample_tradeoff.csv
  ├── sample_experiments.json
  └── sample_rtl_results.csv
results/                # UI / output screenshots
tests/                  # pytest: Pareto with missing values, ties, baseline detection, empty feasible sets, app smoke test
data_prep/              # build dashboard data from HW-NAS-Bench, NAS-Bench-201 and UROP runs; browser/Python parity check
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
Technical Highlights
	•	Constraint-based filtering with explicit rejection tracking
	•	Generic Pareto frontier computation across arbitrary objectives
	•	Robust handling of missing or partial data
	•	Modular pipeline separating parsing, analysis, and recommendation
	•	Interactive UI designed for decision workflows rather than visualization

⸻

Takeaways

This project demonstrates how raw engineering data can be transformed into a structured decision-making system.

Key focus areas:
	•	Turning data into actionable decisions
	•	Making trade-offs explicit and explainable
	•	Designing systems that remain robust under incomplete information

⸻

Future Work
	•	Integrate predictive modeling for missing metrics (e.g., accuracy estimation)
	•	Extend to larger-scale design space exploration
	•	Connect directly with hardware synthesis or training pipelines
	•	Add automated trade-off reporting for design documentation
