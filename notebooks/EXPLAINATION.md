# 🚀 Cost Comprehensive – Parallel Processing Pipelines

This repository contains the **parallel Azure Machine Learning pipeline** for Cost Comprehensive modeling:

- **Parallel_Processing_Cost_Estimation-Monthly.ipynb** → Builds & submits a **ParallelRunStep** that distributes **303 model training tasks** across **64 nodes**, with up to 64 tasks running at once.
- (Optional) **Post Processing.ipynb** → Consolidates per-combo results into final reports.

The pipeline uses **Azure ML Pipelines**, **Azure Blob Storage**, and **ParallelRunStep** to shrink wall-clock time from **>48 hours** to **~2 hours**.

---

## 📘 1) Parallel Training Pipeline (Parallel_Processing_Cost_Estimation-Monthly.ipynb)

### Overview
This pipeline reads a registered FileDataset (`Exported-Datasets_forecast_filtered`), partitions it by **fleet-system** combinations, and executes `scripts/pipeline_scripts/train.py` **in parallel**. Each mini-batch is a single CSV (or logical slice), producing parameters, metrics, forecasts, and plots to Blob.

The run is submitted under experiment:
`six_fleets_training_pipeline`

### Flow
```mermaid
flowchart LR
  A[Start / Workspace.from_config()] --> B[Ensure/Attach Compute<br/>AmlCompute cluster-dev-64 (64 nodes)]
  B --> C[Resolve Dataset<br/>Exported-Datasets_forecast_filtered]
  C --> D[Build Environment<br/>six_fleet_models_environment]
  D --> E[ParallelRunConfig<br/>entry: scripts/pipeline_scripts/train.py<br/>mini_batch_size=1]
  E --> F[ParallelRunStep (fan-out to 64 nodes)]
  F --> G[Write Artifacts to Blob<br/>six-fleets-intermediate-results]
  G --> H[(Optional) Aggregate & Publish]
```
## What train.py does (per mini-batch)

1) Load & Resample monthly series

2) Auto-tune SARIMAX (grid over pdq, pdqs with COVID/exogenous)

3) Evaluate (RMSE, MAE, MAPE, Accuracy)

4) Forecast next 15 months

5) Persist Artifacts

   - CSVs: best params, last-months predictions, next-15-months forecasts

   - Plots: last-months & next-months charts (PNG)

   - Rollups appended to Final/TSO folders

All upload helpers write to container six-fleets-intermediate-results under structured paths.

## Key Features

- True parallelism via `ParallelRunStep` (`node_count=64`, `process_count_per_node=1`, `mini_batch_size="1"`).

- Deterministic seeds and consistent monthly resampling.

- Robustness: Skips/guards low-data combos; logs timing & metrics.

- Scalability: Increase/decrease `node_count` without code changes.

---

## Aggregation & Reporting (Post Processing.ipynb)
### Overview

- After the parallel run completes, this notebook:

- Reads all per-combo CSVs from Blob

- Produces final rollups (e.g., output/results/final_output_results.csv)

- Generates plots & dashboards for stakeholders

> You can integrate this step into CI or schedule a post-run job.

---

## Common Components

- **Datastore / Dataset**

   - Registered FileDataset: Exported-Datasets_forecast_filtered

   - Fan-out determined by per-file (or logical) partition

- **Environment**

   - AML `Environment(name="six_fleet_models_environment")`

   - Core deps: `pandas~=1.3.0`, `statsmodels`, `scikit-learn~=1.0.0`, `joblib`, `matplotlib`, `azureml-*`, `azure-storage-blob`

- **Compute**

   - `cluster-dev-64` (recommended), auto-scale enabled

- **Security & Secrets**

- Move any inline connection strings to Key Vault + AML secrets (avoid hardcoding)

---
## Parameters & Scaling Knobs

- **ParallelRunConfig**

   - `node_count` → default 64 (tune for cost vs. speed)

   - `process_count_per_node` → 1 (IO/memory heavy models)

   - `mini_batch_size` → "1" file per invocation (simple & reliable)

- **Model Search**

   - `p,d,q = range(0,3)`; seasonal `s = [6,12,18]` (adjust to trade accuracy vs runtime)

   - `MAX_ITERATION` in `TS_Constants_Rev01`

- **Timeouts / Faults**

   - `run_invocation_timeout=5000` seconds

   - `error_threshold=-1` (keep running even if some partitions fail; collect failures in logs)

---

## Blob Storage Structure

```bash
Plots/TSO/
  ├── AutoSARIMAX_lastmonths_plot_<fleet_system>.png
  └── AutoSARIMAX_next15months_plot_<fleet_system>.png

Exported-Datasets/Final/
  └── AutoSARIMAX_results_..._<fleet_system>.csv     (per combo)

Exported-Datasets/TSO/
  ├── AutoSARIMAX_lastmonths_Parameters_<fleet_system>.csv
  ├── AutoSARIMAX_next15months_Predictions_<fleet_system>.csv
  └── AutoSARIMAX_results_Rev01_..._All.csv          (rolled up)

```

## Monitoring & Validation

- AML Studio → Experiments → `six_fleets_training_pipeline` → Run → Outputs + logs

- Compute logs → AML Studio → Compute → `cluster-dev-64` → Logs

- Blob → Verify per-combo CSVs and PNG plots land under the paths above

- (Optional) Run aggregation to produce `output/results/final_output_results.csv`
