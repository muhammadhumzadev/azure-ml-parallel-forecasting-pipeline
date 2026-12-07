# ▶️ RUN.md
How to run the **Cost Comprehensive (Parallel AML)** pipeline (64 nodes, 303 models)

This guide shows how to launch the Azure ML **parallel training** run, pass parameters, and monitor results.

---

## 📁 Pre-read (Folders, Datasets & Outputs)

- **Experiment**: `six_fleets_training_pipeline`
- **Registered Dataset** (FileDataset): `Exported-Datasets_forecast_filtered`
  - Used as the single input to the **ParallelRunStep** (`train.py`).
- **Scripts**: `scripts/pipeline_scripts/train.py` (+ helpers `TS_*.py`)
- **Outputs (Blob)**:
  - Container: `six-fleets-intermediate-results`
  - Plots: `Plots/TSO/…png`
  - Per-combo CSVs: `Exported-Datasets/Final/*.csv`
  - Aggregates: `Exported-Datasets/TSO/*.csv`

> The pipeline also defines a `PipelineData` named `training_output`, but train artifacts are written directly to the blob paths above.

---

## 🧱 Prerequisites

- Finish **`docs/INSTALL.md`** (workspace `config.json`, compute, env).
- Ensure the **dataset** `Exported-Datasets_forecast_filtered` is registered.
- Confirm **compute** exists (or will auto-create):
  - `cluster-dev-64` (64 nodes recommended)

---

## 🚂 Run the Parallel Training Pipeline (Notebook)

Open the [parallel training notebook](../notebooks/Parallel_Processing_Cost_Estimation-Monthly.ipynb) and run its cells from top to bottom. It will:

1. Load AML Workspace (`Workspace.from_config()`).
2. Resolve dataset: `Dataset.get_by_name(ws, "Exported-Datasets_forecast_filtered")`.
3. Build `ParallelRunConfig` pointing to `scripts/pipeline_scripts/train.py`.
4. Create `ParallelRunStep` with:
   - `node_count=64`, `process_count_per_node=1`, `mini_batch_size="1"`.
5. Submit `Pipeline(workspace=ws, steps=[parallel_run_step])` under experiment `six_fleets_training_pipeline`.

_No parameters are required at submit time—`train.py` parses each CSV/file from the dataset and fan-outs execution._

---

## Validate Outputs

- AML Studio → Experiments → six_fleets_training_pipeline → latest run → Step logs

- Blob Storage (container six-fleets-intermediate-results):

    - Plots/TSO/*.png

    - Exported-Datasets/Final/*.csv (per fleet-system)

    - Exported-Datasets/TSO/*.csv (rollups)

## Monitoring & Logs

- Per-step logs: AML Studio → Pipeline run → Step → Outputs + logs

- Cluster logs: AML Studio → Compute → cluster-dev-64 → Logs

- Application logs: train.py prints timing, best params, and metrics per combination
