# ⚙️ Installation & Setup Guide - Cost Comprehensive (Parallel AML) Project

This sets up the environment to run the **64-way parallel** Azure ML v1 pipeline that trains **303 models** via `ParallelRunStep`.

---

## 📋 Prerequisites

- **Python 3.9** (recommended for Azure ML SDK v1)
- **Azure CLI** (optional, for auth)
  ```bash
  az login
  ```
- From the repository root, copy `config/config.example.json` to `config.json` and enter your Azure ML workspace details.
- Set `AZURE_STORAGE_CONNECTION_STRING` in the local environment for Blob Storage utility scripts and notebooks.
- Set `FORECAST_SQL_SERVER`, `FORECAST_SQL_DATABASE`, `FORECAST_SQL_USERNAME`, and `FORECAST_SQL_PASSWORD` in the local environment for the SQL ingestion and upload notebooks. Install the ODBC driver referenced in those notebooks and install `pyodbc` in the notebook environment.
- Store the training worker's Blob Storage connection string as `forecast-blob-connection-string` in the Azure ML workspace's Key Vault. The worker retrieves it through the run context. [Azure ML Run.get_secret](https://learn.microsoft.com/python/api/azureml-core/azureml.core.run.run#azureml-core-run-run-get-secret)

---

## 📦 Step 1: Install Requirements
Install dependencies from requirements.txt:

```bash
pip install -r requirements.txt
```
requirements.txt
```bash
# Azure ML v1 SDK & pipeline
azureml-core~=1.56.0
azureml-defaults~=1.56.0
azureml-dataprep[fuse]~=4.12.9
azureml-pipeline-core~=1.56.0
azureml-pipeline-steps~=1.56.0

# Data / ML stack (aligned with your training script)
pandas~=1.3.0
numpy<2.0
scipy~=1.10.0
scikit-learn~=1.0.0
statsmodels>=0.13,<0.14
joblib>=1.2.0
matplotlib>=3.5,<3.8
ipython

# Storage
azure-storage-blob>=12.20.0
```
---
## Verify Workspace & Compute

Quick smoke test (uses your pasted notebook cells):

```plaintext
from azureml.core import Workspace, Experiment
ws = Workspace.from_config()
print(ws.name, ws.location, sep="\n")

from azureml.core.compute import AmlCompute
compute = AmlCompute(ws, "cluster-dev-64")
print("Compute:", compute.name)
```
## Datasets

Ensure the registered dataset exists:

- Name: Exported-Datasets_forecast_filtered

- It should point to your CSV files (each file = one “model job” for ParallelRunStep).

Quick check:
```plaintext
from azureml.core import Dataset
ds = Dataset.get_by_name(ws, "Exported-Datasets_forecast_filtered")
print(ds.name, ds.id)
```

## Ready to Run

Once installed, use your notebook/script to:

- build Environment(name="six_fleet_models_environment")

- configure ParallelRunConfig with node_count=64

- submit the pipeline via Experiment.submit(...).

Environment ready for the 64-parallel model runs.
