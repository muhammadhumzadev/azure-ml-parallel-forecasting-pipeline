# Parallel Fleet Cost Forecasting on Azure ML

This example trains a separate monthly forecasting model for each of six fictional fleets. Azure Machine Learning reads one CSV per fleet, schedules the files across worker processes, and combines the results into one pipeline output. The example uses synthetic data and requires no SQL database or storage connection strings.

The runnable pipeline uses Azure ML v2 parallel jobs. The original project used SDK v1's `ParallelRunStep`. See the [parallel execution walkthrough](docs/parallel-execution.md) for the v1-to-v2 mapping. Microsoft ended support for SDK v1 on June 30, 2026. [Microsoft's migration guide](https://learn.microsoft.com/en-gb/azure/machine-learning/how-to-migrate-from-v1?view=azure-ml-py)

## How the pipeline works

1. The generator writes six CSVs, each containing 48 consecutive months of synthetic costs, plus an `MLTable` that selects the files.
2. The parallel job mounts the files and sends one file per invocation of `run()`. With two nodes and one worker process per node, up to two fleets can be processed at once.
3. Each worker validates its assigned history, fits a seasonal SARIMAX model, and calculates mean absolute error on the final six observed months. It then refits on the complete history and predicts the next six months.
4. Each invocation returns one JSON record per input file. Azure ML aggregates the records into the pipeline's `forecasts` output. Each record includes the fleet ID, holdout MAE, and forecast by month. Row order can vary across runs.

## Submit the demo

Use an Azure ML workspace with a CPU compute cluster that can allocate two nodes. The Azure CLI needs the v2 `ml` extension, and your account needs access to submit jobs in the workspace. The example expects a cluster named `cpu-cluster`. You can change `settings.default_compute` in the pipeline YAML, or set `jobs.forecast_by_fleet.resources.instance_count` to `1` for a single-node cluster.

From `examples/azureml-v2`, generate the demo inputs and submit the job. Replace the workspace and resource group placeholders with your own values.

```bash
python3 scripts/generate_demo_data.py
az login
az ml job create --file azureml/pipeline.yml \
  --resource-group YOUR_RESOURCE_GROUP \
  --workspace-name YOUR_WORKSPACE
```

Open the Studio URL returned by the CLI. Select the `forecast_by_fleet` step to inspect its logs and mini-batch progress. Find the combined records in the pipeline's **Outputs + logs** under the named `forecasts` output. The first run may take longer while Azure ML builds the worker environment.

## Repository layout

| Path | Responsibility |
| --- | --- |
| [azureml/pipeline.yml](azureml/pipeline.yml) | Pipeline inputs, job scheduling, retry settings, and output binding |
| [azureml/environment.yml](azureml/environment.yml) | Python dependencies installed on Azure compute |
| [scripts/generate_demo_data.py](scripts/generate_demo_data.py) | Reproducible synthetic data and file-based MLTable |
| [worker/entry.py](worker/entry.py) | Azure ML worker lifecycle and output records |
| [worker/series.py](worker/series.py) | CSV validation and monthly series construction |
| [worker/forecast.py](worker/forecast.py) | SARIMAX training, holdout evaluation, and future forecasting |

See [Microsoft's parallel-job guide](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-use-parallel-job-in-pipeline?tabs=cli&view=azureml-api-2) for the service configuration.
