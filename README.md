# Fleet Maintenance Cost Forecasting with Azure ML ParallelRunStep

The original Azure Machine Learning pipeline forecasts monthly fleet maintenance costs. Dataset preparation splits cost records by fleet and vehicle system. Azure ML dispatches those slices to parallel workers, which fit SARIMAX models, evaluate historical forecasts, and write forecasts and plots to Blob Storage.

This is an SDK v1 case study. Microsoft ended SDK v1 support on June 30, 2026. A separate [Azure ML v2 example](examples/azureml-v2/README.md) demonstrates the same file-per-worker pattern with synthetic inputs. [Microsoft's ParallelRunStep migration guide](https://learn.microsoft.com/en-us/azure/machine-learning/migrate-to-v2-execution-parallel-run-step)

## What ran in parallel

Each fleet–system combination was an independent training task. Azure ML could assign an entire time series to a worker, so the worker had the full monthly history it needed for training and backtesting.

```mermaid
flowchart LR
    A[Monthly cost records] --> B[One CSV per fleet and system]
    B --> C[Azure ML FileDataset]
    C --> D[ParallelRunStep]
    D --> E[Workers train independent models]
    E --> F[Forecasts, metrics, and plots]
```

The original case study covered **303 models**. With **64 nodes**, **one worker process per node**, and **one file per mini-batch**, up to 64 training tasks could run at once. The original walkthrough reports wall-clock time falling from **over 24 hours to about 2 hours**. That figure describes the original workload. [Original model walkthrough](notebooks/EXPLAINATION.md)

## Original scripts and notebooks

| Stage | Entry point | Responsibility |
| --- | --- | --- |
| Prepare data | [Dataset preparation script](scripts/Dataset_prepration.py) | Splits historical costs by fleet and system and registers a FileDataset. |
| Submit the pipeline | [Parallel training notebook](notebooks/Parallel_Processing_Cost_Estimation-Monthly.ipynb) or [submission script](scripts/Parallel_Porcessing_Cost_Estimation.py) | Loads the workspace, dataset, and compute. Configures and submits a `ParallelRunStep`. |
| Run each mini-batch | [Worker entry point](scripts/pipeline_scripts/train.py) | Implements `init()` and `run()`, trains models, and writes forecasts, backtests, and plots. |
| Reuse forecasting logic | [Time-series utilities](scripts/pipeline_scripts/TS_Utils_Rev01.py) and [constants](scripts/pipeline_scripts/TS_Constants_Rev01.py) | Handles monthly aggregation, SARIMAX configurations, evaluation, and forecasting settings. |
| Collect results | [Blob download script](scripts/Download_files_from_blob_storage_to_local.py) and [post-processing notebook](notebooks/Post%20Processing.ipynb) | Retrieves outputs and compares forecasts. |

The other notebooks preserve the original SQL ingestion, Blob Storage operations, dataset preparation, and database export workflows. The SQL and storage notebooks include cells that modify or delete resources. They are optional for understanding the parallel job.

## Follow one file through the job

1. **Prepare.** Convert the source records into one CSV per fleet and vehicle system. Azure ML sees the resulting files as a registered FileDataset.
2. **Schedule.** The launcher specifies `source_directory`, `entry_script`, `node_count`, `process_count_per_node`, and `mini_batch_size`. The notebook uses one file per mini-batch and one worker process per node.
3. **Train.** Azure ML calls `init()` once per worker process and passes file paths to `run()`. Each invocation reads its assigned CSV, fits a model, and returns one result row per file processed.
4. **Inspect.** The worker uploads per-fleet/system outputs to Blob Storage. Azure ML also collects returned rows through the step's `append_row` output.

## Read and configure the original pipeline

Start with [installation and configuration](docs/INSTALL.md), then follow the [run guide](docs/RUN.md) and [model walkthrough](notebooks/EXPLAINATION.md). The notebook and standalone launcher contain different original compute, dataset, and experiment defaults. The run guide follows the notebook. Review those values before using the standalone script.

The original workflow requires a compatible cost dataset, an Azure ML workspace, and a Blob Storage destination. Workspace configuration and credentials are supplied at runtime. Original input data and generated artifacts stay outside Git.

The repository uses fictional fleet labels and [synthetic example metrics](docs/METRICS.md). To follow the pattern with generated data, start with the Azure ML v2 example linked above.
