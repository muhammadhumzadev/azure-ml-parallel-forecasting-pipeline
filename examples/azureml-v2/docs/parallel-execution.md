# Azure ML parallel execution

Each fleet history is a complete forecasting input. Packaging a fleet as one CSV lets Azure ML distribute the work without splitting a time series across workers. The file-based MLTable describes which files belong to the job. With `eval_mount`, the worker receives file paths and reads the CSVs itself. [Microsoft's MLTable documentation](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-mltable)

## Scheduling and failure handling

- `mini_batch_size: "1"` assigns one file per invocation. Raising it gives each invocation more files, and the worker processes those files sequentially.
- `instance_count` controls the number of compute nodes. `max_concurrency_per_instance` controls the number of worker processes per node. Azure calls `init()` once when each worker starts and can call `run()` repeatedly on that worker.
- The worker returns exactly one record for each successful input. The pipeline sets a 120-second invocation timeout, allows one retry, and fails the job if a mini-batch still fails. With one file per mini-batch, a retry repeats only that fleet.
- Azure ML appends the worker results to the named output. The workers avoid shared writes and external upload side effects, so retrying an invocation is safe. [Microsoft's parallel-job guide](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-use-parallel-job-in-pipeline?tabs=cli&view=azureml-api-2)

## From SDK v1 to v2

| SDK v1 | This SDK/CLI v2 example |
| --- | --- |
| `ParallelRunStep` | Job with `type: parallel` inside the pipeline |
| `ParallelRunConfig` | Parallel job settings plus the `run_function` task |
| `FileDataset` | File-based MLTable with `eval_mount` |
| `source_directory` and `entry_script` | `task.code` and `task.entry_script` |
| `node_count` | `resources.instance_count` |
| `process_count_per_node` | `max_concurrency_per_instance` |
| `output_action: "append_row"` | `task.append_row_to` bound to a named output |
| `init()` and `run(mini_batch)` | The same worker hooks |

The v2 job exposes separate controls for failed items, failed mini-batches, retries, and timeouts. This example sets the mini-batch failure threshold to zero. [Microsoft's ParallelRunStep migration guide](https://learn.microsoft.com/en-us/azure/machine-learning/migrate-to-v2-execution-parallel-run-step)
