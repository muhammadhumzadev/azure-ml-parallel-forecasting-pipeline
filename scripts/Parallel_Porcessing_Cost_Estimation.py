from pathlib import Path

from azureml.core.compute import AmlCompute
from azureml.core import Dataset, Workspace, Datastore, Experiment, Environment
from azureml.pipeline.steps import ParallelRunConfig, ParallelRunStep
from azureml.pipeline.core import PipelineData
from azureml.pipeline.core import Pipeline
from azureml.data.datapath import DataPath
from azureml.core.conda_dependencies import CondaDependencies

# set up workspace
ws = Workspace.from_config()
# set up datastores
dstore = ws.get_default_datastore()
print('Workspace Name: ' + ws.name,
      'Azure Region: ' + ws.location,
      sep = '\n')

experiment = Experiment(ws, 'cost_estimation_training_pipeline')
print('Experiment name: ' + experiment.name)
dataset_name = 'six_fleet_cost_estimation_monthly_forecast_filtered'


dataset = Dataset.get_by_name(ws, name=dataset_name)
dataset_input = dataset.as_named_input(dataset_name)


train_env = Environment(name="many_models_environment_v4")
train_conda_deps = CondaDependencies.create(pip_packages=['scikit-learn', 'azure-storage-blob', 'ipython','matplotlib' ,'statsmodels','pandas~=1.3.0', 'joblib', 'azureml-defaults', 'azureml-core', 'azureml-dataprep[fuse]'])


train_env.python.conda_dependencies = train_conda_deps
cpu_cluster_name = "cluster-dev-64"
compute = AmlCompute(ws, cpu_cluster_name)



processes_per_node = 1
node_count = 64
timeout = 5000
mini_batch_size = "1"

parallel_run_config = ParallelRunConfig(
    source_directory=str(Path(__file__).resolve().parent / "pipeline_scripts"),
    entry_script='train.py',
    mini_batch_size=mini_batch_size,  # Set an appropriate mini-batch size
    run_invocation_timeout=timeout,
    error_threshold=-1,
    output_action="append_row",  # Choose "append_row" or "summary_only"
    environment=train_env,
    process_count_per_node=processes_per_node,
    compute_target=compute,
    node_count=node_count
)


output_dir = PipelineData(name="training_output", datastore=dstore)



parallel_run_step = ParallelRunStep(
    name="six-fleet",
    parallel_run_config=parallel_run_config,
    inputs=[dataset_input],
    output=output_dir,
    allow_reuse=False
)

pipeline = Pipeline(workspace=ws, steps=[parallel_run_step])
run = experiment.submit(pipeline)

run.wait_for_completion(show_output=False, raise_on_error=True)

print("Pipeline Completed Successfully")
