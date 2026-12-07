import pandas as pd
from glob import glob
from azureml.core.workspace import Workspace
from azureml.core import Datastore
from datetime import datetime
from azureml.core.dataset import Dataset
pd.set_option('display.max_columns', 600)
pd.set_option('display.max_rows', 200)
import os
from pipeline_scripts.TS_Utils_Rev01 import create_options_comb, create_filtered_df
from pipeline_scripts.TS_Constants_Rev01 import MIN_DATA_POINTS



def read_file(path, extension):
    if extension == ".parquet":
        return pd.read_parquet(path)
    else:
        return pd.read_csv(path)


def write_file(data, path, extension):
    if extension == ".parquet":
        data.to_parquet(path)
    else:
        data.to_csv(path, index=None, header=True)

def rename_fleet(df, keywords):
    for keyword in Keywords:
        df.loc[df['Fleet_Name'].str.contains(keyword, na=False), 'Fleet_Name'] = keyword
    return df

def register_data_to_datastore(file_path, output_dir):
    df = read_file(file_path,'.csv')

    # Existing list
    system = ['All']
    # Extract unique values from the 'System_Description' column and convert them to a list
    temp_sys = df['System_Description'].dropna().unique().tolist()
    # Append the unique values list to the existing list
    system.extend(temp_sys)

    # Identify rows where 'Fleet_Name' contains the keyword and replace the entire value with the keyword
    df.loc[df['Fleet_Name'].str.contains('Fleet 1', na=False), 'Fleet_Name'] = "Fleet 1"
    df.loc[df['Fleet_Name'].str.contains("Fleet 2", na=False), 'Fleet_Name'] = "Fleet 2"
    df.loc[df['Fleet_Name'].str.contains("Fleet 3", na=False), 'Fleet_Name'] = "Fleet 3"
    df.loc[df['Fleet_Name'].str.contains("Fleet 4", na=False), 'Fleet_Name'] = "Fleet 4"
    df.loc[df['Fleet_Name'].str.contains("Fleet 6", na=False), 'Fleet_Name'] = "Fleet 6"

    export_csv= df.to_csv (f'./{output_dir}/Complete-Fleet-1_df_TS-AutoTune.csv', index = None, header=True)

    fleet = ["All","Fleet 1","Fleet 6", "Fleet 2", "Fleet 3","Fleet 4","Fleet 5"]

    combinations = create_options_comb(fleet, system)
    os.makedirs(output_dir, exist_ok=True)

    for fleet, system in combinations:
        # print("\nsystem:")
        # print(system)
        option, df_org = create_filtered_df(df, str(fleet), str(system))
        df_org = df_org.reset_index(drop=True)
        system = str(system).replace("/", "_")

        # print("\noutput_dir:")
        # print(output_dir)
        file_path = os.path.join(output_dir, f'{fleet}_{str(system)}.csv')
        print("\nCombinations:")
        print(option ," , ", system)
        print(len(df_org))
        if df_org.empty or len(df_org) < MIN_DATA_POINTS:
            continue
        else:
            df_org = df_org[['Month_Start_Dt', 'Fleet_Name', 'Asset_Key', 'Asset_Code',
        'Equipment_Group', 'Manufacturer', 'Model_Year', 'RFR_Group_Code',
        'RFR_Group', 'RFR_Description', 'System_Code', 'System_Description',
        'Assembly_Code', 'Assembly_Description', 'Component_Code',
        'Component_Description', 'Parts_Cost', 'Labour_Cost', 'Task_Cost']]

            df_org.rename(columns = {'Month_Start_Dt':'Month'}, inplace = True)

            df_org.to_csv(file_path, index=False)


    target_path = output_dir
    train_data_path = os.path.join(target_path, "upload_filtered_data")
    # inference_data_path = os.path.join(target_path, "upload_inference_data")
    os.makedirs(train_data_path, exist_ok=True)
    # os.makedirs(inference_data_path, exist_ok=True)


    files_list = glob(f"{target_path}/*.csv")
    for file_ls in files_list:
        file_name = os.path.basename(file_ls)
        print(file_name)
        df = pd.read_csv(file_ls)
        file_extension = os.path.splitext(file_ls)[1].lower()
        write_file(df, os.path.join(train_data_path, file_name), file_extension)


    ws = Workspace.from_config()

    suffix = datetime.now().strftime("%b%Y").lower()  # e.g., 'apr2025'
    container_name = f"parallelprocessing{suffix}"
    datastore_name = container_name
    if datastore_name not in ws.datastores:
        print(f"Registering new datastore: {datastore_name}")
        default_blob = ws.get_default_datastore()
        datastore = Datastore.register_azure_blob_container(
            workspace=ws,
            datastore_name=datastore_name,
            container_name=container_name,
            account_name=default_blob.account_name,
            account_key=default_blob.account_key,
            create_if_not_exists=True
        )
    else:
        datastore = Datastore.get(ws, datastore_name)
        print(f"Using existing datastore: {datastore_name}")
    # Connect to default datastore
    # datastore = Datastore.get(ws, "parallelprocessingtest_april2025")

    # Upload train data
    ds_train_path = target_path + '_train_forecast'
    print("target = ds_train_path: ",ds_train_path)
    print("src_dir = train_data_path: ",train_data_path)
    datastore.upload(src_dir=train_data_path, target_path=ds_train_path, overwrite=True)

    # Upload to that path
    # Dataset.File.upload_directory(src_dir=train_data_path, target=ds_train_path, overwrite=True)

    # Create file datasets
    ds_train = Dataset.File.from_files(path=datastore.path(ds_train_path), validate=False)
    # ds_inference = Dataset.File.from_files(path=datastore.path(ds_inference_path), validate=False)

    # Register the file datasets
    dataset_name = output_dir
    train_dataset_name = dataset_name + '_forecast_filtered'
    # inference_dataset_name = dataset_name + '_inference'
    ds_train.register(ws, train_dataset_name, create_new_version=True)
    # ds_inference.register(ws, inference_dataset_name, create_new_version=True)

file_path = "./data/Cost_estiamtion_monthly_august.csv"
output_dir = "Exported-Datasets"
register_data_to_datastore(file_path,output_dir)
