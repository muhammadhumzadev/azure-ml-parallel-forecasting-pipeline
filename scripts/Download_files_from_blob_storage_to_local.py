from azure.storage.blob import BlobServiceClient, BlobClient
import pandas as pd
import os

def initialize_blob_service(connection_string, container_name):
    # Create a BlobServiceClient object
    blob_service_client = BlobServiceClient.from_connection_string(connection_string)

    # Get a reference to the container (create it if it doesn't exist)
    container_client = blob_service_client.get_container_client(container_name)
    return container_client

def download_blobs_from_container(container_client, local_path):
    # List all blobs in the container
    blobs = container_client.list_blobs()

    for blob in blobs:
        # Create a BlobClient for the current blob
        blob_client = container_client.get_blob_client(blob.name)

        print("blob.name: ",blob.name)

        # Download the blob to a local file
        download_file_path = os.path.join(local_path, blob.name)
        with open(download_file_path, "wb") as download_file:
            download_file.write(blob_client.download_blob().readall())

def download_data_blob_to_local():
    # Example usage
    connection_string = os.environ["AZURE_STORAGE_CONNECTION_STRING"]
    container_name = "six-fleets-intermediate-results"
    local_download_path = "./"

    container_client = initialize_blob_service(connection_string, container_name)
    download_blobs_from_container(container_client, local_download_path)
    print("Data has been Download to local")

# download_data_blob_to_local()


# ----------------   Combine trhe final data   ----------------


# Function to round negative values to zero
def rounding_to_zero(df):
    columns_to_round = ['RMSE', 'MAE', 'MAPE', 'Accuracy',
                        'Month1', 'Month2', 'Month3', 'Month4', 'Month5', 'Month6',
                        'Month7', 'Month8', 'Month9', 'Month10', 'Month11',
                        'Month12', 'Month13', 'Month14', 'Month15']

    for column in columns_to_round:
        df[column] = df[column].apply(lambda x: max(x, 0))

    # Return the DataFrame, which includes both modified and unchanged columns
    return df


def combine_the_results():

    ## combine all the  final results
    base_file_path = "./Exported-Datasets/"
    final_results_path = os.path.join(base_file_path,"Final")
    print("")
    print("final_results_path:")
    print(final_results_path)
    files = os.listdir(final_results_path)

    # Initialize the final DataFrame
    final_df = pd.DataFrame(columns=['fleet', 'system', 'pdq', 'pdqs', 'RMSE', 'MAE', 'MAPE', 'Accuracy',
                    'Month1', 'Month2', 'Month3', 'Month4', 'Month5', 'Month6', 'Month7', 'Month8', 'Month9', 'Month10', 'Month11', 'Month12', 'Month13', 'Month14', 'Month15'])

    # Iterate over the files and append their contents to the final DataFrame
    for file_name in files:
        if file_name.lower().endswith('.csv'):
            path = os.path.join(final_results_path, file_name)
            print("path: ",path)
            df = pd.read_csv(path)
            if df.empty:
                print(f"Skipping empty file: {file_name}")
                continue
            else:
                df = rounding_to_zero(df)
                final_df = pd.concat([final_df, df], ignore_index=True)

    # save the final file
    output_path = os.path.join(base_file_path,"final_output_results.csv")
    final_df.to_csv(output_path)
    print(" Final result file has been created")




combine_the_results()
