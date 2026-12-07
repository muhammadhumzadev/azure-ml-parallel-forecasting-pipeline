import pandas as pd
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from IPython.display import display
#import seaborn as sns
from azure.storage.blob import BlobServiceClient
import io
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import f_classif

#import keras
# Setting seed for reproducability
np.random.seed(1234)
PYTHONHASHSEED = 0


from sklearn import preprocessing
from sklearn.metrics import confusion_matrix, recall_score, precision_score

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_squared_error, mean_absolute_error

pd.set_option('display.max_columns', 600)
pd.set_option('display.max_rows', 200)

import matplotlib.pyplot as plt
import time
import datetime
import math

from multiprocessing import cpu_count
from joblib import Parallel
from joblib import delayed
from azureml.core import Run
import sys
import os

# Get the absolute path of the scripts directory
scripts_dir = os.path.abspath("scripts")

# Add the scripts directory to sys.path
sys.path.append(scripts_dir)

from TS_Utils_Rev01 import create_pdq_comb, create_pdqs_comb, create_options_comb, create_filtered_df, create_monthly_df, sarimax_gridsearch, test_count_cal, build_model_last_months, predictions_last_months, predic_real_last_months, data_prep_15months_forecast, build_model_15months
from TS_Constants_Rev01 import TOTAL_MONTHS_NUM, COVID, MAX_ITERATION, start_date, end_date, MIN_DATA_POINTS

# Initialize the global variables
current_run = None

def init():
    global current_run
    current_run = Run.get_context()

def sarimax_autotune(df_org, COVID, pdq, pdqs, MAX_ITERATION, option):

    # Split the string on the underscore
    parts = option.split('_')
    # Assign the parts to the respective variables
    fleet = parts[0].capitalize()
    system = parts[1]

    # Create option & filtered dataframe:
    # option, df_org = create_filtered_df(df_org1, fleet, system)

    # Resample and aggregate values to monthly:
    df = create_monthly_df(df_org)
    total_months = TOTAL_MONTHS_NUM
    if len(df) < MIN_DATA_POINTS:
        print("")
        # print("option:", option)
        print("Monthly data points:", len(df))
        print("The number of monthly data points is less than required minimum 24:", total_months)

        # Append an empty record to the final results dataframe:
        df_new = {'fleet': fleet, 'system': system,
                    'pdq': 0,
                    'pdqs': 0,
                    'RMSE': 0,
                    'MAE': 0,
                    'MAPE': 0,
                    'Accuracy': 0,
                    'Month1': 0,
                    'Month2': 0,
                    'Month3': 0,
                    'Month4': 0,
                    'Month5': 0,
                    'Month6': 0,
                    'Month7': 0,
                    'Month8': 0,
                    'Month9': 0,
                    'Month10': 0,
                    'Month11': 0,
                    'Month12': 0,
                    'Month13': 0,
                    'Month14': 0,
                    'Month15': 0}

        print("")
        print("New results record:")
        print(df_new)

        print("")
        print(f"""Combination: {fleet}, {system}\n""")

        return df_new

    merge_df = date_series.merge(df, how="left", on="Month")
    merge_df.set_index(["Month"], inplace=True)

    """
    # Old NaNs handling:
    merge_df.iloc[:, :-1] = merge_df.iloc[:, :-1].bfill()
    merge_df.iloc[:, :-1] = merge_df.iloc[:, :-1].fillna(merge_df.iloc[:, :-1].mean())
    #merge_df.iloc[:, :-1] = merge_df.iloc[:, :-1].ffill()
    # merge_df.iloc[:, -1] = merge_df.iloc[:, -1].fillna(0)
    """

    df = merge_df.copy()

    # Data Preparation for SARIMAX Algorithms the last months forecasting:
    # Main time series:
    data = df

    # Addition of exogenous input:
    data['covid'] = COVID


    data['Task_Cost'] = data['Task_Cost'].ffill()
    data['Task_Cost'] = data['Task_Cost'].bfill()
    #data['Task_Cost'] = data['Task_Cost'].fillna(data['Task_Cost'].mean())

    data = data.asfreq('MS')

    print("")
    print("data dataframe with covid factor:")
    print(data)

    # Calculation of test samples count:
    test_count = test_count_cal(data)

    #-----------------------------------------------------------------------------------------------------------------------
    #-----------------------------------------------------------------------------------------------------------------------

    ### Apply function to main time series data for the last months forecasting###
    columns = ['Task_Cost']
    c = columns

    ### Apply auto tuning algorithms to find the best model parameters ###
    best_param=pd.DataFrame() # Dataframe to store the best parameters
    prediction=pd.DataFrame() # Dataframe to store the predictions
    ans = []
    forecast=pd.DataFrame()

    # Call Auto tuning function to get the best model parameters:
    start = time.time()
    df_ans = sarimax_gridsearch(data, test_count, pdq, pdqs, maxiter=MAX_ITERATION)

    print("")
    print('Training Time in Sec: {}'.format(time.time() - start))
    print('Training Time in Hours:Min:Sec:mSec',str(datetime.timedelta(seconds=(time.time() - start))))

    print("")
    print(df_ans)

    df_ans_lastmonths = df_ans.sort_values(by=['MAPE'], ascending=True).iloc[0]
    print("")
    print("The best model parameters and MAPE for the last months forecasting:")
    print(df_ans_lastmonths)

    # filename = 'AutoSARIMAX_lastmonths_Parameters_'+ option +'.csv'
    # upload_dataframe_to_blob(df_ans_lastmonths,"Exported-Datasets/TSO" , filename)


    #export_csv= df_ans_lastmonths.to_csv ('./Exported-Datasets/TSO/AutoSARIMAX_lastmonths_Parameters_'+ option +'.csv', header=True)    #
    #-----------------------------------------------------------------------------------------------------------------------
    # Storing the best model parameters for each user selections combination the last months forecasting:
    try:
        best_param=best_param.append(df_ans)
        best_param=best_param.sort_values(by=['MAPE'],ascending=True)
    except:
        # Instead of append, use pd.concat
        best_param = pd.concat([best_param, df_ans], ignore_index=True)
        # Sort the resulting DataFrame
        best_param = best_param.sort_values(by=['MAPE'], ascending=True)
    #-----------------------------------------------------------------------------------------------------------------------
    # Building model with the best parameters to make forecast for the last months:
    steps = test_count
    data_train, exog_data, model = build_model_last_months(data, test_count, c, best_param)
    #-----------------------------------------------------------------------------------------------------------------------
    print("")
    print("The last months forecasting by the best model:")
    # Test the best model after auto tuning the last months forecasting:
    start = time.time()
    exog_forecast, data, prediction1 = predictions_last_months(data, test_count, model)
    print("")
    print('Real-Time Response for the last months in Sec: {}'.format(time.time() - start))
    print('Real-Time Response or the last months in Hours:Min:Sec:mSec',str(datetime.timedelta(seconds=(time.time() - start))))

    # Last months real and prediction values for SARIMAX:
    realVals, predictedVals = predic_real_last_months(data, test_count)

    fig = plt.figure()
    plt.plot(data)
    plt.title('Last Months Forecasts - '+ option)
    # plt.savefig('./Plots/TSO/AutoSARIMAX_lastmonths_plot_' + option + '.png')

    # Save the plot to an in-memory file object
    plot_buffer = io.BytesIO()
    plt.savefig(plot_buffer, format='png')
    plot_buffer.seek(0)  # Rewind the buffer


    upload_plot_to_blob(plot_buffer, 'Plots/TSO', 'AutoSARIMAX_lastmonths_plot_' + option + '.png')

    #plt.show()
    plt.clf()
    plt.close()

    filename = 'AutoSARIMAX_lastmonths_Parameters_'+ option +'.csv'
    upload_dataframe_to_blob(prediction1,"Exported-Datasets/TSO" , filename)


    # export_csv= prediction1.to_csv ('./Exported-Datasets/TSO/AutoSARIMAX_lastmonths_Predictions_'+ option +'.csv', header=True)

    #----------------------------------------------------------------------------------------------------------------
    #----------------------------------------------------------------------------------------------------------------

    ### Implementation of the next 15 months forecasting on main time series data ###
    print("")
    print("The next 15 months forecasting by the best model:")

    # Data Preparation for SARIMAX Algorithms:
    data, data1, pred_date, ts = data_prep_15months_forecast(df, c)
    exog_data = data['covid']

    forecast=pd.DataFrame()
    steps=12
    #-----------------------------------------------------------------------------------------------------------------------
    # Building model with the best parameters to make forecast for the next 15 months:
    start = time.time()
    data1, exog_forecast, prediction = build_model_15months(data, data1, model)

    prediction = prediction.fillna(prediction.mean())

    print("")
    print('Real-Time Response in Sec: {}'.format(time.time() - start))
    print('Real-Time Response in Hours:Min:Sec:mSec',str(datetime.timedelta(seconds=(time.time() - start))))
    filename = 'AutoSARIMAX_next15months_Predictions_'+ option +'.csv'
    # export_csv= prediction.to_csv ('./Exported-Datasets/TSO/AutoSARIMAX_next15months_Predictions_'+ option +'.csv', header=True)
    upload_dataframe_to_blob(prediction,"Exported-Datasets/TSO" , filename)

    print("")
    print("len(data):", len(data))

    print("")
    print("data1 dataframe:")
    print(data1)

    print("")
    print("The next 15 months predictions:")
    print(prediction)

    print("")
    print("The best model parameters and corresponding metrics for the last months forecasting:")
    print(df_ans_lastmonths)

    #---------------------------------------------------------------------------------------------------------------

    # Append new results record to the final results dataframe:
    df_new = {'fleet': fleet, 'system': system,
              'pdq': df_ans_lastmonths.iloc[0],
              'pdqs': df_ans_lastmonths.iloc[1],
              'RMSE': df_ans_lastmonths.iloc[2],
              'MAE': df_ans_lastmonths.iloc[3],
              'MAPE': df_ans_lastmonths.iloc[4],
              'Accuracy': df_ans_lastmonths.iloc[5],
              'Month1': prediction.iloc[0],
              'Month2': prediction.iloc[1],
              'Month3': prediction.iloc[2],
              'Month4': prediction.iloc[3],
              'Month5': prediction.iloc[4],
              'Month6': prediction.iloc[5],
              'Month7': prediction.iloc[6],
              'Month8': prediction.iloc[7],
              'Month9': prediction.iloc[8],
              'Month10': prediction.iloc[9],
              'Month11': prediction.iloc[10],
              'Month12': prediction.iloc[11],
              'Month13': prediction.iloc[12],
              'Month14': prediction.iloc[13],
              'Month15': prediction.iloc[14]}

    nan_exsist = any(pd.isnull(val) for val in df_new.values())
    #nan_exsist = any(np.isnan(val) for val in df_new.values())
    #nan_exsist = any(math.isnan(val) for val in df_new.values())
    print("")
    print("nan_exsist:", nan_exsist)
    if nan_exsist:
        df_new = {'fleet': fleet, 'system': system,
                  'pdq': (-1, -1, -1),
                  'pdqs': (-1, -1, -1, -1),
                  'RMSE': -1,
                  'MAE': -1,
                  'MAPE': -1,
                  'Accuracy': -1,
                  'Month1': -1,
                  'Month2': -1,
                  'Month3': -1,
                  'Month4': -1,
                  'Month5': -1,
                  'Month6': -1,
                  'Month7': -1,
                  'Month8': -1,
                  'Month9': -1,
                  'Month10': -1,
                  'Month11': -1,
                  'Month12': -1,
                  'Month13': -1,
                  'Month14': -1,
                  'Month15': -1}

    print("")
    print("New results record:")
    print(df_new)

    print("")
    print(f"""Combination: {fleet}, {system}\n""")

    fig = plt.figure()
    plt.plot(data1)
    plt.title('Next Months Forecasts - '+ option)
    # plt.savefig('./Plots/TSO/AutoSARIMAX_next15months_plot_' + option + '.png')

    # fig = plt.figure()
    # plt.plot(data)
    # plt.title('Last Months Forecasts - '+ option)
    # # plt.savefig('./Plots/TSO/AutoSARIMAX_lastmonths_plot_' + option + '.png')

    # Save the plot to an in-memory file object
    plot_buffer = io.BytesIO()
    plt.savefig(plot_buffer, format='png')
    plot_buffer.seek(0)  # Rewind the buffer


    upload_plot_to_blob(plot_buffer, 'Plots/TSO', 'AutoSARIMAX_next15months_plot_' + option + '.png')
    # plt.show()
    plt.clf()
    plt.close()

    print("---------------------------------------------------------------------------------------------------------------")
    print("---------------------------------------------------------------------------------------------------------------")
    print("---------------------------------------------------------------------------------------------------------------")

    return df_new

def sarimax_models_parallel(df_org1, COVID, pdq, pdqs, MAX_ITERATION,option):

    # Create results dataframe:
    results_df = pd.DataFrame(columns=['fleet', 'system', 'pdq', 'pdqs', 'RMSE', 'MAE', 'MAPE', 'Accuracy',
                 'Month1', 'Month2', 'Month3', 'Month4', 'Month5', 'Month6', 'Month7', 'Month8', 'Month9', 'Month10', 'Month11', 'Month12', 'Month13', 'Month14', 'Month15'])  # Dataframe to store the final results

    # Utilize all available cores using n_jobs = cpu_count():
    # executor = Parallel(n_jobs=cpu_count(), backend='multiprocessing')

    # Call sarimax auto-tuning function in a parallel manner:
    df_new = sarimax_autotune(df_org1, COVID, pdq, pdqs, MAX_ITERATION,option)
    # df_new = executor(tasks)
    print("")
    print("df_new:        ")
    print(df_new)
    print(type(df_new))
    results_df = results_df.append(df_new, ignore_index=True)

    print("")
    print("Output results dataframe included user selections, best model parameters, performamce metrics and the next 15 months predictions:")
    print(results_df)

    #n += 1

    # export_csv = results_df.to_csv('./Exported-Datasets/TSO/AutoSARIMAX_results_Rev01_tillFeb292024Data_Comb1_TS3_Exo1.csv',header=True)
    return results_df

def upload_plot_to_blob(data, folder_name, filename):

    connection_string = Run.get_context().get_secret("forecast-blob-connection-string")
    # Create a BlobServiceClient object
    blob_service_client = BlobServiceClient.from_connection_string(connection_string)

    # Get a reference to the container (create it if it doesn't exist)
    container_client = blob_service_client.get_container_client("six-fleets-intermediate-results")

    # Ensure the folder name ends with a slash
    if not folder_name.endswith('/'):
        folder_name += '/'

    # Create the full blob name
    blob_name = folder_name + filename
    blob_client = container_client.get_blob_client(blob_name)

    # Upload the CSV data to Azure Blob Storage
    blob_client.upload_blob(data, overwrite=True)


def upload_dataframe_to_blob(df, folder_name, filename):

    connection_string = Run.get_context().get_secret("forecast-blob-connection-string")
    # Create a BlobServiceClient object
    blob_service_client = BlobServiceClient.from_connection_string(connection_string)

    # Get a reference to the container (create it if it doesn't exist)
    container_client = blob_service_client.get_container_client("six-fleets-intermediate-results")
    # Convert the DataFrame to a CSV string and then to a BytesIO object
    csv_data = df.to_csv(index=False).encode()
    data = io.BytesIO(csv_data)

    # Ensure the folder name ends with a slash
    if not folder_name.endswith('/'):
        folder_name += '/'

    # Create the full blob name
    blob_name = folder_name + filename
    blob_client = container_client.get_blob_client(blob_name)

    # Upload the CSV data to Azure Blob Storage
    blob_client.upload_blob(data, overwrite=True)


def run(input_data):
    global date_series
    # result_list = []
    run_logs = Run.get_context()
    result_list = pd.DataFrame(columns=['fleet', 'system', 'pdq', 'pdqs', 'RMSE', 'MAE', 'MAPE', 'Accuracy',
                 'Month1', 'Month2', 'Month3', 'Month4', 'Month5', 'Month6', 'Month7', 'Month8', 'Month9', 'Month10', 'Month11', 'Month12', 'Month13', 'Month14', 'Month15'])

    for idx, csv_file_path in enumerate(input_data):
        print("processing file: ", csv_file_path)
        if csv_file_path.endswith(".csv"):
            option = os.path.splitext(os.path.basename(csv_file_path))[0]
            print("Option: ", option)
            df_org1 = pd.read_csv(csv_file_path, parse_dates=['Month'])
            print("")
            # df_org1.rename(columns = {'Month_Start_Dt':'Month'}, inplace = True)


            p = d = q = range(0, 3)
            s = [6, 12, 18]
            pdq = create_pdq_comb(p, d, q)
            pdqs = create_pdqs_comb(p, d, q, s)


            date_series = pd.DataFrame(pd.date_range(start=start_date, end=end_date, freq="MS"), columns=["Month"])
            start1 = time.time()
            results_df = sarimax_models_parallel(df_org1, COVID, pdq, pdqs, MAX_ITERATION,option)

            result_list = result_list.append(results_df, ignore_index=True)

            upload_dataframe_to_blob(results_df,"Exported-Datasets/Final" , f"AutoSARIMAX_results_Rev01_tillFeb292024Data_Comb1_TS3_Exo1_{option}.csv")

            print("")
            print("results_df: ")
            print(results_df)

            print("result_list: \n", result_list)
            print("Total Training & Test Time:")
            print('Training Time in Sec: {}'.format(time.time() - start1))
            print('Training Time in Hours:Min:Sec:mSec',str(datetime.timedelta(seconds=(time.time() - start1))))

    print("")
    print("result_list:   ", result_list)
    upload_dataframe_to_blob(result_list,"Exported-Datasets/TSO" , "AutoSARIMAX_results_Rev01_tillFeb292024Data_Comb1_TS3_Exo1.csv")
    return result_list
