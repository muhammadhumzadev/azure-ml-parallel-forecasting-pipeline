# Work Orders Cost Forecasting in Monthly Basis
# Auto-tuned Time-Series Forecasting with Exogenous Factors & Outliers Removal
# Autotuning Algorithms (Required Functions)
# Apr. 2024

# Rev01: Initial Revision

# import required libraries:
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
import itertools
import statsmodels.api as sm
import math
from pandas.tseries.offsets import DateOffset

#src.
if __package__:
    from .TS_Constants_Rev01 import COVID, MAX_ITERATION
else:
    from TS_Constants_Rev01 import COVID, MAX_ITERATION


def create_pdq_comb(p, d, q):
    # Generate all different combinations of p, q and q triplets:
    pdq = list(itertools.product(p, d, q))
    print("")
    print("pdq:")
    print(pdq)
    return pdq

def create_pdqs_comb(p, d, q, s):
    # Generate all different combinations of seasonal p, q and q triplets and seasonal period:
    pdqs = [(x[0], x[1], x[2], x[3]) for x in list(itertools.product(p, d, q, s))]
    print("")
    print("pdqs:")
    print(pdqs)
    return pdqs

def create_options_comb(fleet, system):
    combinations = list(itertools.product(fleet, system))
    # Generate combinations of the possible user selections:
    print(f"Total number of combinations: {len(combinations)}")
    print("")
    print("combinations:")
    print(combinations)
    print("")
    return combinations

def create_filtered_df(df_org1, fleet, system):
    # Create option & filtered dataframe:

    option = fleet + '-' + system

    # print("option:",option)

    if fleet != "All" and system  != "All":
        df_org = df_org1.loc[(df_org1['Fleet_Name'] == fleet) & (df_org1['System_Description'] == system)]

    elif fleet == "All" and system == "All":
        df_org = df_org1

    elif fleet == "All" and system != "All":
        df_org = df_org1.loc[(df_org1['System_Description'] == system)]

    elif fleet != "All" and system == "All":
        df_org = df_org1.loc[(df_org1['Fleet_Name'] == fleet)]

    # print("Dataframe with filtered records:")
    # print(df_org)
    return option, df_org

def create_monthly_df(df_org):
    # Resample and aggregate values to monthly:
    df = df_org.groupby(['Month'], as_index=False)['Task_Cost'].sum()
    # Preparation of 'Month' column:
    df['Month'] = pd.to_datetime(df['Month'])
    df = df.fillna(df.mean())
    df.index = df['Month']
    df.drop(columns='Month',inplace=True)
    print("")
    print("Monthly-based values Dataframe:")
    print(df)
    return df

def sarimax_gridsearch(data, test_count, pdq, pdqs, maxiter=MAX_ITERATION):
    ### SARIMAX Autotuning Using Grid Search ###
    # Define auto tuning function:
    '''
    Input:
        data : input data included train, test data and exogenous data
        pdq : ARIMA combinations
        pdqs : SARIMAX seasonal combinations
        maxiter : number of iterations

    Return:
        Prints out top 5 parameter combinations
        Returns dataframe of parameter combinations ranked by MAPE
    '''

    # Run a grid search with pdq and seasonal pdq parameters and get the best MAPE value:

    # Train and Test data splitting:
    data_train = data
    data_train = data_train.drop(data_train.index[len(data) - test_count:len(data) + 1])
    print("")
    print("data_train", data_train)


    columns = ['Task_Cost']
    c = columns
    ts = data_train[c]


    #ts = data_train['Task_Cost']

    exog_data = data_train['covid']
    print("")
    print("exog_data:", exog_data)
    print("length: ", len(pdq),len(pdqs))
    ans = []
    c = 0
    for comb in pdq:
        # c +=1
        # e=0
        # print("count: ", c)
        for combs in pdqs:
            # e +=1
            # print("eeeeeeeeeeeeee:   ", e, "     ,   ", c)
            # try:
            mod = sm.tsa.statespace.SARIMAX(ts,
                                            exog=exog_data,
                                            order=comb,
                                            seasonal_order=combs,
                                            enforce_stationarity=False,
                                            enforce_invertibility=False,
                                            measurement_error=True) # regularization

            output = mod.fit(maxiter=maxiter, disp=False)
            # Prediction Performance Metrics Calculation for SARIMAX model:
            # Build exogenous input for test data:
            exog_forecast = data[len(data) - test_count - 2:len(data) + 1][['covid']]
            print("")
            print("exog_forecast:")
            print(exog_forecast)

            data['forecast'] = output.predict(start=len(data) - test_count, end=len(data) + 1, exog=exog_forecast, dynamic=True)

            realVals = data.Task_Cost.tail(test_count)
            predictedVals = data.forecast.tail(test_count)

            print("")
            print("realVals:")
            print(realVals)
            print("")

            print("predictedVals:")
            print(predictedVals)
            print("")

            NaN_Det = predictedVals.isnull().values.any()
            if NaN_Det==True:
                continue

            # Root Mean Square Error Calculation on Test Data:
            mse = mean_squared_error(realVals, predictedVals)
            rmse = math.sqrt(mse)
            rmse = round(rmse, 2)

            # Mean Absolute Error Calculation on Test Data:
            mae = mean_absolute_error(realVals, predictedVals)
            mae = round(mae, 2)

            def MAPE(realVals, predictedVals):
                realVals, predictedVals = np.array(realVals), np.array(predictedVals)
                return np.mean(np.abs((realVals - predictedVals) / np.maximum(np.ones(len(realVals)), np.abs(realVals)))) * 100

            # Mean Absolute Error percentage Calculation on Test Data:
            mape = MAPE(realVals, predictedVals)
            mape = round(mape, 2)

            # Accuracy based on the Mean Absolute Error percentage:
            Acc_mape = 100 - mape
            Acc_mape = round(Acc_mape, 2)

            ans.append([comb, combs, rmse, mae, mape, Acc_mape])
            print("SARIMAX Model Parameters & Performance Metrics:")
            print("SARIMAX: ", "comb:",comb," ;combs:",combs," ;RMSE:", rmse ," ;MAE:", mae ," ;MAPE:", mape, " ;Accuracy:", Acc_mape)

    # Find the parameters with minimal MAPE value:
    # Convert into dataframe:
    ans_df = pd.DataFrame(ans, columns=['pdq', 'pdqs', 'RMSE', 'MAE', 'MAPE', 'Accuracy'])

    print("")
    print("ans_df:  ", ans_df)

    # Sort and return top 5 combinations:
    ans_df = ans_df.sort_values(by=['MAPE'], ascending=True)[0:5]
    return ans_df

def test_count_cal(data):
    # Calculation of test samples count:
    print("")
    print("Row Count:",len(data))
    test_count = round(0.12*len(data),0)   # for past 12 months # Original: 15
    #test_count = round(0.06*len(data),0)   # Test Size 6
    test_count = int(test_count)
    print("")
    print("Test Sample Count:", test_count)
    return test_count

def build_model_last_months(data, test_count, c, best_param):
    # Building model with the best parameters to make forecast for the last months:
    data_train = data
    data_train = data_train.drop(data_train.index[len(data) - test_count:len(data) + 1])
    exog_data = data_train['covid']

    smx = sm.tsa.statespace.SARIMAX(
            data_train[c],
            exog=exog_data,
            order=best_param['pdq'].iloc[0],
            seasonal_order=best_param['pdqs'].iloc[0],
            enforce_stationarity=False,
            enforce_invertibility=False,
            measurement_error=True)    # regularization

    model = smx.fit(disp=False)

    # Print output summary:
    print("")
    print("The best model summary:")
    print(model.summary())
    return data_train, exog_data, model

def predictions_last_months(data, test_count, model):
    # Test the best model after auto tuning the last months forecasting:
    # Build exogenous input for test data:
    exog_forecast = data[len(data)-test_count-2:len(data)+1][['covid']]
    print("")
    print("exog_forecast:")
    print(exog_forecast)

    data['forecast']=model.predict(start=len(data)-test_count,end=len(data)+1, exog=exog_forecast, dynamic=True)
    prediction1 = data.forecast.tail(test_count)
    prediction1 = round(prediction1,0)
    return exog_forecast, data, prediction1

def predic_real_last_months(data, test_count):
    # Last months real and prediction values for SARIMAX:
    realVals = data.Task_Cost.tail(test_count)
    predictedVals = data.forecast.tail(test_count)
    print("")
    print("realVals:")
    print(realVals)
    print("")
    print("predictedVals:")
    print(predictedVals)
    print("")
    return realVals, predictedVals

def data_prep_15months_forecast(df, c):
    # Data Preparation for SARIMAX Algorithms:
    # Main time series:
    data = df
    ts = data[c]

    # Making a NAN value future dataset:
    pred_date=[data.index[-1]+ DateOffset(months=x)for x in range(0,16)]

    # Giving similar names to columns:
    pred_date=pd.DataFrame(index=pred_date[1:],columns=data.columns)
    print("")
    print("pred_date:")
    print(pred_date)

    data1 = data
    data1=pd.concat([data1,pred_date])

    # Addition of exogenous input:
    data['covid'] = COVID
    #data1['covid'] = COVID1  # for adding exog for forecast values to Aug. 2023 data
    print("")
    print("")
    print("data dataframe with covid factor:")
    #print(data)
    print(data1)

    return data, data1, pred_date, ts

def build_model_15months(data, data1, model):
    # Ensure exogenous data is numeric and clean
    exog_forecast = data1[['covid']].iloc[-27:].copy()  # 28 Adjust to correctly align the last known data point and forecast period
    exog_forecast = exog_forecast.astype(float)  # Convert to float to avoid data type issues
    exog_forecast = exog_forecast.fillna(method='ffill').fillna(method='bfill')  # Handle any NaN values

    # Print exogenous data for verification
    print("\nExog_forecast:")
    print(exog_forecast)

    # Prepare the forecasting indices
    start = len(data)
    end = len(data) + 14  # Forecast 15 periods ahead

    try:
        # Predict using the SARIMAX model with prepared exogenous variables
        data1['forecast'] = None  # Initialize the column to store forecasts
        forecast_values = model.predict(start=start, end=end, exog=exog_forecast, dynamic=True)
        data1.loc[start:start+15, 'forecast'] = forecast_values  # Assigning forecast values

        # Post-processing for the forecast output
        prediction = data1['forecast'].tail(15)
        if prediction.empty:
            print("Prediction is empty. Check model and exog inputs.")
            prediction = pd.Series(index=range(15))  # Create a Series with 15 empty indices
        else:
            prediction = prediction.fillna(prediction.mean())  # Fill NaNs with the mean of the prediction
        prediction = prediction.round(2)

    except Exception as e:
        print("Error during prediction:", e)
        prediction = pd.Series(index=range(15))  # Ensure prediction is not None even in case of an error

    return data1, exog_forecast, prediction

"""
def build_model_15months(data, data1, model):
    # Building model with the best parameters to make forecast for the next 12 months:

    # Build exogenous input for test data:
    #exog_forecast = data[len(data)-20:len(data)+1][['covid']]
    #exog_forecast = data[len(data)-21:len(data)+1][['covid']] # Updated for June 2022 data
    #exog_forecast = data1[len(data1)-21:len(data1)+1][['covid']] # Test Size 3,Updated for adding exog for forecast values to Aug. 2023 data
    exog_forecast = data1[len(data1)-28:len(data1)+1][['covid']] # Test Size 3,Updated for adding exog for forecast values to Aug. 2023 data #27
    #exog_forecast = data1[len(data1)-22:len(data1)+1][['covid']] # Test Size 4, Updated for adding exog for forecast values to Aug. 2023 data
    print("")
    print("exog_forecast:")
    print(exog_forecast)

    data1['forecast'] = model.predict(start = len(data), end = len(data)+15, exog=exog_forecast, dynamic= True) #15
    #data1['forecast'] = model.predict(start = len(data), end = len(data)+15, dynamic= True) #15

    #data1['forecast'] = model.predict(start = len(data), end = len(data)+17, exog=exog_forecast, dynamic= True) # Updated for adding exog for forecast values to Aug. 2023 data

    prediction = data1.forecast.tail(15)
    prediction = round(prediction, 0)   # Updated for adding exog for forecast values to Aug. 2023 data

    return data1, exog_forecast, prediction

"""
