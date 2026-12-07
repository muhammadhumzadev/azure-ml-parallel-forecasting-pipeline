# Work Orders Cost Forecasting in Monthly Basis
# Auto-tuned Time-Series Forecasting with Exogenous Factors & Outliers Removal
# Autotuning Algorithms (Constants)
# Apr. 2024

# Rev01: Initial Revision

MIN_DATA_POINTS = 24
TOTAL_MONTHS_NUM = 104 # 110 # monthly data for dataset till the end of Feb. 2024;

MAX_ITERATION = 7500  # 5000

# Defining start_date and end_date of the timeseries
start_date = "2015-07-01"
end_date = "2024-02-01"  # Till the end of August 2022

# Exogenous Factors:
COVID = [1] * 104   # 110
