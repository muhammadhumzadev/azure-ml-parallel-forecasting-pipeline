# Forecast metrics

Each record describes one SARIMAX model for a fleet and vehicle system. The output includes the model orders, holdout metrics, and forecast values for the next 15 months.

| Field | Meaning |
| --- | --- |
| `pdq`, `pdqs` | Non-seasonal and seasonal SARIMAX orders |
| `MAE` | Mean absolute error in the same units as the input costs |
| `RMSE` | Root mean squared error in the same units as the input costs |
| `MAPE` | Mean absolute percentage error |
| `Accuracy` | The original workflow's derived score, calculated as 100 minus MAPE |
| `Month1` through `Month15` | Cost forecasts by month |

For a synthetic example, suppose Fleet 1 has observed costs of 100 and 120 and the model predicts 110 and 110. The MAE and RMSE are both 10 cost units, and the MAPE is about 9.17%. These invented values illustrate the metrics.
