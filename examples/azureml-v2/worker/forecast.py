"""Fit a seasonal SARIMAX model and evaluate it on a chronological holdout."""

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

HOLDOUT_MONTHS = 6
FORECAST_MONTHS = 6


def predict(history: pd.Series, months: int) -> pd.Series:
    model = SARIMAX(
        history,
        order=(1, 0, 0),
        seasonal_order=(0, 1, 0, 12),
        trend="c",
    )
    result = model.fit(disp=False)
    if not result.mle_retvals["converged"]:
        raise RuntimeError("SARIMAX fit did not converge")
    return result.forecast(steps=months).clip(lower=0)


def evaluate_and_forecast(history: pd.Series) -> dict:
    training = history.iloc[:-HOLDOUT_MONTHS]
    holdout = history.iloc[-HOLDOUT_MONTHS:]
    predicted = predict(training, HOLDOUT_MONTHS)
    forecasts = predict(history, FORECAST_MONTHS)
    return {
        "history_months": len(history),
        "holdout_months": HOLDOUT_MONTHS,
        "holdout_mae": round(float((holdout - predicted).abs().mean()), 2),
        "forecast": [
            {"month": month.date().isoformat(), "cost": round(float(cost), 2)}
            for month, cost in forecasts.items()
        ],
    }
