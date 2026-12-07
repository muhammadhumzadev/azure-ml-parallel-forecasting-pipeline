"""Read and validate one fleet's monthly history."""

from pathlib import Path

import numpy as np
import pandas as pd

MIN_MONTHS = 36


def load_history(path: Path) -> pd.Series:
    frame = pd.read_csv(path, usecols=["month", "cost"])
    months = pd.to_datetime(frame["month"], format="%Y-%m-%d")
    values = pd.to_numeric(frame["cost"], errors="raise")
    history = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(months)).sort_index()
    if len(history) < MIN_MONTHS:
        raise ValueError(f"{path.name} needs at least {MIN_MONTHS} months")
    if not np.isfinite(history.to_numpy()).all() or (history < 0).any():
        raise ValueError(f"{path.name} costs must be finite and nonnegative")

    expected = pd.date_range(history.index[0], periods=len(history), freq="MS")
    if not history.index.equals(expected):
        raise ValueError(f"{path.name} must contain one row per consecutive month start")
    return history.asfreq("MS")
