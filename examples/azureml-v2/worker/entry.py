"""Azure ML parallel worker hooks for file-based mini-batches."""

import json
import logging
from pathlib import Path

import numpy as np

from forecast import evaluate_and_forecast
from series import load_history

LOGGER = logging.getLogger(__name__)


def init():
    """Azure ML calls this once per worker process."""
    logging.basicConfig(level=logging.INFO)


def run(mini_batch):
    """Return one JSON record per input file so Azure ML can count successes."""
    rows = []
    for filename in mini_batch:
        path = Path(filename)
        LOGGER.info("Forecasting %s", path.name)
        result = evaluate_and_forecast(load_history(path))
        rows.append(json.dumps({"fleet": path.stem, **result}, allow_nan=False))
    return np.asarray(rows, dtype=str)
