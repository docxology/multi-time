"""
Forecasting interface wrapping sktime forecasters.

Facade module re-exporting from focused sub-modules for backward compatibility.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sktime.forecasting.base import BaseForecaster

from multi_time.modeling.registry import (
    FORECASTER_REGISTRY,
    create_forecaster,
)
from multi_time.modeling.ensemble import create_ensemble
from multi_time.modeling.evaluation import evaluate_forecaster, tune_forecaster

logger = logging.getLogger(__name__)


def _resolve_exogenous(
    y: pd.Series,
    X: pd.DataFrame | None,
    X_future: pd.DataFrame | None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Resolve training and future exogenous feature matrices.

    Args:
        y: Training time series.
        X: Exogenous features for fitting. If ``X_future`` is omitted and ``X``
           contains rows beyond ``y`` (a combined training + future frame), the
           trailing rows are used as future features.
        X_future: Exogenous features for the forecast horizon.

    Returns:
        Tuple of (X_train, X_future).

    Raises:
        ValueError: If a combined ``X`` does not start with ``y``'s index.
    """
    if X is None:
        return None, X_future
    if X_future is not None:
        return X, X_future
    if len(X) > len(y):
        if not X.index[: len(y)].equals(y.index):
            raise ValueError(
                "Exogenous X has more rows than y_train, so it is treated as a "
                "combined training+future frame; its first len(y_train) rows must "
                "match y_train.index."
            )
        return X.iloc[: len(y)], X.iloc[len(y) :]
    return X, None


def run_forecast(
    forecaster: BaseForecaster,
    y_train: pd.Series,
    fh: int | list[int] | np.ndarray = 12,
    X: pd.DataFrame | None = None,
    X_future: pd.DataFrame | None = None,
) -> pd.Series:
    """Fit a forecaster and generate predictions.

    Args:
        forecaster: Configured sktime forecaster.
        y_train: Training time series.
        fh: Forecast horizon (int for range, list for specific steps).
        X: Optional exogenous variables for fitting, indexed by ``y_train``.
        X_future: Optional exogenous variables for the forecast horizon. If
            omitted and ``X`` extends beyond ``y_train``, the trailing rows are
            used as future features.

    Returns:
        Predicted values as pandas Series.
    """
    if isinstance(fh, int):
        fh_array = np.arange(1, fh + 1)
    else:
        fh_array = np.array(fh)

    X_train, X_future = _resolve_exogenous(y_train, X, X_future)
    forecaster.fit(y_train, X=X_train, fh=fh_array)
    predictions = forecaster.predict(fh=fh_array, X=X_future)

    logger.info(
        "Forecast complete: model=%s, horizon=%d, predictions=%d",
        type(forecaster).__name__,
        len(fh_array),
        len(predictions),
    )
    return predictions


__all__ = [
    "FORECASTER_REGISTRY",
    "create_forecaster",
    "create_ensemble",
    "run_forecast",
    "evaluate_forecaster",
    "tune_forecaster",
]
