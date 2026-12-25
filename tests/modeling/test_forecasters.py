"""Tests for multi_time.modeling subpackage — forecasters."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from multi_time.modeling import (
    create_forecaster,
    create_ensemble,
    run_forecast,
    evaluate_forecaster,
    FORECASTER_REGISTRY,
)


class TestCreateForecaster:
    """Tests for create_forecaster factory."""

    def test_create_naive(self):
        f = create_forecaster("naive")
        assert f is not None

    def test_create_exp_smoothing(self):
        f = create_forecaster("exp_smoothing", sp=12)
        assert f is not None

    def test_create_theta(self):
        f = create_forecaster("theta")
        assert f is not None

    def test_create_poly_trend(self):
        f = create_forecaster("poly_trend", degree=2)
        assert f is not None

    def test_create_sarimax(self):
        f = create_forecaster("sarimax")
        assert f is not None

    def test_unknown_forecaster_raises(self):
        with pytest.raises(ValueError, match="Unknown forecaster"):
            create_forecaster("nonexistent")

    def test_registry_has_expected_keys(self):
        expected = {"naive", "exp_smoothing", "theta", "poly_trend", "auto_arima", "sarimax"}
        assert expected == set(FORECASTER_REGISTRY.keys())

    def test_auto_arima_falls_back_when_pmdarima_missing(self, daily_series):
        import importlib.util

        f = create_forecaster("auto_arima")
        if importlib.util.find_spec("pmdarima") is None:
            from sktime.forecasting.exp_smoothing import ExponentialSmoothing

            assert isinstance(f, ExponentialSmoothing)
            preds = run_forecast(f, daily_series, fh=3)
            assert len(preds) == 3
        else:
            from sktime.forecasting.arima import AutoARIMA

            assert isinstance(f, AutoARIMA)


class TestRunForecast:
    """Tests for run_forecast."""

    def test_naive_forecast(self, daily_series):
        f = create_forecaster("naive")
        preds = run_forecast(f, daily_series, fh=5)
        assert len(preds) == 5
        assert not preds.isna().any()

    def test_exp_smoothing_forecast(self, daily_series):
        f = create_forecaster("exp_smoothing", sp=1, seasonal=None, trend="add")
        preds = run_forecast(f, daily_series, fh=6)
        assert len(preds) == 6

    def test_theta_forecast(self, daily_series):
        f = create_forecaster("theta")
        preds = run_forecast(f, daily_series, fh=10)
        assert len(preds) == 10

    def test_poly_trend_forecast(self, daily_series):
        f = create_forecaster("poly_trend")
        preds = run_forecast(f, daily_series, fh=5)
        assert len(preds) == 5

    def test_forecast_with_list_fh(self, daily_series):
        f = create_forecaster("naive")
        preds = run_forecast(f, daily_series, fh=[1, 2, 3])
        assert len(preds) == 3


class TestCreateEnsemble:
    """Tests for create_ensemble."""

    def test_basic_ensemble(self, daily_series):
        ensemble = create_ensemble(["naive", "theta"])
        preds = run_forecast(ensemble, daily_series, fh=5)
        assert len(preds) == 5

    def test_ensemble_with_params(self, daily_series):
        ensemble = create_ensemble([
            "naive",
            ("poly_trend", {"degree": 1}),
        ])
        preds = run_forecast(ensemble, daily_series, fh=3)
        assert len(preds) == 3


class TestEvaluateForecaster:
    """Tests for evaluate_forecaster."""

    def test_evaluation_returns_dataframe(self, daily_series):
        f = create_forecaster("naive")
        result = evaluate_forecaster(f, daily_series, initial_window=50, fh=1)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0


class TestExogenousFeatures:
    """Tests for training and future exogenous features."""

    def _exogenous_frame(self):
        np.random.seed(300)
        n = 60
        index = pd.date_range("2022-01-01", periods=n, freq="D")
        exog = np.sin(np.arange(n) / 6.0)
        series = pd.Series(20.0 + 3.0 * exog + np.random.normal(0, 0.2, n), index=index)
        X_train = pd.DataFrame({"exog": exog}, index=index)
        horizon = 5
        future_index = pd.date_range(
            index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
        )
        X_future = pd.DataFrame(
            {"exog": np.sin(np.arange(n, n + horizon) / 6.0)}, index=future_index
        )
        return series, X_train, X_future

    def test_separate_training_and_future_features(self):
        series, X_train, X_future = self._exogenous_frame()
        forecaster = create_forecaster("sarimax")
        preds = run_forecast(
            forecaster, series, fh=len(X_future), X=X_train, X_future=X_future
        )

        assert len(preds) == len(X_future)
        assert list(preds.index) == list(X_future.index)
        assert not preds.isna().any()

    def test_combined_exogenous_frame_is_split(self):
        series, X_train, X_future = self._exogenous_frame()
        combined = pd.concat([X_train, X_future])
        forecaster = create_forecaster("sarimax")
        preds = run_forecast(
            forecaster, series, fh=len(X_future), X=combined
        )

        assert len(preds) == len(X_future)
        assert list(preds.index) == list(X_future.index)
