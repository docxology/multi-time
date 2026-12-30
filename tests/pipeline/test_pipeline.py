"""Tests for multi_time.pipeline subpackage."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from multi_time.config import MultiTimeConfig
from multi_time.pipeline import MultiTimePipeline, PipelineResult


class TestPipelineResult:
    """Tests for PipelineResult dataclass."""

    def test_default_empty(self):
        result = PipelineResult()
        assert result.validation == {}
        assert result.pipeline_log == []

    def test_to_dict(self):
        result = PipelineResult()
        result.validation = {"is_valid": True}
        d = result.to_dict()
        assert isinstance(d, dict)
        assert d["validation"]["is_valid"]

    def test_save(self):
        result = PipelineResult()
        result.validation = {"is_valid": True}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "results.json"
            result.save(path)
            assert path.exists()
            with open(path) as f:
                loaded = json.load(f)
            assert loaded["validation"]["is_valid"]


class TestMultiTimePipeline:
    """Tests for MultiTimePipeline."""

    def test_validate_stage(self, daily_series):
        pipeline = MultiTimePipeline()
        result = pipeline.validate(daily_series)
        assert result["is_valid"]
        assert pipeline.result.validation["n_observations"] == 100

    def test_describe_stage(self, daily_series):
        pipeline = MultiTimePipeline()
        summary = pipeline.describe(daily_series)
        assert "descriptive" in summary
        assert summary["descriptive"]["count"] == 100

    def test_test_stage(self, daily_series):
        pipeline = MultiTimePipeline()
        tests = pipeline.test(daily_series)
        assert "stationarity" in tests
        assert "normality" in tests
        assert "seasonality" in tests

    def test_transform_imputes_missing(self, patchy_series):
        pipeline = MultiTimePipeline()
        transformed = pipeline.transform(patchy_series)
        assert transformed.isna().sum() == 0

    def test_forecast_stage(self, daily_series):
        config = MultiTimeConfig(models=["naive"], forecast_horizon=5)
        pipeline = MultiTimePipeline(config=config)
        predictions = pipeline.forecast(daily_series)
        assert "naive" in predictions
        assert len(predictions["naive"]) == 5

    def test_full_pipeline_without_test(self, daily_series):
        config = MultiTimeConfig(
            models=["naive"],
            forecast_horizon=5,
            output_dir="",
        )
        pipeline = MultiTimePipeline(config=config)
        result = pipeline.run(daily_series)
        assert isinstance(result, PipelineResult)
        assert result.validation["is_valid"]
        assert result.descriptive_stats["descriptive"]["count"] == 100
        assert "naive" in result.forecast_results
        assert len(result.pipeline_log) > 0

    def test_full_pipeline_with_test_data(self, daily_series):
        train = daily_series.iloc[:80]
        test = daily_series.iloc[80:]
        config = MultiTimeConfig(
            models=["naive"],
            forecast_horizon=len(test),
            metrics=["mae"],
            output_dir="",
        )
        pipeline = MultiTimePipeline(config=config)
        result = pipeline.run(train, test)
        assert isinstance(result, PipelineResult)

    def test_failed_forecast_and_unavailable_metrics_do_not_count(self, daily_series):
        config = MultiTimeConfig(
            models=["unknown_model"], forecast_horizon=5, metrics=["unknown_metric"], output_dir=""
        )
        pipeline = MultiTimePipeline(config=config)
        train, test = daily_series.iloc[:-5], daily_series.iloc[-5:]
        first = pipeline.run(train, test)
        assert first.completed_stages == ["validate", "describe", "test", "transform"]

        config.models = ["naive"]
        second = pipeline.run(train, test)
        assert np.isnan(second.evaluation_results["naive"]["unknown_metric"])
        assert second.completed_stages == [*first.completed_stages, "forecast"]
        assert "completed_stages" not in second.to_dict()

    def test_pipeline_log_populated(self, daily_series):
        config = MultiTimeConfig(models=["naive"], forecast_horizon=3, output_dir="")
        pipeline = MultiTimePipeline(config=config)
        result = pipeline.run(daily_series)
        assert len(result.pipeline_log) >= 5


class TestTransformedForecastEvaluation:
    """Regression tests for forecasts after a configured target transform."""

    def _linear_series(self) -> pd.Series:
        dates = pd.date_range("2023-01-01", periods=50, freq="D")
        values = 10.0 + 2.0 * np.arange(50)
        return pd.Series(values, index=dates)

    def test_differenced_forecasts_returned_and_evaluated_on_original_scale(self):
        series = self._linear_series()
        train = series.iloc[:48]
        test = series.iloc[48:]
        config = MultiTimeConfig(
            models=["naive"],
            forecast_horizon=len(test),
            metrics=["mae"],
            transform_steps=["difference"],
            output_dir="",
        )
        pipeline = MultiTimePipeline(config=config)
        result = pipeline.run(train, test)

        predictions = pd.Series(result.forecast_results["naive"])
        assert predictions.tolist() == pytest.approx(test.tolist())
        assert result.evaluation_results["naive"]["mae"] == pytest.approx(0.0)
        assert result.evaluated_observations == len(test)

    def test_non_invertible_transform_is_rejected(self, daily_series):
        config = MultiTimeConfig(
            models=["naive"],
            forecast_horizon=3,
            transform_steps=["lag"],
            output_dir="",
        )
        pipeline = MultiTimePipeline(config=config)
        with pytest.raises(ValueError, match="inverted"):
            pipeline.run(daily_series)

    def test_scaled_metric_uses_original_scale_training_history(self):
        from sktime.performance_metrics.forecasting import MeanAbsoluteScaledError

        np.random.seed(7)
        dates = pd.date_range("2023-01-01", periods=50, freq="D")
        values = 10.0 + 2.0 * np.arange(50) + np.random.normal(0, 0.5, 50)
        series = pd.Series(values, index=dates)
        train, test = series.iloc[:48], series.iloc[48:]
        config = MultiTimeConfig(
            models=["naive"],
            forecast_horizon=len(test),
            metrics=["mase"],
            transform_steps=["detrend"],
            output_dir="",
        )
        pipeline = MultiTimePipeline(config=config)
        result = pipeline.run(train, test)

        predictions = pd.Series(result.forecast_results["naive"])
        y_transformed = pipeline.transform(train)
        scorer = MeanAbsoluteScaledError()
        expected = float(scorer(test, predictions, y_train=train))
        transformed_history = float(scorer(test, predictions, y_train=y_transformed))

        assert result.evaluation_results["naive"]["mase"] == pytest.approx(expected)
        assert expected != pytest.approx(transformed_history)
