# 🎯 Module: evaluate

> [!NOTE]
> The `multi_time.evaluate` subpackage provides a registry-based interface for computing `sktime.performance_metrics` evaluations. Review [Notation and Glossary](../technical/notation.md) to understand dependencies like `y_train`.

## Module Map

| Module | Functions | Description |
| --- | --- | --- |
| `metrics.py` | `compute_metric`, `evaluate_forecast`, `compute_rmse`, `list_available_metrics` | Metric computation |

## Available Metrics

| Name | `sktime` Metric Class | Formula | Requires `y_train` |
| --- | --- | --- | --- |
| `mae` | `MeanAbsoluteError` | Σ\|y - ŷ\| / n | No |
| `mse` | `MeanSquaredError` | Σ(y - ŷ)² / n | No |
| `mape` | `MeanAbsolutePercentageError` | Σ\|y - ŷ\|/\|y\| / n | No |
| `mdape` | `MedianAbsolutePercentageError` | median(\|y - ŷ\|/\|y\|) | No |
| `mase` | `MeanAbsoluteScaledError` | MAE / in-sample MAE | Yes |
| `rmsse` | `MeanSquaredScaledError` | √(forecast MSE / training baseline MSE), with the denominator floored at machine epsilon | Yes |

The registry imports these classes from
`sktime.performance_metrics.forecasting`. The two scaled metrics are added
when the installed sktime version supplies their classes.

## Usage

```python
from multi_time.evaluate import evaluate_forecast, compute_rmse

# Multiple metrics
metrics = evaluate_forecast(y_true, y_pred, metrics_list=["mae", "mse", "mape"])

# Single metric
rmse = compute_rmse(y_true, y_pred)

# All available
print(list_available_metrics())
```

## Notes

- **Scaled metrics** (`mase`, `rmsse`) require the training series via `y_train`.
  Pass `sp` to `compute_metric` to configure the seasonal lag, and supply more
  than `sp` training observations. The batch helper uses the metric defaults.
- For `rmsse`, the training baseline MSE is the mean squared difference between
  training values `sp` observations apart. The default `sp=1` uses successive
  observations. `compute_metric` sets `square_root=True` for this metric.
- `evaluate_forecast` logs each failed metric at warning level and returns
  `NaN` for that name. The single-metric helper raises `ValueError` for an
  unknown name or a missing `y_train` on a scaled metric.
- Empty actual and forecast series can yield `NaN`. In sktime 1.2.0, with
  one training observation and `sp=2`, `mase` returned `NaN` and `rmsse`
  raised `ValueError` in the single-metric helper.
- By default, `mape` and `mdape` return fractions and floor the absolute
  actual value at float64 machine epsilon before dividing. With a zero
  actual and a nonzero error, the result can be large.
- The registry (`METRIC_REGISTRY`) maps string names to sktime metric classes

## Related Tests

- [Forecast metric tests](../../tests/evaluate/test_metrics.py)
