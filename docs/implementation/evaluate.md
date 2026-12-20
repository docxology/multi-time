# multi_time.evaluate

**Forecast Evaluation Metrics**

## Exports

| Symbol | Type | Description |
| --- | --- | --- |
| `compute_metric` | `(y_true, y_pred, metric_name, y_train=None, **kwargs) → float` | Single metric |
| `evaluate_forecast` | `(y_true, y_pred, metrics_list=None, y_train=None) → dict[str, float]` | Multi-metric evaluation |
| `compute_rmse` | `(y_true, y_pred) → float` | Root Mean Squared Error |
| `list_available_metrics` | `() → list[str]` | List registered metric names |
| `METRIC_REGISTRY` | `dict[str, type]` | Metric classes instantiated by `compute_metric` |

## Metric Registry

```python
METRIC_REGISTRY = {
    "mae":   MeanAbsoluteError,                 # Mean Absolute Error
    "mse":   MeanSquaredError,                  # Mean Squared Error
    "mape":  MeanAbsolutePercentageError,       # Mean Absolute Percentage Error
    "mdape": MedianAbsolutePercentageError,     # Median Absolute Percentage Error
}
# Added when sktime exposes them: "mase" (MeanAbsoluteScaledError),
# "rmsse" (MeanSquaredScaledError with square_root=True)
```

`evaluate_forecast` uses `["mae", "mse", "mape"]` when `metrics_list` is
omitted or `None`. An explicit empty list returns `{}`.

The wrappers pass actuals and forecasts to sktime, along with training
values for scaled metrics. Align actuals and forecasts before calling.
sktime applies the selected metric’s input requirements, and MAE can compare
equal-length series positionally even when their index labels differ.

`compute_metric` raises `ValueError` for an unknown name or missing training
series for a scaled metric. `evaluate_forecast` logs failed metrics and
records `NaN` per failed name. See the [evaluation module notes](../modules/evaluate.md#notes)
for zero-actual percentage metrics and short training series. `compute_rmse`
wraps mean squared error with its square-root option.

## Output Schema

```python
evaluate_forecast(y_true, y_pred, metrics_list=["mae", "mse", "mape"]) → {
    "mae": 1.234,
    "mse": 1.567,
    "mape": 0.034,
}
```

## Usage

```python
from multi_time.evaluate import evaluate_forecast, compute_metric

# Multi-metric
metrics = evaluate_forecast(y_test, predictions, metrics_list=["mae", "mse", "mape"])
print(f"MAE: {metrics['mae']:.4f}, MSE: {metrics['mse']:.4f}")

# Single metric
mae = compute_metric(y_test, predictions, "mae")
```
