# 🎯 Schema and API Design

> [!NOTE]
> Data contracts, input/output schemas, and extension points for `multi-time`. Verify parameters in [Notation and Glossary](notation.md).

## Input Data Contracts

### Series Input

All functions accepting time series data expect:

```text
pandas.Series with:
  - DatetimeIndex (monotonic preferred)
  - Numeric dtype (float64 or int64)
  - Name attribute (optional but recommended)
```

### DataFrame Input

Multivariate functions accept:

```text
pandas.DataFrame with:
  - DatetimeIndex
  - One or more numeric columns
```

### CSV Format

```csv
date,value,volume
2023-01-01,100.5,1200
2023-01-02,102.3,1350
...
```

Required: first column parseable as datetime. At least one numeric column.

## Output Schemas

### ValidationResult

```json
{
  "is_valid": true,
  "n_observations": 100,
  "n_missing": 0,
  "missing_pct": 0.0,
  "is_monotonic": true,
  "has_duplicates": false,
  "dtype": "float64",
  "errors": [],
  "warnings": []
}
```

### PatchinessResult

```json
{
  "n_gaps": 3,
  "longest_gap": 8,
  "total_missing_periods": 15,
  "patchiness_score": 0.15,
  "gap_locations": [[10, 15], [40, 42], [70, 78]]
}
```

### StatTestResult

```json
{
  "test_name": "Augmented Dickey-Fuller",
  "statistic": -4.23,
  "p_value": 0.001,
  "is_significant": true,
  "interpretation": "Stationary (ADF rejects unit root at α=0.05)",
  "details": {"used_lag": 2, "nobs": 98, "critical_values": {"1%": -3.5, "5%": -2.9, "10%": -2.6}}
}
```

### PipelineResult

```json
{
  "validation": { ... },
  "frequency": { ... },
  "patchiness": { ... },
  "descriptive_stats": { ... },
  "statistical_tests": { ... },
  "evaluation_results": {
    "naive": {"mae": 2.1, "mse": 6.5, "mape": 0.04},
    "theta": {"mae": 1.8, "mse": 5.2, "mape": 0.03}
  },
  "evaluated_observations": 12,
  "pipeline_log": ["[VALIDATE] Starting...", "..."]
}
```

`PipelineResult.forecast_results` and `completed_stages` stay in memory.
`to_dict()` and `save()` serialize the summary, evaluation metrics and log
shown above. The pipeline CLI writes the length of `completed_stages` as
`stages_completed` in the separate `pipeline_summary.json` file.

## Extension Points

### Adding a Forecaster

```python
# In modeling/forecasters.py
FORECASTER_REGISTRY["my_model"] = lambda **kw: MyCustomForecaster(**kw)
```

### Adding a Transformer

```python
# In transform/transformers.py
TRANSFORMER_REGISTRY["my_transform"] = lambda **kw: MyTransformer(**kw)
```

### Adding a Metric

```python
# In evaluate/metrics.py
METRIC_REGISTRY["my_metric"] = MyCustomMetric
```

### Adding a Plot Function

Add to `visualization/plots.py` and re-export in `visualization/__init__.py`.

## Configuration sources

The Python pipeline receives a `MultiTimeConfig` instance. Each CLI decides
how it combines config and argument values. Consult the
[configuration guide](../configuration.md) and the
[script reference](../guides/scripts_reference.md).
