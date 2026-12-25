# multi_time.validate

**Validation + Frequency Detection + Patchiness Analysis**

## Exports

| Symbol | Type | Description |
| --- | --- | --- |
| `validate_series` | `(pd.Series) → ValidationResult` | Data quality check |
| `detect_frequency` | `(pd.Series) → dict` | Infer frequency + regularity |
| `assess_patchiness` | `(pd.Series) → PatchinessResult` | Gap analysis |
| `harmonize_frequencies` | `(list[pd.Series], target_freq) → list[pd.Series]` | Resample to common freq |
| `ValidationResult` | `dataclass` | Typed validation output |
| `PatchinessResult` | `dataclass` | Typed patchiness output |

## Schema: ValidationResult

```python
@dataclass
class ValidationResult:
    is_valid: bool               # False if major issues found
    n_observations: int
    n_missing: int
    missing_pct: float           # 0.0 to 100.0
    is_monotonic: bool           # Index strictly increasing
    has_duplicates: bool         # Duplicate timestamps
    dtype: str                   # e.g. 'float64'
    index_type: str              # e.g. 'DatetimeIndex'
    warnings: list[str]          # Human-readable warnings
    errors: list[str]            # Human-readable errors

    def to_dict(self) -> dict[str, Any]: ...
```

## Schema: PatchinessResult

```python
@dataclass
class PatchinessResult:
    n_gaps: int                  # Number of contiguous gap regions
    total_missing_periods: int   # Total missing periods across gaps
    gap_sizes: list[int]         # Individual gap sizes in periods
    longest_gap: int             # Largest gap
    mean_gap_size: float         # Average gap length
    gap_locations: list[tuple[Any, Any]]  # (start, end) timestamps for each gap
    patchiness_score: float      # 0.0 to 1.0 (missing periods / grid length)
    error: str | None            # Set when gap analysis could not run

    def to_dict(self) -> dict[str, Any]: ...
```

## Frequency Detection Output

```python
detect_frequency(data) → {
    "inferred_freq": "D",            # pandas offset alias (D, h, W, MS, etc.)
    "is_regular": True,              # All deltas consistent
    "median_delta": "1 days 00:00:00",
    "min_delta": "1 days 00:00:00",
    "max_delta": "1 days 00:00:00",
    "delta_std": "0 days 00:00:00",
}
```

## Usage

```python
from multi_time.validate import validate_series, detect_frequency, assess_patchiness

data = pd.Series(...)
val = validate_series(data)
if not val.is_valid:
    print(f"Errors: {val.errors}")

freq = detect_frequency(data)
print(f"Frequency: {freq['inferred_freq']}, Regular: {freq['is_regular']}")

patchiness = assess_patchiness(data)
print(f"Gaps: {patchiness.n_gaps}, Score: {patchiness.patchiness_score:.1%}")
```
