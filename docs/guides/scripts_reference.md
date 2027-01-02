# Command-line reference

> [!NOTE]
> Reference for the local workflow scripts. See [Notation and Glossary](../technical/notation.md) for terminology.

## Master Script

### `run_all.py`

Runs all orchestrators sequentially, each to its own `output/` subfolder.

```bash
uv run python scripts/run_all.py                    # Run all
uv run python scripts/run_all.py --skip forecast     # Skip forecast
uv run python scripts/run_all.py --only synthetic multi_series  # Selected only
uv run python scripts/run_all.py --only synthetic multi_series --dry-run # Preview independent steps
uv run python scripts/run_all.py -o output --log-level DEBUG
```

`--only` requires at least one recognized script name. An unknown name
causes a usage error before any output is created. The selected scripts
run in the listed order without adding dependencies. Include `synthetic`
before `validation`, `descriptive`, `analysis`, `forecast`, or `pipeline`
when the expected synthetic CSV is absent.

`--dry-run` writes the report and creates selected output directories
without launching child commands. When a selected dependency has only
been previewed, its dependents are skipped. A run that skips dependents
this way exits with status 1.

**Output**: Per-script subfolders and the `output/run_all_report.json`
master report.

---

## Generation

### `run_synthetic.py`

```bash
# List available generators
uv run python scripts/run_synthetic.py --list

# Daily series
mkdir -p output
uv run python scripts/run_synthetic.py --type daily --n 365 -o output/daily.csv

# Configurable complex series
uv run python scripts/run_synthetic.py --type configurable --n 500 \
    --trend 0.3 --seasonal-period 12 --seasonal-amplitude 8 \
    --noise-std 2.0 --gap-fraction 0.05 --outlier-fraction 0.02

# Random walk
uv run python scripts/run_synthetic.py --type random_walk --n 200
```

| Flag | Default | Description |
| --- | --- | --- |
| `--type` | `daily` | Generator name (see `--list`) |
| `--n` | `365` | Number of observations |
| `--start` | `2023-01-01` | Start date |
| `--seed` | `42` | Random seed |
| `--output` | `output/synthetic_<type>.csv` | An explicit CSV path needs an existing parent directory. Without `--output`, `--output-dir` selects the directory to create. |
| `--trend` | `0.1` | Trend slope |
| `--seasonal-period` | auto | Seasonal period |
| `--seasonal-amplitude` | `0.0` | Seasonal amplitude |
| `--noise-std` | `1.0` | Noise standard deviation |
| `--gap-fraction` | `0.0` | Fraction of missing values |
| `--outlier-fraction` | `0.0` | Fraction of outliers |

---

## Analysis

### `run_validation.py`

```bash
uv run python scripts/run_validation.py -i data.csv -o validation.json
uv run python scripts/run_validation.py -i data.csv --column temperature
```

### `run_descriptive.py`

```bash
uv run python scripts/run_descriptive.py -i data.csv -o stats.json
uv run python scripts/run_descriptive.py -i data.csv --nlags 30 --rolling-window 12
```

### `run_analysis.py`

```bash
uv run python scripts/run_analysis.py -i data.csv --seasonal-period 12 -o output/analysis
uv run python scripts/run_analysis.py -i data.csv --nlags 30 --rolling-window 12 --no-plots
```

---

## Forecasting

### `run_forecast.py`

```bash
uv run python scripts/run_forecast.py -i data.csv -m theta -H 30 --test-size 30
uv run python scripts/run_forecast.py -i data.csv -m auto_arima -H 24 --output forecast.json
```

Auto-imputes NaN and infers `DatetimeIndex.freq` before fitting. The script
uses `naive` when neither model flag is supplied.

| Flag | Default | Description |
| --- | --- | --- |
| `--model` | unset | Single forecaster name |
| `--models` | unset | Space-separated forecaster names that override `--model` |
| `--horizon` | `12` | Forecast steps |
| `--test-size` | none | Hold-out for evaluation |

---

## Pipeline

### `run_pipeline.py`

```bash
uv run python scripts/run_pipeline.py -i data.csv -o output/
uv run python scripts/run_pipeline.py -i data.csv -c config.yaml --output-dir output/
```

### `run_end_to_end.py`

Full pipeline: generate → validate → stats → train → evaluate → visualize.

```bash
uv run python scripts/run_end_to_end.py --type daily --n 365 \
    --models naive theta exp_smoothing --ensemble \
    --horizon 30 -o output/e2e

uv run python scripts/run_end_to_end.py --type configurable --n 500 \
    --trend 0.3 --seasonal-period 12 --seasonal-amplitude 8 \
    --models naive theta --no-plots -o output/e2e
```

| Flag | Default | Description |
| --- | --- | --- |
| `--type` | `daily` | Generator name |
| `--models` | `naive theta` | Space-separated model names |
| `--ensemble` | off | Also run ensemble of models |
| `--no-plots` | off | Skip visualization |
| `--test-fraction` | `0.15` | Test set fraction |

The generated `e2e_report.json` records the generator's `seed` and the actual
`holdout_size` after applying the horizon limit to the requested test fraction.

---

## Multi-Series Coordination

### `run_multi_series.py`

Generates multiple series with different frequencies and overlaps, harmonizes them, computes cross-correlations, and forecasts each independently.

```bash
uv run python scripts/run_multi_series.py -o output/multi
uv run python scripts/run_multi_series.py --n-series 4 --harmonize-freq D --models naive theta
```

| Flag | Default | Description |
| --- | --- | --- |
| `--n-series` | Preset series | Number of custom series to generate |
| `--harmonize-freq` | `D` | Frequency to harmonize to (D, W, MS, etc.) |
| `--models` | `naive theta` | Space-separated model names |
| `--horizon` | `14` | Forecast horizon |
| `--test-fraction` | `0.15` | Test set fraction |

## Reports and plots

`run_pipeline.py` writes `pipeline_result.json` and `pipeline_summary.json`.
The summary counts validation, description, statistical testing and transformation
once each when they return. Forecasting adds one stage if a model returns predictions
on the original scale. Evaluation adds one if at least one holdout metric is finite.
Thus `stages_completed` reaches five without a holdout and six with successful
evaluation. Per-model messages and failures remain in `log`.

`run_analysis.py` writes `analysis_report.json`, and `run_multi_series.py`
writes input CSVs and `multi_series_report.json`. With an output directory,
`run_forecast.py` writes `forecast_results.json` unless `--output` overrides
the JSON path. Plot generation depends on the script, the data, and whether
plotting is enabled. The [manuscript walkthrough](../rendering.md) documents
the outputs from one complete demo.

## Manuscript fixture

Run [`run_manuscript_demo.py`](../../scripts/run_manuscript_demo.py) after
installing the locked development dependencies described in the
[rendering guide](../rendering.md). It runs the end-to-end pipeline on 90
seeded daily observations with the naive forecaster and stages the report,
holdout plot, and figure registry under `output/`. The script also keeps
the synthetic CSV, diagnostic plots, and report under `output/demo/`.

```bash
uv run --no-sync --python 3.14 python scripts/run_manuscript_demo.py
```

Pass `--output-dir PATH` to stage the same files in a separate directory.
The documented Template command reads the default `output/` tree.
