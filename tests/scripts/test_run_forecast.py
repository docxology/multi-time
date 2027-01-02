"""Integration tests for scripts/run_forecast.py."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "run_forecast.py"


def _write_input(tmp_path: Path, name: str, values: np.ndarray, freq: str = "D") -> Path:
    dates = pd.date_range("2023-01-01", periods=len(values), freq=freq)
    path = tmp_path / name
    pd.DataFrame({"date": dates, "value": values}).to_csv(path, index=False)
    return path


def _run(*args: str):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )


def test_test_size_forecasts_full_holdout(tmp_path):
    csv_path = _write_input(tmp_path, "series.csv", np.arange(50, dtype=float))
    out_dir = tmp_path / "fresh" / "out"

    completed = _run(
        "-i", str(csv_path), "--model", "naive", "--horizon", "5",
        "--test-size", "20", "--no-plots", "-o", str(out_dir),
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads((out_dir / "forecast_results.json").read_text())
    assert report["requested_holdout_size"] == 20
    assert report["forecast_horizon"] == 20
    assert report["evaluated_observations"] == 20
    assert len(report["predictions"]["naive"]) == 20
    assert report["models"]["naive"]["mae"] == pytest.approx(10.5)


@pytest.mark.parametrize("test_size", [1, 2])
def test_short_datetime_holdout_is_fully_evaluated(tmp_path, test_size):
    csv_path = _write_input(tmp_path, "series.csv", np.arange(12, dtype=float))
    out_dir = tmp_path / "out"

    completed = _run(
        "-i", str(csv_path), "--model", "naive", "--test-size", str(test_size),
        "--no-plots", "-o", str(out_dir),
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads((out_dir / "forecast_results.json").read_text())
    assert report["requested_holdout_size"] == test_size
    assert report["forecast_horizon"] == test_size
    assert report["evaluated_observations"] == test_size
    assert len(report["predictions"]["naive"]) == test_size
    assert report["models"]["naive"]["mae"] == pytest.approx((test_size + 1) / 2)


@pytest.mark.parametrize(
    ("start", "periods", "last"),
    [
        ("2023-01-02 09:00", 4, "2023-01-03 05:00"),
        ("2262-04-10 00:00:00.000000001", 20, "2262-04-11 12:00:00.000000001"),
    ],
)
def test_short_irregular_holdout_keeps_matching_dates(tmp_path, start, periods, last):
    csv_path = tmp_path / "series.csv"
    dates = pd.date_range(start, periods=periods, freq="h").append(pd.DatetimeIndex([last]))
    pd.DataFrame({"date": dates, "value": np.arange(len(dates), dtype=float)}).to_csv(
        csv_path, index=False
    )
    out_dir = tmp_path / "out"

    completed = _run(
        "-i", str(csv_path), "--model", "naive", "--test-size", "2",
        "--no-plots", "-o", str(out_dir),
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads((out_dir / "forecast_results.json").read_text())
    assert report["forecast_horizon"] == 2
    assert report["evaluated_observations"] == 1


@pytest.mark.parametrize("test_size", ["0", "-5", "50"])
def test_invalid_test_size_is_rejected(tmp_path, test_size):
    csv_path = _write_input(tmp_path, "series.csv", np.arange(50, dtype=float))

    completed = _run(
        "-i", str(csv_path), "--model", "naive",
        "--test-size", test_size, "--no-plots",
    )

    assert completed.returncode != 0
    assert "--test-size" in completed.stdout + completed.stderr


def test_summary_table_matches_configured_metrics(tmp_path):
    csv_path = _write_input(tmp_path, "series.csv", np.arange(50, dtype=float))
    config_path = tmp_path / "config.yaml"
    config_path.write_text("metrics: [mase]\n", encoding="utf-8")

    completed = _run(
        "-i", str(csv_path), "-c", str(config_path), "--model", "naive",
        "--test-size", "10", "--no-plots", "-o", str(tmp_path / "out"),
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads((tmp_path / "out" / "forecast_results.json").read_text())
    assert math.isfinite(report["models"]["naive"]["mase"])
    assert "rmse" not in report["models"]["naive"]

    lines = completed.stdout.splitlines()
    headings = next(line.split() for line in lines if line.startswith(" Model"))
    assert headings == ["Model", "MASE"]


def test_imputation_is_fit_on_training_split_only(tmp_path):
    values = 10.0 + 2.0 * np.arange(60)
    values[5] = np.nan
    csv_train = _write_input(tmp_path, "train.csv", values)

    perturbed = values.copy()
    perturbed[-10:] += 1000.0
    csv_perturbed = _write_input(tmp_path, "perturbed.csv", perturbed)

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    for csv_path, out_dir in ((csv_train, out_a), (csv_perturbed, out_b)):
        completed = _run(
            "-i", str(csv_path), "--model", "theta", "--test-size", "10",
            "--no-plots", "-o", str(out_dir),
        )
        assert completed.returncode == 0, completed.stderr

    report_a = json.loads((out_a / "forecast_results.json").read_text())
    report_b = json.loads((out_b / "forecast_results.json").read_text())
    preds_a = report_a["predictions"]["theta"]
    preds_b = report_b["predictions"]["theta"]
    assert preds_a.keys() == preds_b.keys()
    assert list(preds_a.values()) == pytest.approx(list(preds_b.values()))
