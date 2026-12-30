"""Integration tests for scripts/run_pipeline.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "run_pipeline.py"


def _write_inputs(tmp_path: Path, horizon: int = 5) -> tuple[Path, Path]:
    dates = pd.date_range("2023-01-01", periods=50, freq="D")
    values = np.linspace(10.0, 60.0, 50)
    csv_path = tmp_path / "series.csv"
    pd.DataFrame({"date": dates, "value": values}).to_csv(csv_path, index=False)

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"models: [naive, poly_trend]\nforecast_horizon: {horizon}\nmetrics: [mae]\n",
        encoding="utf-8",
    )
    return csv_path, config_path


def _run(csv_path: Path, config_path: Path, out_dir: Path, *extra: str):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "-i",
            str(csv_path),
            "-c",
            str(config_path),
            "-o",
            str(out_dir),
            *extra,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )


def test_test_size_covers_full_holdout_and_renders_plots(tmp_path):
    csv_path, config_path = _write_inputs(tmp_path, horizon=5)
    out_dir = tmp_path / "out"

    completed = _run(csv_path, config_path, out_dir, "--test-size", "20")

    assert completed.returncode == 0, completed.stderr

    summary = json.loads((out_dir / "pipeline_summary.json").read_text())
    assert summary["stages_completed"] == 6
    assert summary["requested_holdout_size"] == 20
    assert summary["forecast_horizon"] == 20
    assert summary["evaluated_observations"] == 20
    assert "mae" in summary["evaluation"]["naive"]

    assert (out_dir / "forecast.png").exists()
    assert (out_dir / "model_comparison.png").exists()


def test_summary_counts_forecasting_once_without_holdout(tmp_path: Path) -> None:
    csv_path, config_path = _write_inputs(tmp_path)
    config_path.write_text("models: [naive, unknown_model]\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    completed = _run(csv_path, config_path, out_dir, "--no-plots")

    assert completed.returncode == 0, completed.stderr
    summary = json.loads((out_dir / "pipeline_summary.json").read_text())
    assert any("unknown_model" in entry for entry in summary["log"])
    assert summary["stages_completed"] == 5
    assert summary["models_evaluated"] == []


def test_invalid_test_size_is_rejected(tmp_path):
    csv_path, config_path = _write_inputs(tmp_path)
    out_dir = tmp_path / "out"

    completed = _run(csv_path, config_path, out_dir, "--test-size", "60")

    assert completed.returncode != 0
