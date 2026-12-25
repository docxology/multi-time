"""Regression tests for report-only (--no-plots) CLI runs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_csv(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-01", periods=120, freq="D")
    values = 50.0 + 10.0 * np.sin(np.arange(120) * 2 * np.pi / 7) + rng.normal(0, 1, 120)
    path = tmp_path / "series.csv"
    pd.DataFrame({"date": dates, "value": values}).to_csv(path, index=False)
    return path


def _run(script: str, *args: str):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / script), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )


def test_run_analysis_no_plots_writes_report(tmp_path):
    csv_path = _write_csv(tmp_path)
    out_dir = tmp_path / "fresh_analysis"

    completed = _run("run_analysis.py", "-i", str(csv_path), "--no-plots", "-o", str(out_dir))

    assert completed.returncode == 0, completed.stderr
    report = json.loads((out_dir / "analysis_report.json").read_text())
    assert report["acf_pacf"]["nlags"] >= 1


def test_run_validation_no_plots_creates_output_dir(tmp_path):
    csv_path = _write_csv(tmp_path)
    out_dir = tmp_path / "fresh_validation"

    completed = _run(
        "run_validation.py", "-i", str(csv_path),
        "--no-plots", "--output-dir", str(out_dir),
    )

    assert completed.returncode == 0, completed.stderr
    assert (out_dir / "validation_results.json").exists()


def test_run_descriptive_no_plots_creates_output_dir(tmp_path):
    csv_path = _write_csv(tmp_path)
    out_dir = tmp_path / "fresh_descriptive"

    completed = _run(
        "run_descriptive.py", "-i", str(csv_path),
        "--no-plots", "--output-dir", str(out_dir),
    )

    assert completed.returncode == 0, completed.stderr
    assert (out_dir / "descriptive_results.json").exists()
