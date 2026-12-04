"""Check the forecast metric summary emitted by the end-to-end command."""

import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "run_end_to_end.py"


def test_end_to_end_reports_default_metrics(tmp_path):
    command = [
        sys.executable, str(SCRIPT),
        "--type", "daily", "--n", "90", "--seed", "42", "--models", "naive",
        "--horizon", "12", "--test-fraction", "0.2", "--no-plots",
        "-o", str(tmp_path),
    ]
    result = subprocess.run(command, cwd=REPO, capture_output=True, text=True, check=True)
    report = json.loads((tmp_path / "e2e_report.json").read_text())
    recorded = report["models"]["naive"]

    assert list(recorded) == ["mae", "mse", "mape"]
    assert recorded["mse"] == pytest.approx(4.629253397396552)
    headings = next(line.split() for line in result.stdout.splitlines() if line.startswith(" Model"))
    row = next(line.split() for line in result.stdout.splitlines() if line.startswith(" naive"))
    assert headings == ["Model", "MAE", "MSE", "MAPE"]
    assert row == ["naive", *(f"{value:.4f}" for value in recorded.values())]
    assert "[FORECAST] naive: MAE=1.6894, MSE=4.6293, MAPE=0.0910" in (
        result.stdout + result.stderr
    )


def test_end_to_end_formats_requested_rmse():
    functions = runpy.run_path(str(SCRIPT))
    format_metric_log = functions["_format_metric_log"]

    assert format_metric_log(("rmse",), {"rmse": 1.23456}) == "RMSE=1.2346"
    assert format_metric_log(("rmse",), {"rmse": 0.0}) == "RMSE=0.0000"
    assert format_metric_log(("rmse",), {"rmse": float("nan")}) == "RMSE=N/A"
    assert format_metric_log(("rmse",), {}) == "RMSE=N/A"
