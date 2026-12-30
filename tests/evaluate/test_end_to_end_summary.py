"""Check the forecast metric summary emitted by the end-to-end command."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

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
    assert (report["seed"], report["holdout_size"]) == (42, 12)
    recorded = report["models"]["naive"]

    assert list(recorded) == ["mae", "mse", "mape"]
    assert recorded["mse"] == pytest.approx(4.629253397396552)
    lines = result.stdout.splitlines()
    headings = next(line.split() for line in lines if line.startswith(" Model"))
    row = next(line.split() for line in lines if line.startswith(" naive"))
    assert headings == ["Model", "MAE", "MSE", "MAPE"]
    assert row == ["naive", *(f"{value:.4f}" for value in recorded.values())]
    assert "[FORECAST] naive: MAE=1.6894, MSE=4.6293, MAPE=0.0910" in (
        result.stdout + result.stderr
    )


def test_end_to_end_records_seed_and_fraction_limited_holdout(tmp_path):
    subprocess.run(
        [
            sys.executable, str(SCRIPT),
            "--type", "daily", "--n", "90", "--seed", "17", "--models", "naive",
            "--horizon", "20", "--test-fraction", "0.1", "--no-plots",
            "-o", str(tmp_path),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads((tmp_path / "e2e_report.json").read_text())
    assert report["seed"] == 17
    assert report["holdout_size"] == 9


def test_manuscript_demo_stages_report_and_bound_forecast(tmp_path):
    output = tmp_path / "replay"
    subprocess.run(
        [sys.executable, str(REPO / "scripts/run_manuscript_demo.py"), "--output-dir", str(output)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    report_file = output / "reports/software-demo.json"
    assert report_file.read_bytes() == (output / "demo/e2e_report.json").read_bytes()
    report = json.loads(report_file.read_text())
    assert (report["seed"], report["holdout_size"]) == (42, 12)
    assert (report["generator"], report["n_observations"], report["best_model"]) == (
        "daily", 90, "naive",
    )
    assert report["models"]["naive"] == pytest.approx(
        {"mae": 1.6894, "mse": 4.6293, "mape": 0.0910}, abs=0.0001,
    )

    registry_file = output / "figures/figure_registry.json"
    source_registry = REPO / "docs/manuscript/figure_registry.json"
    assert registry_file.read_bytes() == source_registry.read_bytes()
    entry = json.loads(registry_file.read_text())["fig:holdout"]
    assert entry["filename"] == "holdout.png"
    forecast = (registry_file.parent / entry["filename"]).read_bytes()
    assert forecast.startswith(b"\x89PNG\r\n\x1a\n")
    assert forecast == (output / "demo/13_forecast.png").read_bytes()


def test_end_to_end_formats_requested_rmse():
    functions = runpy.run_path(str(SCRIPT))
    format_metric_log = functions["_format_metric_log"]

    assert format_metric_log(("rmse",), {"rmse": 1.23456}) == "RMSE=1.2346"
    assert format_metric_log(("rmse",), {"rmse": 0.0}) == "RMSE=0.0000"
    assert format_metric_log(("rmse",), {"rmse": float("nan")}) == "RMSE=N/A"
    assert format_metric_log(("rmse",), {}) == "RMSE=N/A"
