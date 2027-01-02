"""CLI argument checks for the master orchestrator."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

RUN_ALL = Path(__file__).resolve().parents[2] / "scripts" / "run_all.py"


@pytest.mark.parametrize(
    "selection, diagnostic",
    [
        (["typo"], "invalid choice: 'typo'"),
        (["synthetic", "typo"], "invalid choice: 'typo'"),
        ([], "expected at least one argument"),
    ],
)
def test_run_all_only_rejects_invalid_selection(
    tmp_path: Path, selection: list[str], diagnostic: str
) -> None:
    output_dir = tmp_path / "output"
    completed = subprocess.run(
        [sys.executable, str(RUN_ALL), "--output-dir", str(output_dir), "--only", *selection],
        capture_output=True,
        text=True,
        timeout=15,
    )

    assert completed.returncode == 2
    assert diagnostic in completed.stderr
    assert not output_dir.exists()
