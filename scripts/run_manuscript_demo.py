#!/usr/bin/env python3
"""Generate the fixed synthetic example and stage the manuscript inputs."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO / "output")
    output = parser.parse_args().output_dir.resolve()

    with TemporaryDirectory(prefix="multi-time-demo-") as work:
        demo = Path(work) / "demo"
        subprocess.run(
            [
                sys.executable, str(REPO / "scripts/run_end_to_end.py"),
                "--type", "daily", "--n", "90", "--seed", "42", "--models", "naive",
                "--horizon", "12", "--test-fraction", "0.2", "-o", str(demo),
            ],
            cwd=REPO,
            env={**os.environ, "MPLBACKEND": "Agg"},
            check=True,
        )

        inputs = {
            "figures/holdout.png": demo / "13_forecast.png",
            "reports/software-demo.json": demo / "e2e_report.json",
            "figures/figure_registry.json": REPO / "docs/manuscript/figure_registry.json",
        }
        for source in inputs.values():
            if not source.is_file():
                parser.exit(1, f"Missing manuscript input: {source.name}. Install the dev extra.\n")

        shutil.copytree(demo, output / "demo", dirs_exist_ok=True)
        for relative, source in inputs.items():
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

    print(f"Staged the manuscript example under {output}")


if __name__ == "__main__":
    main()
