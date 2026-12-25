"""Static checks that validation documentation matches the result dataclasses."""

from __future__ import annotations

import dataclasses
import inspect
import re
from pathlib import Path

import pandas as pd

from multi_time.modeling import (
    predict_intervals,
    predict_quantiles,
    predict_variance,
    run_forecast,
)
from multi_time.pipeline import PipelineResult
from multi_time.validate import PatchinessResult, ValidationResult, detect_frequency

REPO_ROOT = Path(__file__).resolve().parents[2]
VALIDATE_DOC = REPO_ROOT / "docs" / "implementation" / "validate.md"
SCHEMA_DOC = REPO_ROOT / "docs" / "technical" / "schema_and_api.md"
API_REFERENCE_DOC = REPO_ROOT / "docs" / "api_reference.md"

REMOVED_PATTERNS = (
    "max_gap_size",
    "gap_positions",
    "patchiness.coverage",
    "val.issues",
    "result.issues",
)


def _schema_block(text: str, heading: str) -> str:
    after = text.split(heading, 1)[1]
    match = re.search(r"```python\n(.*?)```", after, re.S)
    assert match is not None
    return match.group(1)


def test_validation_schema_matches_dataclasses():
    text = VALIDATE_DOC.read_text(encoding="utf-8")
    validation_block = _schema_block(text, "## Schema: ValidationResult")
    patchiness_block = _schema_block(text, "## Schema: PatchinessResult")

    validation_fields = set(re.findall(r"^\s{4}(\w+):", validation_block, re.M))
    patchiness_fields = set(re.findall(r"^\s{4}(\w+):", patchiness_block, re.M))

    assert validation_fields == {f.name for f in dataclasses.fields(ValidationResult)}
    assert patchiness_fields == {f.name for f in dataclasses.fields(PatchinessResult)}


def test_docs_do_not_reference_removed_validation_fields():
    offenders: list[str] = []
    for path in (REPO_ROOT / "docs").rglob("*.md"):
        text = path.read_text(encoding="utf-8")
        for pattern in REMOVED_PATTERNS:
            if pattern in text:
                offenders.append(f"{path.relative_to(REPO_ROOT)}: {pattern}")
    assert offenders == []


def test_detect_frequency_doc_keys_match_implementation():
    text = VALIDATE_DOC.read_text(encoding="utf-8")
    block = _schema_block(text, "## Frequency Detection Output")
    documented = set(re.findall(r'^\s+"(\w+)":', block, re.M))

    series = pd.Series(
        [1.0, 2.0, 3.0],
        index=pd.date_range("2023-01-01", periods=3, freq="D"),
    )
    implemented = set(detect_frequency(series))

    assert documented == implemented


def test_pipeline_result_schema_matches_to_dict():
    text = SCHEMA_DOC.read_text(encoding="utf-8")
    after = text.split("### PipelineResult", 1)[1]
    match = re.search(r"```json\n(.*?)```", after, re.S)
    assert match is not None
    documented = set(re.findall(r'^\s{2}"(\w+)":', match.group(1), re.M))

    assert documented == set(PipelineResult().to_dict())


def test_api_reference_signatures_match_implementations():
    text = API_REFERENCE_DOC.read_text(encoding="utf-8")
    documented: dict[str, list[str]] = {}
    for match in re.finditer(r"^- `(\w+)\(([^)]*)\)", text, re.M):
        name, raw_params = match.groups()
        params = [
            part.split("=", 1)[0].strip().lstrip("*")
            for part in raw_params.split(",")
            if part.strip()
        ]
        documented[name] = params

    for function in (run_forecast, predict_intervals, predict_quantiles, predict_variance):
        assert function.__name__ in documented
        assert documented[function.__name__] == list(inspect.signature(function).parameters)
