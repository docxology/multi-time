"""Static checks that validation documentation matches the result dataclasses."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

from multi_time.validate import PatchinessResult, ValidationResult

REPO_ROOT = Path(__file__).resolve().parents[2]
VALIDATE_DOC = REPO_ROOT / "docs" / "implementation" / "validate.md"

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
