"""Check the public repository metadata without loading application code."""

import tomllib
from pathlib import Path


def test_public_metadata() -> None:
    directory = Path(__file__).resolve().parents[1] / ".docxology"
    assert not directory.is_symlink()
    assert {item.name for item in directory.iterdir()} == {
        "manifest.toml",
        ".sidecar-lock.toml",
    }
    for item in directory.iterdir():
        assert item.is_file() and not item.is_symlink()

    manifest = tomllib.loads((directory / "manifest.toml").read_text(encoding="utf-8"))
    assert manifest == {
        "schema_version": 1,
        "repo_id": "multi-time",
        "repo_name": "multi-time",
        "owner": "",
        "orcid": "",
        "tags": [],
        "license_note": "",
    }
    assert type(manifest["schema_version"]) is int

    lock_path = directory / ".sidecar-lock.toml"
    assert tomllib.loads(lock_path.read_text(encoding="utf-8")) == {
        "schema_version": 2,
        "mode": "plain",
        "recipients": [],
        "sealed_files": {},
        "recipient_meta": {},
    }
