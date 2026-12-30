# Verification — multi-time

Python toolkit for loading, validating, transforming, and forecasting multi-frequency and irregular time series with sktime-backed estimators and reproducible synthetic examples.

Run these commands from a clean checkout. They validate repository tests, metadata, manuscript sources, and API documentation without network access unless a command explicitly says otherwise.

## Setup

```bash
uv sync --locked --extra dev
```

## Primary gate

```bash
uv run --no-progress --extra dev pytest -q
```

## Additional repository gates

| Surface | Command |
| --- | --- |
| Synthetic forecasting pipeline | `uv run python scripts/run_synthetic.py --help` |
| End-to-end example | `uv run python scripts/run_end_to_end.py --help` |

## Public-repository standard checks

These repository-local scripts check the metadata and documentation surfaces required by [repository-standard.md](repository-standard.md):

```bash
python scripts/check_versioning.py --root .
python scripts/check_manuscript.py --root . --render
python scripts/check_manuscript.py --root . --check-render
```

- API reference freshness: `python scripts/build_api_docs.py --root . --check`

## What each check proves

- `scripts/check_versioning.py` verifies that the version matches across the package metadata, `CITATION.cff`, and the newest numbered `CHANGELOG.md` heading.
- `scripts/check_manuscript.py` validates `docs/manuscript/config.yaml`, confirms every listed section exists and is non-empty, rejects unresolved `{{token}}`/`<<TOKEN>>` placeholders, and writes or verifies a deterministic SHA-256 render manifest under `output/manuscript/`.
- `scripts/build_api_docs.py --check` (where present) verifies that `docs/api/index.md` matches the generated AST-based source index.
- The repository test gates above cover the domain code and fixtures described in the linked guides.

Record exact command output when changing results, figures, or manuscript claims. Passing these checks establishes the documented structural and test properties; it is not a claim of scientific review.

## Public repository metadata

Run `python -m pytest -q tests/test_public_metadata.py` in the development
environment. The test reads both TOML files in `.docxology/`. The manifest
uses the public repository name for both identifiers and leaves attribution
empty. The plain lock has no recipients or sealed files. Review any new
fields or files for public disclosure before extending these checks.
