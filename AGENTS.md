# Agents

## Overview
This is the root of the `multi-time` package — a comprehensive multi-frequency time series analysis toolkit built on the sktime ecosystem.

## Conventions
- **Python ≥3.11** with type hints throughout. The development checkout pins Python 3.15.2 via [`.python-version`](.python-version).
- **uv** for all environment management (`uv sync --locked`, `uv run`)
- **pytest** for testing, mirror `src/` subpackage structure in `tests/`
- **Thin Orchestrator** pattern: scripts in `scripts/` contain zero business logic
- **Registry Pattern**: forecasters, transformers, metrics use extensible registries
- **Configurable**: all behavior driven by `MultiTimeConfig` dataclass

## Key Commands
```bash
uv sync --locked --extra dev
uv run --no-sync pytest tests/ -v
uv run --no-sync python scripts/run_pipeline.py -i data.csv -o output/
```

See the [documentation index](docs/README.md) and [testing guide](docs/testing.md). The pinned [manuscript workflow](docs/rendering.md) uses Python 3.14.

## Structure
- `src/multi_time/` — 9 subpackages (config, data, validate, stats, transform, modeling, evaluate, visualization, pipeline)
- `tests/` — pytest suite mirroring src/ subpackages
- `scripts/` — 9 thin CLI orchestrators
- `docs/` — architecture, API reference, configuration, guides, module docs
- `output/` — default output directory (gitignored)

## Maintenance

- Never put secrets in tracked files.
- Do not force-push or move existing tags.
- Do not bypass failing checks. Fix the failure and rerun the affected checks.
- Never edit generated artifacts by hand. Regenerate them from their sources.
