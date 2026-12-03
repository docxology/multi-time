# 🎯 Agents — Documentation

> [!NOTE]
> Documentation hub for `multi-time` — a modular time series analysis toolkit. See [Notation and Glossary](technical/notation.md) for standard structural terminology.

## Structure

- Root docs: `api_reference.md`, `architecture.md`, `configuration.md`, `examples.md`
- [Module reference](modules/AGENTS.md) for the nine package subpackages
- [Implementation notes](implementation/AGENTS.md) for source layout and package internals
- [Technical reference](technical/AGENTS.md) for sktime integration, time series theory, and schema contracts
- [How-to guides](guides/AGENTS.md) for data loading, visualization, modeling, and CLI scripts
- [Manuscript](manuscript/AGENTS.md) for the reproducible synthetic forecasting example

## Conventions

- Every module doc maps directly to a `src/multi_time/<name>/` subpackage
- File tables list all sub-module files including facades
- Test references point to the corresponding `tests/<name>/` directory
- CLI examples use `uv run python scripts/` prefix
