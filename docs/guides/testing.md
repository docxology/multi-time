# Testing

The test suite is part of the tracked source and should run offline with real files or deterministic fixtures.

```bash
uv sync --locked --extra dev
uv run --no-progress --extra dev pytest -q
```

## Related gates

```bash
uv run python scripts/run_synthetic.py --help
uv run python scripts/run_end_to_end.py --help
```

See [../verification.md](../verification.md) for expected scope and
[../manuscript/README.md](../manuscript/README.md) for manuscript checks.
