# Reproduction

From the project checkout, install the locked development dependencies
and run the same synthetic example.

```bash
uv sync --locked --python 3.14 --extra dev
uv run --no-sync --python 3.14 python scripts/run_manuscript_demo.py
```

The script writes `output/demo/synthetic_data.csv` and the diagnostic plots,
then stages the renderer's report, holdout forecast plot, and figure registry
under `output/`. The lockfile and the command specify the environment and
experiment inputs needed to reproduce the values.
