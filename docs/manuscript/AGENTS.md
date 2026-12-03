# Multi-Time manuscript

Follow the [source map](README.md) for section order. Keep
[results](03_results.md) and [reproduction](04_reproduction.md) tied to the
seeded synthetic holdout with 90 daily observations and the naive
forecaster. Check a result against the generated report before changing
its value in the prose.

Follow the [render guide](../rendering.md) to run the
[end-to-end producer](../../scripts/run_end_to_end.py) and copy the
forecast plot and its [registry](figure_registry.json) to the output
locations the pinned renderer reads. Confirm the PDF and HTML include
the holdout results, forecast plot, and bibliography. Check
`output/reports/validation_report.json` and
`output/reports/rendered_provenance.json` for the selected source and
evidence. Keep generated files in the ignored `output/` tree.
