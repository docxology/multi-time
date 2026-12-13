# Multi-Time manuscript

Follow the [source map](README.md) for section order. Keep
[results](03_results.md) and [reproduction](04_reproduction.md) tied to the
seeded synthetic holdout with 90 daily observations and the naive
forecaster. Check a result against the generated report before changing
its value in the prose.

Follow the [render guide](../rendering.md) to run the
[manuscript example](../../scripts/run_manuscript_demo.py), which stages the
report, forecast plot, and [registry](figure_registry.json) for the pinned
renderer. Confirm the PDF and HTML include
the holdout results, forecast plot, and bibliography. Check
`output/reports/validation_report.json` and
`output/reports/rendered_provenance.json` for the selected source and
evidence. Keep generated files in the ignored `output/` tree.
