# Multi-Time documentation

- [Quickstart](quickstart.md) for installation, a forecast example, and checks.
- [API index](api/README.md) for configuration, metric evaluation, and the package reference.
- [Configuration](configuration.md) for the Python and YAML interfaces.
- [Software manuscript](manuscript/README.md) and [rendering](rendering.md)
  for the reproducible synthetic example and its evidence.
- [Implementation notes](implementation/README.md) for package internals.
- [Testing](testing.md) and [maintenance backlog](backlog.md) for contributors.

## Contents

### Core References

| Document | Description |
| --- | --- |
| [architecture.md](architecture.md) | Subpackage dependency graph, data flow, design principles |
| [api_reference.md](api_reference.md) | Full public API organized by subpackage |
| [configuration.md](configuration.md) | Config schema, available models, transforms, metrics |
| [examples.md](examples.md) | 10 end-to-end code examples |

### [Module Reference](modules/README.md) (`modules/`)

Per-subpackage documentation with module maps, function tables, and test references:

| Module Doc | Subpackage |
| --- | --- |
| [modules/config.md](modules/config.md) | Configuration + logging |
| [modules/data.md](modules/data.md) | Data loading + generators |
| [modules/validate.md](modules/validate.md) | Validation + frequency detection |
| [modules/stats.md](modules/stats.md) | Descriptive + statistical tests |
| [modules/transform.md](modules/transform.md) | Transformation pipeline |
| [modules/modeling.md](modules/modeling.md) | Forecasting + probabilistic |
| [modules/evaluate.md](modules/evaluate.md) | Metrics |
| [modules/visualization.md](modules/visualization.md) | Plotting + diagnostics |
| [modules/pipeline.md](modules/pipeline.md) | End-to-end pipeline |

### [Technical Reference](technical/README.md) (`technical/`)

| Document | Coverage |
| --- | --- |
| [technical/sktime_integration.md](technical/sktime_integration.md) | sktime base classes, forecasters, transformers, metrics |
| [technical/time_series_theory.md](technical/time_series_theory.md) | Stationarity, ARIMA, ETS, ACF/PACF, statistical tests |
| [technical/schema_and_api.md](technical/schema_and_api.md) | Data contracts, JSON schemas, extension points |

### [Guides](guides/README.md) (`guides/`)

| Guide | Topic |
| --- | --- |
| [guides/script-overview.md](guides/script-overview.md) | Orchestrator order, output layout, and individual examples |
| [guides/loading_data.md](guides/loading_data.md) | CSV loading, generators, frequency handling |
| [guides/visualization_and_analysis.md](guides/visualization_and_analysis.md) | Overlays, decomposition, diagnostics, forecast plots |
| [guides/modeling_guide.md](guides/modeling_guide.md) | Baselines → ARIMA → ensemble → probabilistic |
| [guides/scripts_reference.md](guides/scripts_reference.md) | CLI scripts with full option reference |

## Repository-standard documentation

- [Documentation index](documentation-index.md) — complete index of documents under `docs/`.
- [Repository standard](repository-standard.md) — the docxology public-repository standard followed here.
- [Verification](verification.md) — exact reproducible verification commands and what they prove.
- Guides: [getting started](guides/getting-started.md), [testing](guides/testing.md), [manuscript rendering](guides/manuscript-rendering.md), [versioning and releases](guides/versioning-and-releases.md).
- [Manuscript](manuscript/README.md) · [API reference](api/README.md) · [Release notes v0.2.0](releases/v0.2.0.md)
