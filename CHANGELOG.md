# Changelog

All notable changes to this project are documented here.

## [Unreleased]

### Added

- Add a public repository manifest and a test that checks for accidental attribution or private file references.

### Fixed

- Preserve valid dated holdouts when the inferred cadence exceeds pandas’ datetime range (#64).
- Evaluate one- and two-row dated forecast holdouts without a frequency-inference error (#62).
- Reject empty or unknown script selections passed to `run_all.py --only` before creating output (#59).
- Record the generator seed and measured holdout size in the synthetic example report.
- Derive significant ACF and PACF lags from their individual confidence intervals (#55).
- Count completed pipeline stages independently of model and diagnostic messages (#54).

## [2026.12.29] (planned)

### Changed

- Adopt calendar versions for development and preserve earlier release identifiers.

## [0.2.0] - 2026-12-25

### Added
- Standardized docxology public-repository documentation, release metadata, tests/CI records and verification.
