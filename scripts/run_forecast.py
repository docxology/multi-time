#!/usr/bin/env python3
"""Thin orchestrator for time series forecasting with multi-model comparison.

Demonstrates: forecaster registry, ensemble, prediction intervals, temporal
cross-validation, model comparison, error distribution, and cumulative error
visualizations. Supports single or multi-model runs.

Usage:
    python scripts/run_forecast.py -i data.csv --model theta --horizon 30
    python scripts/run_forecast.py -i data.csv --models naive theta exp_smoothing --ensemble
    python scripts/run_forecast.py -i data.csv --models naive theta --test-size 30 -o output/forecast
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from multi_time.config import MultiTimeConfig, load_config, setup_logging, get_logger
from multi_time.data import load_csv_series
from multi_time.modeling import (
    create_forecaster, create_ensemble, run_forecast, predict_intervals,
    evaluate_forecaster, FORECASTER_REGISTRY,
)
from multi_time.evaluate import evaluate_forecast

logger = get_logger(__name__)

# Visualization imports (optional — all forecasting-relevant functions)
try:
    from multi_time.visualization import (
        plot_series,
        plot_forecast,
        plot_residuals,
        plot_model_comparison,
        plot_error_distribution,
        plot_cumulative_error,
        plot_diagnostics,
    )
    HAS_VIZ = True
except ImportError:
    HAS_VIZ = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-model forecasting with comparison and temporal CV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input", "-i", required=True, help="Path to CSV file")
    parser.add_argument("--config", "-c", help="Path to YAML config file")
    parser.add_argument("--column", help="Column name")
    parser.add_argument(
        "--model", "-m", default=None,
        help=f"Single model: {list(FORECASTER_REGISTRY.keys())}",
    )
    parser.add_argument(
        "--models", nargs="*", default=None,
        help="Multiple models for comparison (overrides --model)",
    )
    parser.add_argument("--ensemble", action="store_true", help="Also run ensemble of all models")
    parser.add_argument("--horizon", "-H", type=int, default=12, help="Forecast horizon")
    parser.add_argument("--test-size", type=int, help="Hold-out test size for evaluation")
    parser.add_argument("--coverage", type=float, default=0.95, help="Prediction interval coverage")
    parser.add_argument("--output", help="Path to save JSON results")
    parser.add_argument("--output-dir", "-o", help="Output directory for plots and results")
    parser.add_argument("--no-plots", action="store_true", help="Skip visualization")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging(level=args.log_level)
    logger.info("=== Multi-Time Forecast ===")

    config = load_config(args.config) if args.config else MultiTimeConfig()
    out_dir = Path(args.output_dir) if args.output_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    data = load_csv_series(args.input, column=args.column)
    logger.info("Loaded %d observations from %s", len(data), args.input)

    # Train/test split (imputation is fitted on the training split only)
    requested_holdout_size: int | None = None
    if args.test_size is not None:
        if args.test_size <= 0 or args.test_size >= len(data):
            logger.error(
                "--test-size must be between 1 and %d, got %d",
                len(data) - 1,
                args.test_size,
            )
            return 2
        requested_holdout_size = args.test_size
        raw_train = data.iloc[: -args.test_size]
        raw_test = data.iloc[-args.test_size :]
    else:
        raw_train = data
        raw_test = None

    # Auto-impute missing values so models that cannot handle NaN work
    if raw_train.isna().any() or (raw_test is not None and raw_test.isna().any()):
        n_missing = int(data.isna().sum())
        from multi_time.transform import build_transform_pipeline, apply_transform
        impute_pipeline = build_transform_pipeline(["impute"])
        y_train = apply_transform(impute_pipeline, raw_train)
        y_test = (
            apply_transform(impute_pipeline, raw_test, fit=False)
            if raw_test is not None
            else None
        )
        logger.info("Imputed %d missing values (fit on training split only)", n_missing)
    else:
        y_train = raw_train
        y_test = raw_test

    # Ensure DatetimeIndex has freq set (required by many sktime forecasters)
    for series in (y_train, y_test):
        if (
            series is not None
            and isinstance(series.index, pd.DatetimeIndex)
            and series.index.freq is None
        ):
            # A one- or two-row split cannot establish a cadence on its own.
            short_split = len(series) < 3
            reference = data.index if short_split else series.index
            if not isinstance(reference, pd.DatetimeIndex) or len(reference) < 3:
                continue
            inferred = pd.infer_freq(reference)
            if not inferred:
                continue
            if short_split:
                # Confirm the full cadence before applying it to a short split.
                try:
                    expected = pd.date_range(reference[0], periods=len(reference), freq=inferred)
                except (pd.errors.OutOfBoundsDatetime, OverflowError):
                    continue
                if not reference.equals(expected):
                    continue
            series.index = pd.DatetimeIndex(series.index, freq=inferred)
            logger.info("Set index freq to '%s'", inferred)

    # Determine model list
    model_names: list[str] = []
    if args.models:
        model_names = args.models
    elif args.model:
        model_names = [args.model]
    else:
        model_names = ["naive"]  # default

    fh = len(y_test) if y_test is not None else args.horizon
    if y_test is not None and args.horizon != len(y_test):
        logger.info(
            "Forecast horizon set to %d to cover the full %d-row holdout (was %d)",
            fh,
            len(y_test),
            args.horizon,
        )

    # ── FORECAST (all models) ────────────────────────────────────────────────────
    model_results: dict[str, dict] = {}
    all_predictions: dict[str, pd.Series] = {}
    all_intervals: dict[str, pd.DataFrame | None] = {}
    evaluated_observations = 0
    metric_names = tuple(dict.fromkeys(config.metrics))

    for model_name in model_names:
        try:
            f = create_forecaster(model_name)
            preds = run_forecast(f, y_train, fh=fh)
            all_predictions[model_name] = preds

            # Prediction intervals
            try:
                f_int = create_forecaster(model_name)
                intervals = predict_intervals(f_int, y_train, fh=fh, coverage=args.coverage)
                all_intervals[model_name] = intervals
            except Exception:
                all_intervals[model_name] = None

            # Evaluation (if test data available)
            metrics: dict = {}
            if y_test is not None:
                common_idx = y_test.index.intersection(preds.index)
                if len(common_idx) > 0:
                    metrics = evaluate_forecast(
                        y_test.loc[common_idx], preds.loc[common_idx],
                        metrics_list=config.metrics,
                        y_train=y_train,
                    )
                    evaluated_observations = max(evaluated_observations, len(common_idx))

            model_results[model_name] = metrics
            logger.info(
                "[FORECAST] %s: %s",
                model_name,
                ", ".join(
                    f"{name.upper()}={metrics.get(name, float('nan')):.4f}"
                    for name in metric_names
                ),
            )
        except Exception as e:
            logger.warning("[FORECAST] %s failed: %s", model_name, e)
            model_results[model_name] = {"error": str(e)}

    # Ensemble (if requested and multiple models)
    if args.ensemble and len(model_names) > 1:
        try:
            ens = create_ensemble(model_names)
            ens_preds = run_forecast(ens, y_train, fh=fh)
            all_predictions["ensemble"] = ens_preds
            all_intervals["ensemble"] = None
            if y_test is not None:
                common_idx = y_test.index.intersection(ens_preds.index)
                if len(common_idx) > 0:
                    ens_metrics = evaluate_forecast(
                        y_test.loc[common_idx], ens_preds.loc[common_idx],
                        metrics_list=config.metrics,
                        y_train=y_train,
                    )
                    evaluated_observations = max(evaluated_observations, len(common_idx))
                    model_results["ensemble"] = ens_metrics
                    logger.info("[FORECAST] ensemble: MAE=%.4f", ens_metrics.get("mae", float("nan")))
        except Exception as e:
            logger.warning("[FORECAST] ensemble failed: %s", e)

    # Determine best model
    primary_metric = (
        "mae" if "mae" in metric_names else (metric_names[0] if metric_names else "mae")
    )
    best_model = None
    if all_predictions and y_test is not None:
        valid_models = [k for k in model_results if "error" not in model_results[k] and model_results[k]]
        if valid_models:
            best_model = min(valid_models, key=lambda k: model_results[k].get(primary_metric, float("inf")))
            logger.info(
                "[BEST] %s (%s=%.4f)",
                best_model,
                primary_metric.upper(),
                model_results[best_model].get(primary_metric, 0),
            )

    # ── TEMPORAL CV (optional evaluation summary) ────────────────────────────────
    cv_summary: dict = {}
    if best_model and len(y_train) > 50:
        try:
            f_cv = create_forecaster(best_model)
            cv_results = evaluate_forecaster(f_cv, y_train, initial_window=max(10, int(len(y_train) * 0.6)), fh=1)
            cv_summary = {
                "model": best_model,
                "n_folds": len(cv_results),
                "mean_test_score": float(cv_results["test_MeanAbsoluteError"].mean()) if "test_MeanAbsoluteError" in cv_results.columns else None,
            }
            logger.info("[CV] %s: %d folds, mean MAE=%.4f",
                        best_model, cv_summary["n_folds"], cv_summary.get("mean_test_score", 0))
        except Exception as e:
            logger.warning("[CV] Temporal cross-validation skipped: %s", e)

    # ── VISUALIZE ────────────────────────────────────────────────────────────────
    n_plots = 0
    if HAS_VIZ and not args.no_plots:
        if out_dir:
            # 1. Best model forecast with intervals
            if best_model and best_model in all_predictions:
                plot_forecast(
                    y_train, all_predictions[best_model], y_test=y_test,
                    intervals=all_intervals.get(best_model),
                    title=f"Best: {best_model} (h={fh})",
                    save_path=out_dir / "forecast.png",
                )
                n_plots += 1

                # 2. Residuals
                if y_test is not None:
                    common_idx = y_test.index.intersection(all_predictions[best_model].index)
                    if len(common_idx) > 0:
                        residuals = y_test.loc[common_idx] - all_predictions[best_model].loc[common_idx]
                        plot_residuals(residuals, title=f"Residuals: {best_model}",
                                       save_path=out_dir / "residuals.png")
                        n_plots += 1

            # 3. Train + forecast overlay
            if all_predictions:
                first_model = list(all_predictions.keys())[0]
                plot_series(y_train, all_predictions[first_model],
                            labels=["Train", "Forecast"],
                            title="Train vs Forecast",
                            save_path=out_dir / "series.png")
                n_plots += 1

            # 4-6. Multi-model comparison (if multiple models)
            if len(all_predictions) > 1 and y_test is not None:
                try:
                    plot_model_comparison(
                        y_test, all_predictions, metrics=model_results,
                        title="Model Comparison",
                        save_path=out_dir / "model_comparison.png",
                    )
                    n_plots += 1

                    plot_error_distribution(
                        y_test, all_predictions,
                        save_path=out_dir / "error_distribution.png",
                    )
                    n_plots += 1

                    plot_cumulative_error(
                        y_test, all_predictions,
                        save_path=out_dir / "cumulative_error.png",
                    )
                    n_plots += 1
                except Exception as e:
                    logger.warning("Comparison plots skipped: %s", e)

            # 7. Diagnostics of training data
            plot_diagnostics(y_train, title="Training Data Diagnostics",
                             save_path=out_dir / "diagnostics.png")
            n_plots += 1

            logger.info("[VISUALIZE] Generated %d plots to %s", n_plots, out_dir)

    # ── EXPORT ───────────────────────────────────────────────────────────────────
    results: dict = {
        "model_names": model_names,
        "horizon": fh,
        "forecast_horizon": fh,
        "requested_holdout_size": requested_holdout_size,
        "evaluated_observations": evaluated_observations,
        "n_train": len(y_train),
        "n_test": len(y_test) if y_test is not None else 0,
        "models": model_results,
        "best_model": best_model,
        "temporal_cv": cv_summary if cv_summary else None,
        "coverage": args.coverage,
        "n_plots": n_plots,
    }

    # Include predictions
    for name, preds in all_predictions.items():
        results.setdefault("predictions", {})[name] = {str(k): v for k, v in preds.to_dict().items()}

    print(json.dumps(results, indent=2, default=str))

    json_path = args.output
    if not json_path and out_dir:
        json_path = str(out_dir / "forecast_results.json")
    if json_path:
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info("Results saved to %s", json_path)

    # Print summary table
    if model_results:
        columns = {name.upper(): max(8, len(name)) for name in metric_names}
        headings = " ".join(f"{name:>{width}}" for name, width in columns.items())
        dividers = " ".join("-" * width for width in columns.values())
        print(f"\n{'='*60}")
        print(f" Forecast Results")
        print(f"{'='*60}")
        print(f" {'Model':<20s} {headings}")
        print(f" {'-'*20} {dividers}")
        for name, res in model_results.items():
            if "error" in res:
                print(f" {name:<20s} {'ERROR':>8s}")
            else:
                values = " ".join(
                    f"{res.get(metric, float('nan')):>{width}.4f}"
                    for metric, width in ((m, columns[m.upper()]) for m in metric_names)
                )
                print(f" {name:<20s} {values}")
        if best_model:
            print(f"\n Best: {best_model}")
        if cv_summary:
            print(f" CV:   {cv_summary['n_folds']} folds, mean MAE={cv_summary.get('mean_test_score', 0):.4f}")
        print(f"{'='*60}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
