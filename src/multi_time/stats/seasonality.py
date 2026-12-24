"""
Seasonality and heteroscedasticity tests.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.stats.diagnostic import het_arch

from multi_time.stats.result import StatTestResult

logger = logging.getLogger(__name__)


def _seasonal_strength(series: pd.Series, period: int) -> tuple[float, float, float]:
    """Compute additive decomposition strength and component variances."""
    decomp = seasonal_decompose(series, model="additive", period=period)
    seasonal_var = float(np.nanvar(decomp.seasonal))
    residual_var = float(np.nanvar(decomp.resid))
    total_var = seasonal_var + residual_var
    strength = 1.0 - (residual_var / total_var) if total_var > 0 else 0.0
    return strength, seasonal_var, residual_var


def test_seasonality(
    data: pd.Series,
    period: int | None = None,
    alpha: float = 0.05,
    n_permutations: int = 199,
    random_state: int | None = 0,
) -> StatTestResult:
    """Test for seasonality using decomposition strength and a permutation test.

    The statistic is the additive-decomposition strength
    ``1 - Var(residual) / Var(seasonal + residual)``. A p-value is calibrated
    by randomly permuting the series ``n_permutations`` times and measuring how
    often the permuted strength is at least as large as the observed strength.
    The Wang et al. (2006) 0.64 threshold is reported in ``details`` as a
    descriptive heuristic, not as the significance decision.

    Args:
        data: Numeric pandas Series.
        period: Seasonal period. Auto-detected if None.
        alpha: Significance level for the permutation test.
        n_permutations: Number of random permutations used for the null
            distribution.
        random_state: Seed for reproducible permutations.

    Returns:
        StatTestResult with seasonality strength and permutation p-value.
    """
    clean = data.dropna()

    if period is None:
        freq = pd.infer_freq(clean.index)
        period_map = {"H": 24, "D": 7, "B": 5, "W": 52, "MS": 12, "M": 12, "QS": 4, "Q": 4}
        period = period_map.get(freq, 12) if freq else 12

    if len(clean) < 2 * period:
        return StatTestResult(
            test_name="Seasonality Strength (Permutation Test)",
            statistic=0.0,
            p_value=1.0,
            is_significant=False,
            alpha=alpha,
            interpretation="Series too short for seasonality detection",
            details={"period": period, "n_permutations": 0},
        )

    strength, seasonal_var, residual_var = _seasonal_strength(clean, period)

    rng = np.random.default_rng(random_state)
    values = clean.to_numpy()
    n_exceed = 0
    for _ in range(n_permutations):
        permuted = pd.Series(rng.permutation(values), index=clean.index)
        perm_strength, _, _ = _seasonal_strength(permuted, period)
        if perm_strength >= strength:
            n_exceed += 1

    p_value = (n_exceed + 1) / (n_permutations + 1)
    is_significant = p_value < alpha

    result = StatTestResult(
        test_name="Seasonality Strength (Permutation Test)",
        statistic=float(strength),
        p_value=float(p_value),
        is_significant=is_significant,
        alpha=alpha,
        interpretation=(
            f"Seasonality detected (strength={strength:.4f}, "
            f"permutation p={p_value:.4f} < alpha={alpha})"
            if is_significant
            else f"No significant seasonality (strength={strength:.4f}, "
            f"permutation p={p_value:.4f} >= alpha={alpha})"
        ),
        details={
            "period": period,
            "seasonal_var": seasonal_var,
            "residual_var": residual_var,
            "n_permutations": n_permutations,
            "strength_threshold": 0.64,
            "above_wang_threshold": bool(strength > 0.64),
        },
    )

    logger.info(
        "Seasonality test: strength=%.4f, p=%.4f, period=%d",
        strength,
        p_value,
        period,
    )
    return result


def test_heteroscedasticity(data: pd.Series, nlags: int = 5, alpha: float = 0.05) -> StatTestResult:
    """Test for heteroscedasticity using Engle's ARCH test.

    Args:
        data: Numeric pandas Series.
        nlags: Number of lags for ARCH test.
        alpha: Significance level.

    Returns:
        StatTestResult for ARCH effect presence.
    """
    clean = data.dropna().values

    arch_stat, arch_p, _, _ = het_arch(clean, nlags=nlags)
    is_significant = arch_p < alpha

    result = StatTestResult(
        test_name="ARCH Heteroscedasticity",
        statistic=float(arch_stat),
        p_value=float(arch_p),
        is_significant=is_significant,
        alpha=alpha,
        interpretation=(
            "ARCH effects detected (heteroscedastic)"
            if is_significant
            else "No ARCH effects (homoscedastic)"
        ),
        details={"nlags": nlags},
    )

    logger.info("ARCH test: stat=%.4f, p=%.4f", arch_stat, arch_p)
    return result
