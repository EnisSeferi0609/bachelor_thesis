"""
Evaluation metrics module.

Computes classification metrics and statistical tests for model comparison.
"""

import numpy as np
from scipy import stats


def diebold_mariano_test(
    loss_benchmark: np.ndarray,
    loss_challenger: np.ndarray,
    h: int,
    alternative: str = "two-sided"
) -> dict:
    """
    Diebold-Mariano test with Harvey-Leybourne-Newbold small-sample correction.

    Tests H0: E[loss_benchmark] = E[loss_challenger].
    Uses Newey-West HAC variance (Bartlett kernel, h-1 lags) and applies the
    HLN finite-sample correction, comparing the adjusted statistic to
    a t(n-1) distribution instead of N(0,1).
    """
    # Loss differential: d_t = loss_benchmark - loss_challenger
    # Positive d means benchmark is worse
    d = loss_benchmark - loss_challenger

    n = len(d)
    d_mean = np.mean(d)

    # Newey-West HAC variance with Bartlett kernel, lag length = h-1
    max_lag = h - 1
    gamma_0 = np.var(d, ddof=1)
    variance = gamma_0
    for lag in range(1, max_lag + 1):
        if lag < n:
            gamma_lag = np.cov(d[:-lag], d[lag:])[0, 1]
            weight = 1 - lag / (max_lag + 1)
            variance += 2 * weight * gamma_lag

    # Standard error of sample mean d_bar
    se = np.sqrt(variance / n)

    # Raw DM test statistic
    if se > 0:
        dm_stat = d_mean / se
    else:
        dm_stat = np.inf if d_mean > 0 else -np.inf if d_mean < 0 else 0.0

    # Harvey, Leybourne & Newbold (1997) small-sample correction.
    # Multiplies the statistic by sqrt((n+1-2h+h(h-1)/n)/n) and uses t(n-1).

    hln_factor = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_stat_hln = dm_stat * hln_factor

    # P-value using t(n-1) distribution
    if alternative == "two-sided":
        p_value = 2 * (1 - stats.t.cdf(np.abs(dm_stat_hln), df=n - 1))
    elif alternative == "less":
        # H1: d > 0 (challenger better); right-tailed
        p_value = 1 - stats.t.cdf(dm_stat_hln, df=n - 1)
    elif alternative == "greater":
        # H1: d < 0 (benchmark better); left-tailed
        p_value = stats.t.cdf(dm_stat_hln, df=n - 1)
    else:
        raise ValueError(f"Unknown alternative: {alternative}")

    return {
        'test_statistic': dm_stat_hln,
        'dm_stat_raw': dm_stat,
        'p_value': p_value,
        'mean_diff': d_mean,
        'std_error': se
    }
