"""Parametric Value-at-Risk and Kupiec unconditional-coverage diagnostic."""
from __future__ import annotations
import numpy as np
from scipy import stats


def normal_var(conditional_sigma, tail_probability: float = 0.01) -> np.ndarray:
    sigma = np.asarray(conditional_sigma, dtype=float)
    if not 0 < tail_probability < 0.5:
        raise ValueError("tail_probability must be between zero and 0.5")
    if (sigma <= 0).any() or not np.isfinite(sigma).all():
        raise ValueError("conditional sigma must be finite and positive")
    return -stats.norm.ppf(tail_probability) * sigma


def kupiec_test(returns, var_loss, tail_probability: float = 0.01) -> dict:
    """Unconditional coverage LR test; VaR is expressed as positive loss threshold."""
    r = np.asarray(returns, dtype=float)
    v = np.asarray(var_loss, dtype=float)
    if r.shape != v.shape or r.ndim != 1 or len(r) == 0:
        raise ValueError("returns and VaR must be equal-length non-empty vectors")
    if not 0 < tail_probability < 1 or (v < 0).any():
        raise ValueError("invalid tail probability or VaR threshold")
    exceptions = int(np.sum(r < -v))
    n = len(r)
    p_hat = exceptions / n
    eps = 1e-12
    p0 = np.clip(tail_probability, eps, 1 - eps)
    ph = np.clip(p_hat, eps, 1 - eps)
    log_l_null = (n - exceptions) * np.log(1 - p0) + exceptions * np.log(p0)
    log_l_alt = (n - exceptions) * np.log(1 - ph) + exceptions * np.log(ph)
    lr = float(max(0.0, -2 * (log_l_null - log_l_alt)))
    return {"observations": n, "exceptions": exceptions,
            "exception_rate": float(p_hat), "expected_rate": tail_probability,
            "lr_statistic": lr, "p_value": float(stats.chi2.sf(lr, df=1))}
