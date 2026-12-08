"""Forecast-loss metrics and HAC-variance Diebold-Mariano comparison."""
from __future__ import annotations
import numpy as np
from scipy import stats


def forecast_metrics(actual_variance, forecast_variance) -> dict:
    actual = np.asarray(actual_variance, dtype=float)
    forecast = np.asarray(forecast_variance, dtype=float)
    if actual.shape != forecast.shape or actual.ndim != 1 or len(actual) == 0:
        raise ValueError("actual and forecast must be equal-length non-empty vectors")
    if not np.isfinite(actual).all() or not np.isfinite(forecast).all():
        raise ValueError("inputs must be finite")
    if (actual < 0).any() or (forecast <= 0).any():
        raise ValueError("actual variance must be non-negative and forecasts positive")
    error = actual - forecast
    qlike = np.log(forecast) + actual / forecast
    return {"mse": float(np.mean(error ** 2)), "mae": float(np.mean(np.abs(error))),
            "qlike": float(np.mean(qlike))}


def diebold_mariano(loss_a, loss_b, max_lag: int | None = None) -> dict:
    """Two-sided DM test with Bartlett/Newey-West long-run variance estimate."""
    a, b = np.asarray(loss_a, dtype=float), np.asarray(loss_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 10:
        raise ValueError("loss vectors must have equal length of at least 10")
    d = a - b
    if not np.isfinite(d).all():
        raise ValueError("loss vectors must be finite")
    n = len(d)
    lag = min(int(np.floor(4 * (n / 100) ** (2 / 9))) if max_lag is None else int(max_lag), n - 1)
    centered = d - d.mean()
    lrv = float(np.dot(centered, centered) / n)
    for k in range(1, lag + 1):
        gamma = float(np.dot(centered[k:], centered[:-k]) / n)
        lrv += 2 * (1 - k / (lag + 1)) * gamma
    variance_mean = max(lrv / n, 1e-20)
    statistic = float(d.mean() / np.sqrt(variance_mean))
    pvalue = float(2 * stats.norm.sf(abs(statistic)))
    return {"mean_loss_difference_a_minus_b": float(d.mean()),
            "statistic": statistic, "p_value": pvalue, "n": n, "hac_lag": lag}
