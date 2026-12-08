"""One-step-ahead conditional variance models with training-only estimation."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def ewma_variance_forecast(returns, decay: float = 0.94) -> np.ndarray:
    """h[t] forecasts variance for observation t using data through t-1."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or len(r) < 2 or not np.isfinite(r).all():
        raise ValueError("returns must be a finite one-dimensional array with at least two values")
    if not 0 < decay < 1:
        raise ValueError("decay must be between zero and one")
    h = np.empty(len(r))
    h[0] = np.var(r, ddof=1)
    for i in range(1, len(r)):
        h[i] = decay * h[i - 1] + (1 - decay) * r[i - 1] ** 2
    return np.maximum(h, 1e-12)


def fit_garch11(train_returns) -> dict:
    """Fit Gaussian QMLE GARCH(1,1) on training returns only."""
    r = np.asarray(train_returns, dtype=float) * 100.0  # percentage-return units aid optimisation
    if r.ndim != 1 or len(r) < 50 or not np.isfinite(r).all():
        raise ValueError("training returns need at least 50 finite values")
    var = max(float(np.var(r)), 1e-6)

    def objective(params):
        omega, alpha, beta = params
        h = np.empty(len(r))
        h[0] = var
        for i in range(1, len(r)):
            h[i] = omega + alpha * r[i - 1] ** 2 + beta * h[i - 1]
        h = np.maximum(h, 1e-10)
        return float(0.5 * np.sum(np.log(h) + r ** 2 / h))

    initial = [max(var * 0.05, 1e-6), 0.07, 0.90]
    fit = minimize(objective, initial, method="SLSQP",
                   bounds=[(1e-10, None), (1e-8, 0.999), (1e-8, 0.999)],
                   constraints=[{"type": "ineq", "fun": lambda p: 0.999 - p[1] - p[2]}],
                   options={"maxiter": 2000, "ftol": 1e-9})
    if not fit.success:
        raise RuntimeError(f"GARCH optimisation failed: {fit.message}")
    omega, alpha, beta = fit.x
    return {"omega": float(omega), "alpha": float(alpha), "beta": float(beta),
            "training_variance_pct2": var, "objective": float(fit.fun)}


def garch_variance_forecast(returns, params: dict) -> np.ndarray:
    """Generate t-dated conditional forecasts; params must have been fit on train."""
    r = np.asarray(returns, dtype=float) * 100.0
    if r.ndim != 1 or len(r) < 2 or not np.isfinite(r).all():
        raise ValueError("returns must be a finite 1D array")
    omega, alpha, beta = params["omega"], params["alpha"], params["beta"]
    h = np.empty(len(r))
    h[0] = params["training_variance_pct2"]
    for i in range(1, len(r)):
        h[i] = omega + alpha * r[i - 1] ** 2 + beta * h[i - 1]
    return np.maximum(h / 10000.0, 1e-12)


def fit_egarch11(train_returns) -> dict:
    """Fit EGARCH(1,1) with leverage term using Gaussian QMLE."""
    r = np.asarray(train_returns, dtype=float) * 100.0
    if r.ndim != 1 or len(r) < 50 or not np.isfinite(r).all():
        raise ValueError("training returns need at least 50 finite values")
    initial_var = max(float(np.var(r)), 1e-6)
    log_initial = np.log(initial_var)
    expected_abs_z = np.sqrt(2 / np.pi)

    def objective(params):
        omega, alpha, gamma, beta = params
        log_h = np.empty(len(r))
        log_h[0] = log_initial
        for i in range(1, len(r)):
            z = r[i - 1] / np.sqrt(np.exp(np.clip(log_h[i - 1], -30, 30)))
            log_h[i] = omega + beta * log_h[i - 1] + alpha * (abs(z) - expected_abs_z) + gamma * z
        h = np.exp(np.clip(log_h, -30, 30))
        return float(0.5 * np.sum(np.log(h) + r ** 2 / h))

    initial = [0.02 * log_initial, 0.10, -0.03, 0.95]
    fit = minimize(objective, initial, method="L-BFGS-B",
                   bounds=[(-2, 2), (0.0, 2.0), (-2.0, 2.0), (0.01, 0.999)],
                   options={"maxiter": 3000, "ftol": 1e-10})
    if not fit.success:
        raise RuntimeError(f"EGARCH optimisation failed: {fit.message}")
    omega, alpha, gamma, beta = fit.x
    return {"omega": float(omega), "alpha": float(alpha), "gamma": float(gamma),
            "beta": float(beta), "initial_log_variance_pct2": log_initial,
            "objective": float(fit.fun)}


def egarch_variance_forecast(returns, params: dict) -> np.ndarray:
    r = np.asarray(returns, dtype=float) * 100.0
    if r.ndim != 1 or len(r) < 2 or not np.isfinite(r).all():
        raise ValueError("returns must be a finite 1D array")
    omega, alpha = params["omega"], params["alpha"]
    gamma, beta = params["gamma"], params["beta"]
    log_h = np.empty(len(r))
    log_h[0] = params["initial_log_variance_pct2"]
    expected_abs_z = np.sqrt(2 / np.pi)
    for i in range(1, len(r)):
        z = r[i - 1] / np.sqrt(np.exp(np.clip(log_h[i - 1], -30, 30)))
        log_h[i] = omega + beta * log_h[i - 1] + alpha * (abs(z) - expected_abs_z) + gamma * z
    return np.maximum(np.exp(np.clip(log_h, -30, 30)) / 10000.0, 1e-12)


def har_rv_forecast(returns, train_size: int) -> np.ndarray:
    """Forecast test-period variance using log daily/weekly/monthly lagged squared returns."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or not np.isfinite(r).all() or train_size < 50 or train_size >= len(r):
        raise ValueError("requires finite returns and 50 <= train_size < len(returns)")
    rv = np.maximum(r ** 2, 1e-12)
    log_rv = np.log(rv)
    x_rows, y_rows = [], []
    for t in range(22, train_size):
        x_rows.append([1.0, log_rv[t - 1], np.mean(log_rv[t - 5:t]),
                       np.mean(log_rv[t - 22:t])])
        y_rows.append(log_rv[t])
    x_train, y_train = np.asarray(x_rows), np.asarray(y_rows)
    coef = np.linalg.lstsq(x_train, y_train, rcond=None)[0]
    forecasts = np.empty(len(r) - train_size)
    for out_idx, t in enumerate(range(train_size, len(r))):
        features = np.array([1.0, log_rv[t - 1], np.mean(log_rv[t - 5:t]),
                             np.mean(log_rv[t - 22:t])])
        forecasts[out_idx] = np.exp(float(features @ coef))
    return np.maximum(forecasts, 1e-12)
