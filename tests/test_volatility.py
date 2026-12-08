import numpy as np
import pytest
from volatilitylab.data import simulate_garch_returns
from volatilitylab.models import (ewma_variance_forecast, fit_garch11, garch_variance_forecast,
                                  fit_egarch11, egarch_variance_forecast, har_rv_forecast)
from volatilitylab.evaluation import forecast_metrics, diebold_mariano
from volatilitylab.risk import normal_var, kupiec_test


def test_synthetic_series_is_reproducible():
    a = simulate_garch_returns(500, seed=8)
    b = simulate_garch_returns(500, seed=8)
    assert a.equals(b)


def test_ewma_forecast_positive_and_aligned():
    r = simulate_garch_returns(300, seed=4).to_numpy()
    h = ewma_variance_forecast(r)
    assert len(h) == len(r)
    assert np.isfinite(h).all() and (h > 0).all()


def test_garch_fit_and_forecasts_positive():
    r = simulate_garch_returns(500, seed=1).to_numpy()
    params = fit_garch11(r[:350])
    h = garch_variance_forecast(r, params)
    assert params["alpha"] >= 0 and params["beta"] >= 0
    assert params["alpha"] + params["beta"] < 1
    assert np.isfinite(h).all() and (h > 0).all()


def test_egarch_fit_and_forecasts_positive():
    r = simulate_garch_returns(500, seed=2).to_numpy()
    params = fit_egarch11(r[:350])
    h = egarch_variance_forecast(r, params)
    assert np.isfinite(h).all() and (h > 0).all()


def test_har_forecasts_test_horizon():
    r = simulate_garch_returns(500, seed=3).to_numpy()
    h = har_rv_forecast(r, 350)
    assert len(h) == 150
    assert np.isfinite(h).all() and (h > 0).all()


def test_forecast_metrics_and_dm_are_finite():
    rng = np.random.default_rng(5)
    actual = rng.uniform(0.00001, 0.0005, 150)
    f1 = actual * 1.1
    f2 = actual * 1.5
    assert forecast_metrics(actual, f1)["qlike"] < forecast_metrics(actual, f2)["qlike"]
    result = diebold_mariano(np.abs(actual - f1), np.abs(actual - f2))
    assert np.isfinite(result["statistic"])


def test_var_and_kupiec():
    rng = np.random.default_rng(6)
    r = rng.normal(0, 0.01, 1000)
    var = normal_var(np.full(1000, 0.01), 0.01)
    result = kupiec_test(r, var, 0.01)
    assert result["observations"] == 1000
    assert 0 <= result["exception_rate"] <= 1


def test_invalid_garch_parameters_raise():
    with pytest.raises(ValueError):
        simulate_garch_returns(200, omega=1e-5, alpha=0.8, beta=0.3)
