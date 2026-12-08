"""Streamlit dashboard comparing econometric volatility forecasts."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from volatilitylab.data import simulate_garch_returns, fetch_yahoo_returns
from volatilitylab.models import (ewma_variance_forecast, fit_garch11, garch_variance_forecast,
                                  fit_egarch11, egarch_variance_forecast, har_rv_forecast)
from volatilitylab.evaluation import forecast_metrics, diebold_mariano
from volatilitylab.risk import normal_var, kupiec_test

st.set_page_config(page_title="VolatilityLab", layout="wide")
st.title("VolatilityLab")
st.caption("One-step conditional variance research; forecasts on holdout use parameters estimated on train only.")
with st.sidebar:
    source = st.radio("Data source", ["Synthetic", "Yahoo Finance"])
    ticker = st.text_input("Ticker (Yahoo only)", "SPY")
    days = st.slider("Synthetic days", 800, 4000, 2500, 200)
    seed = st.number_input("Random seed", 0, 99999, 42)
    split_pct = st.slider("Training share", 60, 85, 70, 5)
returns = simulate_garch_returns(days, int(seed)) if source == "Synthetic" else fetch_yahoo_returns(ticker, "10y")
train_size = int(len(returns) * split_pct / 100)
if train_size < 100 or len(returns) - train_size < 30:
    st.error("Increase sample size to provide a meaningful train and holdout split.")
    st.stop()
train = returns.iloc[:train_size]
test = returns.iloc[train_size:]
garch_params = fit_garch11(train)
egarch_params = fit_egarch11(train)
ewma_all = ewma_variance_forecast(returns.to_numpy())
garch_all = garch_variance_forecast(returns.to_numpy(), garch_params)
egarch_all = egarch_variance_forecast(returns.to_numpy(), egarch_params)
har_test = har_rv_forecast(returns.to_numpy(), train_size)
actual = test.to_numpy() ** 2
forecasts = {
    "EWMA": ewma_all[train_size:],
    "GARCH(1,1)": garch_all[train_size:],
    "EGARCH(1,1)": egarch_all[train_size:],
    "HAR-RV": har_test,
}
metrics = pd.DataFrame({name: forecast_metrics(actual, forecast) for name, forecast in forecasts.items()}).T
st.subheader("Out-of-sample forecast comparison")
st.dataframe(metrics.style.format("{:.6f}"), use_container_width=True)
forecast_frame = pd.DataFrame(forecasts, index=test.index)
forecast_frame["realised_squared_return"] = actual
st.plotly_chart(px.line(forecast_frame, title="Holdout conditional variance forecasts"),
                use_container_width=True)
st.subheader("Diebold–Mariano loss comparison (QLIKE)")
selected = st.selectbox("Model A", list(forecasts), index=2)
other = [x for x in forecasts if x != selected]
selected_b = st.selectbox("Model B", other, index=0)
loss_a = np.log(forecasts[selected]) + actual / forecasts[selected]
loss_b = np.log(forecasts[selected_b]) + actual / forecasts[selected_b]
st.json(diebold_mariano(loss_a, loss_b))
st.subheader("Normal VaR calibration")
tail = st.selectbox("Tail probability", [0.01, 0.025, 0.05], index=0)
sigma = np.sqrt(forecasts[selected])
var = normal_var(sigma, tail)
st.json(kupiec_test(test.to_numpy(), var, tail))
st.download_button("Download holdout forecasts", forecast_frame.to_csv(), "volatility_forecasts.csv", "text/csv")
st.info("Kupiec tests unconditional exception frequency only; add exception-independence and conditional-coverage tests before operational risk use.")
