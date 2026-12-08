# VolatilityLab — Econometric Volatility Forecasting

A reproducible research framework comparing EWMA, GARCH(1,1), EGARCH and HAR-RV volatility forecasts, with strict chronological evaluation, forecast-loss metrics, Diebold–Mariano comparison and Value-at-Risk backtesting.

> **Data scope:** By default, this project uses reproducible synthetic daily returns generated from a GARCH process. Optional Yahoo Finance download is available for exploratory analysis. Historical fitted results are not investment advice and do not establish future risk or returns.

## Research questions
- Do asymmetric volatility models improve forecasts during negative-return shocks?
- How do conditional variance forecasts compare out of sample?
- Which models minimize QLIKE, MAE and MSE on a forward holdout?
- Are forecast losses materially different under a Diebold–Mariano test?
- Are Gaussian one-day VaR forecasts correctly calibrated under Kupiec unconditional-coverage testing?

## Models
- **EWMA:** exponentially weighted variance with configurable decay.
- **GARCH(1,1):** conditional variance with ARCH and GARCH terms, fit by Gaussian quasi-maximum likelihood.
- **EGARCH(1,1):** log-variance recursion with leverage/asymmetry term.
- **HAR-RV:** log realised-variance regression using daily, weekly and monthly lagged realised variance.

Model parameters are fitted on the training period only. Holdout conditional variance forecasts update recursively using previously observed returns, never the current day's return.

## Quick start
Python 3.10+:

    git clone https://github.com/harryson22102004/volatilitylab-econometric-forecasting
    cd volatilitylab-econometric-forecasting
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pip install -e .
    streamlit run app.py

Tests:

    pytest -q

Synthetic data:

    python -m volatilitylab.data --output data/synthetic_returns.csv --days 2500 --seed 42

Optional public-market data (network required):

    python -m volatilitylab.data --ticker SPY --period 10y --output data/spy_returns.csv

## Evaluation design
1. Chronological train/test split.
2. Fit GARCH and EGARCH parameters using training returns only.
3. Initialise holdout forecasts from the terminal training variance state.
4. Update one-step forecasts using prior observed returns.
5. Compare forecast variance with next-period squared returns.
6. Report MSE, MAE and QLIKE; compare model loss differentials using a HAC-variance Diebold–Mariano statistic.
7. Backtest normal VaR at selected tail probability using a Kupiec unconditional-coverage test.

## Important limitations
- Squared daily returns are a noisy proxy for latent variance; high-frequency realised volatility is preferable when available.
- Gaussian QMLE is a modelling assumption. Heavy tails and jumps can materially affect tail-risk forecasts.
- The HAR implementation uses squared returns as realised-variance proxy rather than intraday realised variance.
- The Kupiec test checks unconditional exception frequency only; it does not test exception independence or conditional coverage.
- Model selection and parameter tuning must be done without looking at the final holdout.

## Structure
    src/volatilitylab/
      data.py       # synthetic and optional market return data
      models.py     # EWMA, GARCH, EGARCH, HAR-RV
      evaluation.py # MSE, MAE, QLIKE and DM test
      risk.py       # normal VaR and Kupiec coverage
    app.py
    docs/research_protocol.md
    tests/

## Extensions
Add Student-t innovations, GJR-GARCH, stochastic volatility, intraday RV, realised kernels, forecast combinations, block-bootstrap uncertainty, VaR independence tests and Expected Shortfall backtesting.
