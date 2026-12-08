# Research protocol

## Forecast target
The target is one-step-ahead daily variance, proxied by the next observed daily return squared. This proxy is noisy. Intraday realised variance is preferable when appropriate data are available.

## Chronological split
The sample is divided chronologically. GARCH and EGARCH parameters are fitted only on the training return series. The variance recursion for each holdout date uses observations available through the preceding date. HAR-RV regression coefficients are also trained only on the pre-holdout sample.

## Model assumptions
- EWMA uses a fixed decay parameter.
- GARCH(1,1) uses Gaussian quasi-maximum likelihood and percentage-return units for numerical stability.
- EGARCH(1,1) models log variance and includes an asymmetric standardised-shock term.
- HAR-RV uses lagged daily, trailing five-day and trailing 22-day mean log squared returns.

## Forecast scoring
MSE and MAE measure variance forecast error. QLIKE is computed as log(forecast variance) + realised variance / forecast variance. Lower loss is preferred. Model comparison uses a two-sided Diebold–Mariano statistic with Bartlett-weighted HAC long-run variance.

## Tail risk
Normal VaR assumes conditionally Gaussian returns. Kupiec unconditional coverage checks whether the observed exception rate is consistent with the selected tail probability. It does not test serial dependence of exceptions. Add Christoffersen independence and conditional-coverage tests for broader validation.

## Reproducibility and caveats
Synthetic returns are seeded. Yahoo Finance data require network and provider availability. Delisted assets, corporate actions, timezone mismatches and missing observations can bias empirical results. Do not tune on the final test period. Record data retrieval dates, versions, parameters and seed values for any reported result.
