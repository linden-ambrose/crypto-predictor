# Real-data engineering pilot validation results

Validation: January–June 2025 UTC; final July–December holdout unscored.
Fixed configuration: ridge alpha 10, nominal 80% intervals, one configuration; no tuning.
Fit 2023–September 2024, calibration October–December 2024; labels purged at every boundary.
Raw universe: Coinbase Exchange BTC-USD and ETH-USD, deliberately selected engineering assets.
Historical publication times are unknown: assume completed close+60 seconds availability.
Targets: exact close-to-close log returns. No execution prices, costs, portfolio returns or live orders.

## Pooled across assets

MAE, RMSE, width and interval score are in original log-return units. Coverage is a fraction.

| Horizon | Model | n | MAE | RMSE | Coverage | Width | Interval score |
|---|---|---:|---:|---:|---:|---:|---:|
| 3h | zero_return | 8682 | 0.00784516 | 0.01227880 | 0.00012 | 0.00000000 | 0.07845161 |
| 3h | trailing_volatility | 8682 | 0.00784516 | 0.01227880 | 0.80569 | 0.02638134 | 0.04206477 |
| 3h | ridge | 8682 | 0.00782680 | 0.01228039 | 0.79314 | 0.02239457 | 0.04294648 |
| 24h | zero_return | 8640 | 0.02347813 | 0.03493115 | 0.00012 | 0.00000000 | 0.23478129 |
| 24h | trailing_volatility | 8640 | 0.02347813 | 0.03493115 | 0.77002 | 0.07469097 | 0.12659949 |
| 24h | ridge | 8640 | 0.02360337 | 0.03511643 | 0.79329 | 0.07099518 | 0.12511431 |
| 168h | zero_return | 8352 | 0.05768394 | 0.08318898 | 0.00000 | 0.00000000 | 0.57683938 |
| 168h | trailing_volatility | 8352 | 0.05768394 | 0.08318898 | 0.77347 | 0.19982047 | 0.33923024 |
| 168h | ridge | 8352 | 0.06060096 | 0.08605540 | 0.75826 | 0.18322905 | 0.32819840 |

Ridge MAE is 0.23% lower at 3h, 0.53% higher at 24h, and 5.06% higher at 168h than zero-return.
These are descriptive comparisons from a single selected two-asset period. No statistically established
forecasting advantage or model promotion follows. Hourly targets overlap, horizons share outcomes,
and no paired time-block uncertainty analysis was used. Ridge pooled interval coverage is below
its nominal 80% at 168h; asset-level coverage shows substantial differences.

## By asset

| Asset | Horizon | Model | n | MAE | Coverage | Width | Interval score |
|---|---|---|---:|---:|---:|---:|---:|
| BTC-USD | 3h | zero_return | 4341 | 0.00594319 | 0.00000 | 0.00000000 | 0.05943187 |
| BTC-USD | 3h | trailing_volatility | 4341 | 0.00594319 | 0.80258 | 0.02021430 | 0.03176840 |
| BTC-USD | 3h | ridge | 4341 | 0.00597007 | 0.83414 | 0.01981056 | 0.03282526 |
| BTC-USD | 24h | zero_return | 4320 | 0.01741072 | 0.00000 | 0.00000000 | 0.17410722 |
| BTC-USD | 24h | trailing_volatility | 4320 | 0.01741072 | 0.77685 | 0.05730887 | 0.09097048 |
| BTC-USD | 24h | ridge | 4320 | 0.01768341 | 0.82037 | 0.05982031 | 0.09179124 |
| BTC-USD | 168h | zero_return | 4176 | 0.04089161 | 0.00000 | 0.00000000 | 0.40891610 |
| BTC-USD | 168h | trailing_volatility | 4176 | 0.04089161 | 0.81011 | 0.15362655 | 0.22141082 |
| BTC-USD | 168h | ridge | 4176 | 0.04344847 | 0.82783 | 0.16428274 | 0.22375781 |
| ETH-USD | 3h | zero_return | 4341 | 0.00974714 | 0.00023 | 0.00000000 | 0.09747135 |
| ETH-USD | 3h | trailing_volatility | 4341 | 0.00974714 | 0.80880 | 0.03254839 | 0.05236113 |
| ETH-USD | 3h | ridge | 4341 | 0.00968353 | 0.75213 | 0.02497858 | 0.05306769 |
| ETH-USD | 24h | zero_return | 4320 | 0.02954554 | 0.00023 | 0.00000000 | 0.29545535 |
| ETH-USD | 24h | trailing_volatility | 4320 | 0.02954554 | 0.76319 | 0.09207307 | 0.16222850 |
| ETH-USD | 24h | ridge | 4320 | 0.02952333 | 0.76620 | 0.08217005 | 0.15843738 |
| ETH-USD | 168h | zero_return | 4176 | 0.07447627 | 0.00000 | 0.00000000 | 0.74476266 |
| ETH-USD | 168h | trailing_volatility | 4176 | 0.07447627 | 0.73683 | 0.24601440 | 0.45704965 |
| ETH-USD | 168h | ridge | 4176 | 0.07775344 | 0.68870 | 0.20217537 | 0.43263899 |

Full precision scores, coefficients, training-only preprocessing, calibration, configuration,
data provenance and predictions are in ignored `runs/coinbase-pilot-reviewed/`.
The final committed-source reproduction is `runs/coinbase-pilot-final/`.
Independent verifier checks original-unit scores, matched events, chronology and immutable raw cache.
See QA_PILOT.md for independent results and README.md for commands.

Dataset digest: `40ac82549ca10016347472311f3376b979a7db92d86ff8adfeaa154b251689c6`.
Each asset has 26,296 observed hourly candles out of 26,304 expected, with eight missing.
Missing intervals are retained as NaN and their exact endpoint labels are invalid.
No holdout features or targets enter fitting, calibration, early stopping or model selection.
