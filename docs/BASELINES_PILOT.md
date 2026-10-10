# Fixed real-data baseline pilot

`crypto_predictor.real_baselines.evaluate_baselines(PilotArrays)` compares three
CPU NumPy baselines on exactly matched valid asset/horizon outcomes:

- Zero log return (last price), with a degenerate zero-width interval.
- Zero log return with a normal-reference interval using causal trailing hourly
  volatility times the square root of elapsed-hour horizon. This independence
  approximation does not establish calibration or a full probability model.
- Ridge regression, separately for each asset and horizon, with fixed alpha 10.
  The squared-error point output targets a conditional mean. Equal-tail empirical
  residual quantiles from a chronological training calibration block form the
  interval, expanded if needed to contain that point mean.

Fit origins start in January 2023 and stop strictly before October 1, 2024.
Fit labels must also be available strictly before October 1. Missing values are
imputed with observed fit-only means, then standardized with fit-only standard
deviations; missing indicators are appended. All-unavailable or constant
columns use a scale of one. Preprocessing is fitted separately on each
asset/horizon's eligible fit rows. The unpenalized intercept and coefficients
are frozen before calibration.

Calibration origins are October–December 2024 and their labels must be
available strictly before January 1, 2025. The fitted model is never refitted
following calibration. There is no alpha search, model selection, or tuning.

Validation origins are January–June 2025. Labels must be available strictly
before July 1, 2025. Each horizon has its own maturity purge; within a horizon
all three baselines use the same valid origin/label mask and require finite
nonnegative trailing volatility. Missing or nonfinite eligible labels are
excluded. Empty fit or calibration sets are blocking errors. Empty validation
sets report count zero and null metrics. Holdout rows from July 2025 onward
are not accessed for preprocessing, fitting, calibration, or scoring.

Scores are MAE, RMSE, central-80% coverage, interval width, and the proper
interval score, in original log-return units. Every asset/horizon and pooled
horizon records its sample count. Cumulative horizons overlap; these metrics
are descriptive and do not supply independent-observation significance tests.
A center and interval do not justify event probabilities.

The return dictionary contains fixed configuration, scores, validation-only
long-form predictions, provenance/partition metadata, and JSON-serializable
fitted preprocessing, coefficient, and residual-quantile state. Untrained zero
and volatility baselines use null latest-training-label fields. Ridge fields
include calibration-label endpoints because those labels determine intervals.
No live trading or GPU jobs are performed.
