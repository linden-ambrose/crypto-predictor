# Bounded LTC-only research specification

Status: prespecified implementation; no LTC predictive results claimed here.
LTC-USD is the sole feature and target asset. Preserve BTC/ETH caches, weights,
experiments and results. Fetch Coinbase completed hourly candles from 2023-01-01
through 2026-01-01 exclusive into a separate immutable cache. No live orders.

## Data gate and chronology

The verified loader checks immutable raw hashes and manifest statistics. Before
any fitting, save `audit.json` with per-period observed/missing counts, contiguous
gaps, first/last observed forecasts, exact cutoffs and matured label counts.
Require the complete dense Jan2023–Dec2025 grid, at least 95% observed origins per
period, observed first/last period origins, no missing stretch exceeding 24 hours,
and nonempty matured labels at every horizon. Failed coverage blocks fitting;
retain the audit/failure and propose changed boundaries before any changed run.
These are engineering admission rules, not statistical guarantees.

Fit before 2024-07-01; development July–September2024; calibration
October–December2024; validation January–June2025. Forecasts use the completed
close plus an assumed 60-second publication lag. Targets are exact close-to-close
log returns at 3/24/168 hours, with label endpoints and assumed availability both
strictly before the relevant cutoff. Missing endpoints stay invalid. July–
December2025 holdout is unscored. Its audit reports candle availability only, never labels or metrics.

Fit preprocessing and target RMS only on matured fit data. Reuse the existing
fixed baseline functions, masking all July–September development labels and
pre-July labels unavailable by July before baseline fitting. Calibrate only on
October–December. Thus ridge and the learned model share the July fit cutoff.
A validation origin is eligible only if all three LTC horizons are valid,
matured before July2025, with a valid origin and finite causal trailing volatility.
All models must save exactly this same set of events; mismatch is an error.
The audit records excluded events by horizon, including the approximately168h
validation tail and origins lost when another horizon is unavailable.

## Fixed CPU screening experiment

One existing independent numerical model, seed7, one CPU thread, hidden32,
existing nonlinear encoder/head and single-asset attention, batch256, Adam
learning rate0.001, weight decay0.0001, maximum12 epochs, patience3 and minimum
improvement0.0001. Development loss selects the checkpoint. No sweep, peer
assets, joint model, GPU job, new architecture or framework. Existing gradient
checks are blocking; reload must reproduce all validation forecasts within1e-6.

Reuse ridge alpha10, zero return, and trailing volatility baselines. Save raw
and separately calibrated small-model forecasts, baseline state, checkpoint,
configuration, source/data hashes, partitions, failures and metrics. Report
MAE, quantile loss, interval score, coverage and width by horizon, in log-return
units. Compare paired losses using shared 336-hour calendar blocks,1000 draws,
seed2026, preserving gaps and dependent horizons. One-seed validation results
are descriptive screening, not promotion or profitability evidence. Independent
QA is required before interpreting results or proposing a larger experiment.

## Prespecified later Phi-4 representation comparison

Only after verified LTC data and CPU results pass independent QA, retain the
selected Microsoft Phi-4 revision
`2db69c1c3e91a05d2c64a3185acfbaf36f744e25` and frozen NF4/BF16 backbone. No Phi-4
training is part of this entrypoint. Only systems may launch approved GPU jobs
through the shared project lock.

Use the identical LTC features/masks, partitions, targets and eligible origins:

1. Compressed: flatten all three feature/missingness buckets in fixed order into
   one learned history token with explicit composite temporal identity, followed
   by one LTC query/readout token.
2. Ordered scales: three history tokens in distant/intermediate/recent order,
   followed by the same LTC query/readout token. Give each token explicit elapsed
   hour identity and scale identity: distant ages24–167h, intermediate3–23h,
   recent0–2h relative to origin. Preserve order within each numerical bucket's
   first/last feature definitions. Position indices alone do not identify durations.

Both representations contain the same available summaries; more tokens add no
raw history. A single compressed history token provides no temporal attention
over the original history, and the query cannot restore discarded information. The existing summaries preserve first/last/min/max/cumulative values
but do not encode every historical path. Maintain original causal attention,
all context before query, and verified gradients from loss through the frozen
backbone to the numerical encoder. Record changed encoder parameter counts;
token count and parameterization are explicit experimental differences. Fixed
seed7 and a provisional maximum12 epochs/patience3 apply to that later proposal;
systems must confirm a bounded GPU runtime and actual representation memory
probe before admitting any training;
no representation selection is made using the final holdout.

## Reproduction

Run from project root with its existing Python environment:

```
.venv/bin/python -m crypto_predictor.ltc_pilot --cache data/coinbase-ltc sample
.venv/bin/python -m crypto_predictor.ltc_pilot --cache data/coinbase-ltc fetch
.venv/bin/python -m crypto_predictor.ltc_pilot --cache data/coinbase-ltc audit --output runs/ltc-audit.json
.venv/bin/python -m crypto_predictor.ltc_pilot --cache data/coinbase-ltc baselines --output runs/ltc-baselines
.venv/bin/python -m crypto_predictor.ltc_pilot --cache data/coinbase-ltc small --output runs/ltc-small
.venv/bin/python -m crypto_predictor.ltc_pilot evaluate --run runs/ltc-small --output runs/ltc-reproduced.json
```

`small` repeats matched baselines within its fresh run and records the comparison.
Every run uses an unused directory; existing artifacts are never overwritten.
Do not run fitting commands until the verified audit passes. Synthetic fixture tests
validate implementation only and establish no predictive performance.
