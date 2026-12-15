# LTC real cache and baseline resumption, 2026-10-13

Actual cache engineering gate: PASS. Baseline-only evaluation completed. These are worker execution findings; independent advanced QA remains required before experiment promotion or interpreting forecasting skill. No learned numerical fit, GPU job, fetch, venue substitution, environment change or order was performed.

## Scope and provenance

LTC-USD is the sole feature and target asset, Coinbase Exchange, hourly UTC raw candles from 2023-01-01 inclusive through 2026-01-01 exclusive. Publication availability is assumed close+60 seconds; historical publication timing is unobserved. The immutable existing cache was complete as an acquisition artifact and reused without refetching; missing exchange candles stay unavailable.

Approved data/baselines assignment: source GLiDE, standard/data/single/none, requested effective gpt-6.1-sol/medium. Actual identity is overseer runtime evidence, not inferred here from the requested handoff. Exclusive worker output is this report; all commands ran in `.worktrees/data`, using the main absolute CPU environment and ignored main run artifacts. Root owns STATUS/integration and links separate independent advanced QA.

Data version: `4bd80fb1f99414adab71cd0b93b3aaa4cb6a933c3c718c1e0cb584f3fc28966a`. Independently rehashed 110 raw responses, recomputed the manifest version, and found 26294 unique observed candles on the complete 26,304-hour grid. No raw hashes or conflicting duplicate values failed. All six recorded source hashes match the reviewed hashes in `docs/QA_LTC.md`; run commit `ca9c3b72526fc9b8549c5bdcac9c1e591da17f8f` is supplemented by exact source hashes because the prepared worktree is dirty. Manifest retains full source/data provenance.

## Coverage and exact labels

| Period | Expected forecast origins | Observed | Missing | Matured 3/24/168h labels |
| --- | ---: | ---: | ---: | --- |
| fit | 13127 | 13122 | 5 | [13116, 13093, 12949] |
| dev | 2208 | 2208 | 0 | [2205, 2184, 2040] |
| calibration | 2208 | 2208 | 0 | [2205, 2184, 2040] |
| validation | 4344 | 4344 | 0 | [4341, 4320, 4176] |
| holdout_availability_only | 4416 | 4411 | 5 | availability only |

All period boundaries are observed; every missing stretch is five hours, below the prespecified 24-hour limit, and every period exceeds 95% coverage. The 26,304th close at 2026-01-01 00:00 UTC has its forecast availability after the cache bound, so forecast-period counts total 26,303; the full raw candle grid still includes that last candle.

Missing candle **open** timestamps (inclusive hourly ranges): 2023-03-04 17:00–21:00 UTC; 2025-10-25 16:00–20:00 UTC. Close times are one hour later; audit forecast times are close+60s. The latter gap is reported only as holdout availability.

Fit January2023–June2024; development July–September2024 excluded from baseline fit; calibration October–December2024; validation January–June2025. Every selected label endpoint and assumed label availability must be strictly before its period cutoff. Independent bounded raw checks cover 24 label samples across fit/dev/calibration/validation, including period tails, and 15 exact missing-endpoint cases from the pre-holdout gap. No nearby-price replacement or forward fill is used. The verifier independently recomputes saved validation targets from raw close fields for all 37,584 records, requiring exact origin+h*3600 endpoints and matching target values within float32 tolerance 1e-7.

Common validation selection retains 4,176 origins / 12,528 horizon events, each present once per model (37,584 records total). All model event sets, labels and datasets agree. Individually eligible labels are 4,341/4,320/4,176; common selection excludes a further 165/144/0 events by horizon. July–December2025 labels and results are unscored; holdout matured-label count remains null.

## Baseline results

One fixed configuration: ridge alpha10, fit-only imputation/scaling, calibrated equal-tail residual intervals; zero-return point/zero-width interval; trailing 24-hour volatility scaled by sqrt(h) with nominal 80% normal interval. No refit after development. Ridge interval calibration uses October–December only. All errors, widths and scores below are in original log-return units; coverage is a fraction. Each row has n=4,176.

| Model | Horizon h | MAE | RMSE | Quantile loss | Interval score | Coverage | Width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero_return | 3 | 0.01161722 | 0.01694904 | 0.00580861 | 0.11617224 | 0.00502874 | 0.00000000 |
| zero_return | 24 | 0.03401053 | 0.04788432 | 0.01700526 | 0.34010525 | 0.00215517 | 0.00000000 |
| zero_return | 168 | 0.07970071 | 0.10285635 | 0.03985035 | 0.79700709 | 0.00047893 | 0.00000000 |
| trailing_volatility | 3 | 0.01161722 | 0.01694904 | 0.00389049 | 0.05862853 | 0.81082375 | 0.03900671 |
| trailing_volatility | 24 | 0.03401053 | 0.04788432 | 0.01152365 | 0.17565689 | 0.78424330 | 0.11032762 |
| trailing_volatility | 168 | 0.07970071 | 0.10285635 | 0.02649372 | 0.39630799 | 0.78855364 | 0.29189946 |
| ridge | 3 | 0.01156753 | 0.01697772 | 0.00394608 | 0.06054479 | 0.80435824 | 0.03540422 |
| ridge | 24 | 0.03424638 | 0.04819974 | 0.01165607 | 0.17845037 | 0.78544061 | 0.10454340 |
| ridge | 168 | 0.08867127 | 0.11140917 | 0.02794312 | 0.39493729 | 0.84123563 | 0.31561098 |

RMSE, MAE, interval score, coverage and width were independently calculated from saved validation records by the worker verifier; other reported scores are the approved evaluator outputs. This worker check does not replace independent QA. The baseline-only evaluator returns no paired bootstrap comparisons (`bootstrap=null`); no learned comparison is present. Point errors and interval behavior are descriptive, with overlapping targets, and establish neither skill nor profitability. A zero-width zero-return interval is a point baseline and has near-zero empirical coverage.

## Executed commands and artifacts

All three substantive commands exited0, with logs retained. Workdir `/home/linde/Desktop/crypto-predictor/.worktrees/data`:

```bash
/home/linde/Desktop/crypto-predictor/.venv/bin/python -m crypto_predictor.ltc_pilot --cache /home/linde/Desktop/crypto-predictor/data/coinbase-ltc audit --output /home/linde/Desktop/crypto-predictor/runs/ltc-resume/data-audit.json > /home/linde/Desktop/crypto-predictor/runs/ltc-resume/data-audit.log 2>&1
/home/linde/Desktop/crypto-predictor/.venv/bin/python -m crypto_predictor.ltc_pilot --cache /home/linde/Desktop/crypto-predictor/data/coinbase-ltc baselines --output /home/linde/Desktop/crypto-predictor/runs/ltc-resume/baselines > /home/linde/Desktop/crypto-predictor/runs/ltc-resume/baselines.log 2>&1
/home/linde/Desktop/crypto-predictor/.venv/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-resume/verify_data_baselines.py > /home/linde/Desktop/crypto-predictor/runs/ltc-resume/data-baseline-verification.log 2>&1
```

Artifacts under ignored `runs/ltc-resume/`: `data-audit.json`, `data-baseline-verification.json` and its reusable verification script/log; `baselines/audit.json`, `baseline-state.json`, `baseline-predictions.jsonl`, `evaluation.json`, `manifest.json`. Source hashes and configuration/split boundaries are in manifest; state retains preprocessing/coefficient/residual parameters and actual fit/calibration counts. Baseline run runtime is 1.409 seconds as measured internally from run entry to manifest creation, excluding process startup.

Saved prediction SHA-256: `3eae4eef52d8b2e2065d2105425adeeee1a5c3bbb2ef22f962739c170c6d0e69`.

Remaining gates: independent advanced review of actual cache, exact labels, fitting/calibration chronology and reproduced metrics; separate systems-owned locked LTC packing probe before any proposed Phi-4 real fit. The requested smooth mean/variance learned objective has no established implementation/specification in this task and remains a user clarification blocker; no quantile learned training was substituted. This report changes no implementation and does not promote an experiment.
