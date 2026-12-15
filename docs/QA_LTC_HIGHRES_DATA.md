# Independent QA: actual LTC five-minute ingestion and chronology

Outcome: **PASS** (2026-10-14) for the completed immutable raw cache and exact
high-resolution feature-store data/chronology gate. No model fitting, GPU job,
fetch duplication, holdout scoring or predictive-performance claim occurred.

## Task and reviewed scope

Task `ltc-highres-qa-data`; isolated worktree
`/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`; owned report registered
before execution. Reviewer did not author/modify ingestion or feature source and
wrote only this owned report during the assignment. Read applicable AGENTS,
workflow/architecture and shared interfaces. Actual new raw pages were audited,
not an old hourly cache or sample-only substitute.

Live GLiDE recommendation: standard. Requested and overseer-observed actual
identity: `gpt-6.1-sol`, medium, STANDARD under the current user-authorized exact
high-resolution representation review/developer admission exception. Invocation
and exception were formally registered by overseer. Logical advanced QA floor and
global policy floors remain unchanged; this is not advanced review. Independently
available runtime identity metadata was not supplied to this worker.

| Source | SHA-256 |
| --- | --- |
| `crypto_predictor/coinbase_highres.py` | `c7a4966d365f79236eea3f2c3532327ccf447960bdc3c870ae92510dfc097d1d` |
| `tests/test_coinbase_highres.py` | `bbf9e9f45020bb4428bf20c5b2efc39fed6bf99c6c1b260bf6e6bbd2c129519b` |
| shared `crypto_predictor/highres_contracts.py` | `3491b88ba8897abb65557097410cf21d1f965fdb8685aa3865985d103c785113` |
| independently approved `crypto_predictor/highres_features.py` | `a6f6bde6c279248ba2d29424344f2312d7e9ccdef998b3bfc3f22b5743621993` |

Unchanged feature formula/integrity approval and model/loss approval are reused
from QA_LTC_HIGHRES_FEATURES.md and QA_LTC_HIGHRES_MODEL.md. Real-data assertions
below were independently performed on the completed current artifacts.

## Actual raw coverage and provenance

Raw cache `data/coinbase-ltc-5m`: LTC-USD, Coinbase Exchange, UTC five-minute candle
opens. Exact range is 2022-11-01T23:55:00Z (1667346900) through
2026-01-01T00:00:00Z exclusive (1767225600). Close equals open+300 seconds;
publication/forecast availability remains assumed close+60 seconds, not measured.
The extra oldest predecessor close and full 60-day source context are present.

Independent raw audit read every one of **1,388 pages**, verified raw SHA-256,
exact sidecar/manifest equality, asset/request granularity/HTTP provenance and
all OHLCV rows. Every page is descending. Requests safely use 240 buckets rather
than exceeding the 300 response limit. There are 1,387 rows outside their request
half-open ranges (end-inclusive responses); identical overlaps deduplicate and
source-range trimming preserves exact timestamps. No conflicting duplicates,
invalid OHLCV or unaligned timestamps were found. Full grid/load agreement was
verified; unavailable rows are all NaN and are never filled.

**332,929 expected / 332,749 observed / 180 missing**, in twelve actual gap runs.
Raw overlap duplicates: 1,386. Independent raw set counts agree with canonical
audit. Longest gaps are 62 five-minute candles in fit and 71 in H2 availability;
all twelve lengths are 62,1,8,2,4,12,15,2,1,1,71,1 (chronological order).
Actual return missingness exactly matches an absent current or preceding close,
plus the unavailable first-grid predecessor: 193 invalid return observations.
No gap is bridged.

| Raw-open period | Expected | Missing |
| --- | ---: | ---: |
| Pre-2023 source context | 17,281 | 0 |
| Fit Jan2023-Jun2024 | 157,536 | 89 |
| Development Jul-Sep2024 | 26,496 | 0 |
| Calibration Oct-Dec2024 | 26,496 | 15 |
| Validation Jan-Jun2025 | 52,128 | 2 |
| H2 2025 availability only | 52,992 | 74 |

Actual sample responses at earliest source and 2025-12-30 independently verified:
25 descending rows each, inclusive requested endpoint, 24 retained rows and no
missing retained opens. Sample proof is distinct from the full audit above.

## Actual store origins, normalization and labels

`data/ltc-history-60d-v1` is complete and load verified every eleven payload file
hashes/schema via the independently approved integrity loader. Shape
`[26288,880,10]`, float32 features and bool masks; no forecasting model was fitted.
Independent coverage prefixes and current-close/full-window checks reproduce all
**26,288 eligible hourly origins** from 26,304 candidates: sixteen current closes
missing, zero incomplete-grid or below-.95-return-coverage exclusions.
Forecast timestamps equal origin+60 seconds. Pre-2023 rows are context only and
never become scaler-fit origins.

Independent chunk-combined population moments over all actual admitted fit
origins match every one of 880x10 scaler means/stds/counts (means tolerance
rtol1e-10/atol1e-11; stds rtol1e-9/atol1e-10). Missing values are excluded,
near-zero std threshold is 1e-8, and all store chunks are finite with unavailable
standardized values zero. Structural coverage/history flags remain available.
No development/calibration/validation/H2 values entered these fitted moments.

All actual label validity masks and non-holdout targets were independently checked
against exact 3/24/168-hour close indices and log(close_endpoint/close_origin).
Each endpoint must be strictly before its chronological partition end; missing
exact endpoints are masked, not replaced with neighboring prices. Stored label
endpoints match elapsed-hour endpoints. Invalid targets are zero.

| Partition | Admitted origins | Valid 3h | Valid 24h | Valid 168h |
| --- | ---: | ---: | ---: | ---: |
| Fit | 13,119 | 13,110 | 13,086 | 12,942 |
| Development | 2,208 | 2,205 | 2,184 | 2,040 |
| Calibration | 2,207 | 2,203 | 2,182 | 2,038 |
| Validation | 4,344 | 4,341 | 4,320 | 4,176 |

All **4,410 H2 2025 availability origins** have partition -1, zero targets and
false label masks. Only input availability and these sentinel values were checked;
no H2 outcome or forecast score was computed. Final holdout remains untouched for
fitting, calibration, early stopping, selection and scoring.

## Artifact fingerprints and execution evidence

| Artifact | SHA-256 or content identifier |
| --- | --- |
| Raw `manifest.json` SHA-256 | `0e6b40c537bab2d0f484a33f7c3ab119065194a7c88e1eae92512cc2441e1fbf` |
| Raw data version | `b5d878af98fd44049d3b96d1c584000e5bf2b383e2f8b0c803712533e3db4a72` |
| `runs/ltc-highres/data_audit.json` SHA-256 | `a8068669a6f78c17a28c7afb03898316bd481f19d9b244d01d4162b476107102` |
| Raw `sample_report.json` SHA-256 | `c70075d5037f0bed7f2a52f487cc9395a1c2e0d7f87520f4a309dad6c9e9e65c` |
| Store `metadata.json` SHA-256 | `9e93f0e12eafd4c6ce341b3c3919cd459644a2a2ff0d59fe42f84468bc2b5667` |
| Store source-array data hash | `8da23dd011359d2aca4d1ceb58b18d8987fb7d8249b3aa0990af834654658918` |
| Store preprocessing hash | `ba768a8dd60f8562e8bba3ce6e70b5513e8ed08d56f8008fc44af99b6e94ed4f` |

Producer focused ingestion checks reused from `runs/ltc-highres/data_tests.log`:
**5 passed in 0.16 s**. Independent commands were three read-only Python stdin
programs, executed with the exact command prefix below in the review worktree;
complete program bodies/results are preserved in this task's execution record:

```text
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python -
```

All three exited 0: (1) direct JSON all-page hash/provenance/OHLCV/set coverage
oracle plus load_grid agreement; (2) independent eligibility/partition endpoint
oracle, approved raw builder plus independently chunk-combined scaler moments,
and all stored chunks/holdout-sentinel assertions; (3) actual raw sample checks,
real gap-return missingness and canonical audit comparison. No auxiliary file was
written, consistent with exclusive report ownership. Command logs are tool/task
execution evidence rather than invented artifact files.

No remaining data gate blocker in this frozen scope. Relevant source/data/store
changes require renewed affected review. Systems probe QA blockers and GPU
permissions are separate: this PASS does not clear them or authorize full fitting.
