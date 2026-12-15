# Independent QA: cached target alignment and common-truth comparison

Outcome: **FAIL** (2026-10-14). Actual raw-source alignment and existing copied
comparison artifacts pass, but fractional timestamps can bypass the helper's
exact endpoint contract. Do not waive this finding because current saved inputs
happen to be valid. No new fit, GPU job, refetch or holdout scoring occurred.

## Task and scope

QA `ltc-highres-full-qa-targets`; producer target-comparison implementation;
registered owned report in isolated
`/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`. Reviewer is distinct
from author and changed no producer or saved-data/forecast artifacts. Applicable
AGENTS/architecture/workflow instructions remain in force.

Live GLiDE standard recommendation; actual STANDARD `gpt-6.1-sol`, medium identity
communicated and formally recorded by overseer under the current user's exact
full-runner/target-comparison STANDARD review/developer exception. The logical
advanced consequence floor and global floors remain unchanged; this is not
advanced review and grants no permission. Independently available runtime identity
metadata was not supplied to this worker.

| Frozen reviewed source | SHA-256 |
| --- | --- |
| `crypto_predictor/ltc_target_comparison.py` | `d675780caf9e88e6075b6dd4449443bc26150248bfcc86a7d816fc841a3477a5` |
| `tests/test_ltc_target_comparison.py` | `9888290df3d3ad85a1b486903937a9824e00cfbf5498a9842ad25e27fc8d2055` |
| `docs/LTC_TARGET_ALIGNMENT.md` | `1e9a123351567c87d39f4a3b019c700c03191995094a1ee3582d184eaebd0011` |

Unchanged prior feature/data/model/probe approvals were reused; those suites were
not repeated. Actual reviewed files in main targets directory are alignment.json,
canonical-legacy-predictions.jsonl and legacy-metrics.json. A
canonical-baselines.jsonl file is not present in this target-comparison artifact
scope; no nonexistent artifact is asserted reviewed.

## Blocking finding T1: fractional timestamps silently become another cell

`_valid_record` checks arithmetic relationships but does not require exact integer
(nonboolean) timestamps or aligned hourly origins; it returns `int(t), int(h)`.
Starting with an actual valid saved record, adding .5 seconds to origin_timestamp,
forecast_timestamp, label_endpoint and label_available passes the function and
returns the original integer origin key. Consequently canonical lookup associates
a forecast at the wrong timestamp with the original audited hourly cell.

Independent full-helper reproduction used a temporary copy of the complete actual
ridge population, restored its original hourly targets, shifted those four fields
in one record by .5 seconds, and invoked canonical_records against the actual
bound audit/store. **All 12,528 cells were accepted**, including the wrong fractional
origin. Original hourly target hash and population checks also passed. Temporary
copies were outside the repository; original predictions and artifacts were not
modified. This is a concrete contract failure, not an upstream-price issue.

Require a bounded correction: validate nonboolean integer origin, forecast,
endpoint and label-availability timestamps and horizon; require hourly origin
alignment; preserve exact arithmetic/end/missingness/population/hash checks and
reject before truncating/coercing any cell key. Add affected fractional/malformed
input tests and renewed independent review with exact hashes. No new API or
canonical-truth bypass is indicated.

## Passing actual raw-source and rounding evidence

Independent read-only recomputation checks all **4,176 origins × three horizons**:
exact T/T+h hourly and five-minute close timestamps, finite positive endpoint
prices, strict pre-validation-end maturation, five-minute stored targets, and
legacy hourly float32 target hash. Missing exact endpoints are never substituted.
Results match the alignment artifact:

| Horizon | Source differences >1e-6 | Max raw target difference | Max hourly FP32 rounding |
| --- | ---: | ---: | ---: |
| 3h | 261 | .001587121974695297 | 6.089056592273323e-9 |
| 24h | 260 | .0015871219746953803 | 1.3462267689501317e-8 |
| 168h | 251 | .0015871219746947385 | 1.4449546059669416e-8 |

At 2025-03-13T14:00:00Z (1741874400), independently hash-verified raw hourly open
1741870800 has close **88.28**; raw five-minute open 1741874100 has close **88.14**.
Both end at the same exact T. All twelve component five-minute candles are present
and none of their closes equals 88.28. Hourly page SHA-256
`5e9c5aa1f6594d661396590614d1004a9f767fcef717d45cb9ba1adceff2b9d6`;
five-minute page SHA-256
`8c4185a312cdda88f7ae3864b24e089a600f2c0eb61d7801ba0ee07a5f02ebf2`.
Raw rows match bounded report provenance. Responses were received 2026-10-12 and
2026-10-14 respectively. FP32 rounding is far too small to explain this discrepancy.

There is no local loader/target-construction defect in these actual cached values.
The upstream cross-granularity/snapshot cause remains unresolved: these caches do
not establish a unique exchange trade-level truth. Use the audited five-minute
exact T/T+h source as a consistent declared comparison convention after T1 is
fixed and the overseer approves it. This does not average, fill or rebase old
predictions, nor establish that the five-minute response is uniquely correct.
Publication close+60s remains assumed, not measured.

## Passing copied comparison and statistics evidence

All **87,696 existing copied rows**, seven variants, independently match their
original file digest/line and preserve center, interval endpoints, forecast/label
availability timestamps, original target and explicit sigma. Each model has the
same 12,528 cells. All 21 model/horizon canonical MAE, RMSE, coverage, width and 80%
interval-score entries were independently recomputed. Explicit Gaussian NLL was
also independently recomputed for twelve Gaussian model/horizon pairs on both
canonical and original truth; sigma is positive/finite and preserved. Zero-return,
trailing-volatility and ridge have no inferred Gaussian sigma/NLL. Saved zero
forecasts/intervals stay unchanged and zero losses are recomputed on canonical
truth. Old published metrics are not reused as common-truth scores.

Source and focused producer tests reject changed original target hashes,
duplicates, incomplete populations, wrong identity, FAIL audit, wrong availability,
mixed canonical truth and invalid explicit sigma. These passing mechanisms do not
clear the distinct fractional-time bypass T1. Original dataset identifiers remain
with separate original/target source identifiers and provenance.

Independent paired-bootstrap check on actual ridge versus zero 3h cells matches
point MSE differences and a seeded 31-replicate 336-hour chronological cluster
bootstrap, including unequal final-block denominator. Block sizes are twelve 336-
hour blocks plus 144 hours. Pairing uses identical cells/truth; blocks are not
independent rows. Source supports 168-hour sensitivity. Few blocks, overlapping
horizons, one seed and unmatched historical feature/training budgets limit any
comparative inference; no significance or controlled architecture-ablation claim
is made here. No H2 targets/scores were generated or compared.

## Artifacts and execution

| Actual artifact | SHA-256 |
| --- | --- |
| `alignment.json` | `d3317f8d02afbace9c40f7e9870a8f7b3d3e073c06765a3b104d1411a9d14c01` |
| `canonical-legacy-predictions.jsonl` | `e71eb31e212e04757c37ee12c5e3876484b949c0d66c0cde9972369360fcf3a4` |
| `legacy-metrics.json` | `6dea18f136f7a87da807f55fdeac8bee2513d601a31e7d2c8119a6d602d4489b` |

Producer focused log `runs/ltc-highres/full-data-plan/targets/tests.log` reused:
**15 passed in 0.17s**. Independent read-only stdin checks used this command prefix
in the review worktree; complete bodies/results remain in task execution evidence:

```text
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python -
```

Raw all-cell/case oracle, full copied-record/metric audit, explicit Gaussian NLL
and bounded paired-block checks exited0. Fractional helper and complete-population
reproductions exited0 because they confirmed the documented unintended acceptance,
not because QA passed. No broad unchanged suites or GPU replay were run.

Next bounded milestone: formal FAIL record and admitted producer correction for
T1, then affected review. Preserve current raw-source/comparison evidence and all
old forecast/target/report artifacts. No full fit is promoted by this report.
