# Independent QA: cached target alignment and common-truth comparison

Outcome: **PASS after bounded affected timestamp-validation retry** (2026-10-14).
Initial FAIL/report/attempt history is preserved by overseer; T1 is now closed.
Actual raw-source alignment and unchanged comparison evidence are carried forward.
No new fit, GPU job, refetch or holdout scoring occurred.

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
| `crypto_predictor/ltc_target_comparison.py` | `8416110167b483809269d9ee80b3377c78583c37be696131c0289f3e112a2d21` |
| `tests/test_ltc_target_comparison.py` | `871c0b239dc2a7a7e2eb3fc3fe20517eb85baefb8eb0bca9df07a15b1d781a71` |
| `docs/LTC_TARGET_ALIGNMENT.md` | `5ea12cbc874db1efecbaae81c345708a65cfff9c8e14ff84608d2366f0a1ceea` |

Unchanged prior feature/data/model/probe approvals were reused; those suites were
not repeated. Actual reviewed files in main targets directory are alignment.json,
canonical-legacy-predictions.jsonl and legacy-metrics.json. A
canonical-baselines.jsonl file is not present in this target-comparison artifact
scope; no nonexistent artifact is asserted reviewed.

## Closed finding T1 and affected verification

Initial source `_valid_record` accepted four timestamp fields shifted by .5s and
truncated the origin via int(t), including within a complete real 12,528-cell
population. This was recorded as a blocking FAIL, not waived for valid fixtures.
The admitted correction uses numbers.Integral and rejects boolean/nonintegral
origin, forecast, endpoint, label-availability and horizon values before any
conversion; exact hourly origin alignment is also required. NumPy integer fields
remain valid. Existing timestamp arithmetic, strict endpoint maturity, duplicate,
population, source/hash and sigma rules remain unchanged.

Independent affected command, exit0 in review worktree:

```text
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_ltc_target_comparison.py -k 'timestamp_and_horizon_types or off_grid_integer or numpy_integer_fields or complete_12528'
```

**18 passed, 15 deselected in 1.33s**. Cases reject fractional/integral floats and
booleans separately for each field, reject coherently shifted off-grid integer
origins, accept NumPy integer types, and close the full 12,528-cell fractional-time
bypass. The unchanged original fifteen checks were not repeated.

Independent read-only regeneration through the corrected canonical_records, using
all actual original saved files and the bound audit/store, returns all 87,696
records with the exact original serialized byte SHA-256. Original alignment,
comparison rows and metrics files independently retain their prior hashes. The
actual saved-record fractional reproduction now rejects with the explicit
nonboolean-integer error. No raw audit/refetch was repeated.

Compatibility evidence:
`runs/ltc-highres/full-data-plan/targets-v2/field-validation-compatibility.json`,
SHA-256 `8c0378d95a57c894a23398e39e94f82d45c82c94f4cf58e29dd5eacc35c42d87`.
Its original alignment producer hash remains the initial source
`d675780caf9e88e6075b6dd4449443bc26150248bfcc86a7d816fc841a3477a5`;
current validation producer is the final hash above. This distinction preserves
prior evidence rather than relabeling an old audit as newly executed. No remaining
blocking finding in this affected target-comparison implementation scope.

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

Carried source and focused producer evidence reject changed original target hashes,
duplicates, incomplete populations, wrong identity, FAIL audit, wrong availability,
mixed canonical truth and invalid explicit sigma. The affected retry above closes the separate fractional-time bypass T1. Original dataset identifiers remain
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
and bounded paired-block checks exited0. Initial fractional/helper population reproductions preserved the old failure;
final affected rejection and compatibility checks above now pass. No broad unchanged suites or GPU replay were run.

Reviewed canonical decision: use the audited five-minute exact T/T+h target for
matched comparisons, preserving all original saved forecasts/targets and separate
old-source metrics. The upstream source discrepancy and one-seed/statistical limits
remain disclosed. Next bounded milestone is separately admitted full-runner review;
this report does not approve that runner or any GPU fit. Relevant edits invalidate
affected approval and require renewed review.
