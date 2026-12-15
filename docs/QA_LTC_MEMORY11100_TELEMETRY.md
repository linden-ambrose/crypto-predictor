# Independent QA: telemetry contract and debited retry

Outcome: **PASS for this narrow implementation/integration scope** (2026-10-15).
The request/receipt contract, bounded failure diagnostics and conservative retry
budget check pass. The first attempt's actual query/driver/scheduling cause remains
unknown. No GPU job, real NVIDIA query, provider call, refetch or broad suite was
run in this review; PASS alone grants no permission or GPU-readiness claim.

## Assignment, identity and frozen scope

Task `ltc-highres-memory11100-telemetry-qa`; producer
`ltc-highres-memory11100-telemetry`. Report owned/reserved before execution in
`/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`. Reviewer is independent
of producer and did not edit source, bridge, config, first artifacts or policy.
Read applicable AGENTS/workflow/architecture and the narrow retry specification.

Live GLiDE standard/qa/single/none; requested and overseer-observed actual reviewer
STANDARD `gpt-6.1-sol`, medium under the current exact full-runner user review/
developer exception. Conservative logical critical risk/inherited hazards and
global floors remain unchanged; this is not advanced review or a security-policy
exception. No framework/driver/environment/permission/routing-policy changes are
approved. Independent runtime identity telemetry was not supplied to this worker.

| Reviewed source/integration | SHA-256 |
| --- | --- |
| `crypto_predictor/highres_memory.py` | `a72a55ab2cc3a931887cc62203ac353e6941447e9b20ac116051963801910c1c` |
| `crypto_predictor/highres_full.py` | `bb3b49ab4fb654dd0a84e8aee52b5ef4ae1d1b5f0df3343d773c97ee75e06ff0` |
| `tests/test_highres_memory.py` | `7749fcc60987b47610297985a73ad253662a9dbb411a480b41195837557c07d8` |
| `tests/test_highres_full.py` | `f4339030c275a7a671cad64acf548235f01235814ae719af576b838211b2d75a` |
| unchanged independent oracle | `081238dc0d941fa83c0d5ad3ea30ec62a4c78a8852833cd6675fda2d531fa3b2` |
| main `memory11100/approved_training_retry_once.py` | `c2c2880ed468918582c21c31a33a91f30d5b2db027e48e107fee025ab1c816f2` |
| retry `budget.json` | `e9474a746017dde91fd11880b639afb84700a47120ab23186057d2b21d06f66c` |
| retry `attempt1-execution.json` | `23ab18c82f58d0ee6c3e8a6720e6f89a5317e4d1d69e6517777c287fe0984fd5` |
| retry `schedule.json` | `d5b91030a7db508767f132979f3c4a4578197070fc577af0c8a2c37840f963a1` |
| main `docs/experiments/LTC_HISTORY_60D_TELEMETRY_RETRY.md` | `f1fe507d7ed4b6232758d22d867a96b0d0b5d2609df7e90a717d2374cfcb04a6` |

Memory/retry paths are under main `runs/ltc-highres/`. Root bridge/config/spec are
explicit integration dependencies, not producer-owned snapshots. Previous twenty
CPU Adam/gradient/cap checks, seven terminal checks, model/loss/data/canonical and
oracle approval are reused only for unchanged behavior. New source requires its
current formal approval; old source/report histories remain intact.

## Telemetry and failure diagnostics

Runner-local RuntimeSampler keeps the fixed read-only NVIDIA command, timeout 2s,
pacing .1s, single-device parsing and fail-closed query errors. It records monotonic
query start, receipt, duration and acquisition uncertainty. Actual hardware
measurement time is unknown within that interval; receipt time is not claimed to
be the instant of the GPU measurement.

Receipt-age limit is 3s (2s query+.1s interval+.9s scheduling allowance). This fixes
the demonstrated old conflict between a permitted 2-second query and 1-second age
measured from query start. Independent mock acquisition 1.8s is accepted on receipt;
receipt age 2.99s passes and 3.01s rejects. This proves the contract change, not the
production failure cause. Total-minus-actual free 11100MiB accounting, invalid/
missing/error/over-cap rejection, separate reported used memory, allocator quota
and 512MiB safety floor remain unchanged. Samples can miss spikes; up to acquisition
duration plus receipt age can separate a hardware measurement from a guard check.
No continuous system-wide allocation bound is claimed.

Post-GPU final freshness requires **query start >= GPU-completion boundary**, not
merely a later receipt. The 5-second bounded wait allows a prior 2-second query,
new 2-second query, pacing and scheduling; receipt/error/deadline checks remain
active while waiting. An independent case with an old request/new receipt waits
for a genuinely post-boundary query and accepts that query only.

Hard cap/memory exits persist the last sixteen samples, query in-flight age/request,
last request/receipt/duration/error, bounded statistics, cached allocator quota,
current/completed microstep, last available scalar losses and CPU transfer/optimizer
progress. These diagnostics copy CPU-native caches and use no CUDA calls. They
are last available diagnostic values, may precede the current stage, and are not
a committed/resumable partial update. Callback additions do not detach training
loss or change weighting/native CPU Adam mathematics.

Independent CPU subprocess forbids CUDA memory/synchronize/availability diagnostic
APIs, triggers stale telemetry, and observes exit 125 with all those bounded fields
persisted, including exactly sixteen retained samples. Unchanged terminal guard
transition/synchronized no-further-GPU-work boundary and independent deadline remain;
stopped snapshots stay stable and original errors remain primary. No speculative
CUDA allocator query is added to the failing watchdog.

## Immutable first attempt and cumulative budget

Actual first execution exits125 after **277.174526s**. Its manifest records
`stale whole-device telemetry`, candidate update 1 and durable updates 0; directory
contains manifest/memory-cap/progress only, no checkpoint or predictions. The
manifest does not save actual sample age, peak, microstep or transfer timing. Thus
neither observed over-cap/OOM nor a particular driver/query/scheduling explanation
is established. Manifest and memory-cap SHA-256 both remain
`def6c2ba1140a8af395fcec7e344fa577cf54df8879ad6a51f79f2c3d6b9ddac`.
Retry execution-copy bytes match the unchanged original execution record.

Independent timestamp arithmetic reproduces ceil(277.174526)=278 and charges it
against **both** original budgets:

| Budget | Original | Debit | Remaining |
| --- | ---: | ---: | ---: |
| Train/development seconds | 6300 | 278 | 6022 |
| Overall seconds | 8400 | 278 | 8122 |

Host timeout 8112s plus 8s cleanup/2s receipt fits 8122s. Charging all first-attempt
elapsed against training as well is conservative. 277.174526+6022<=6300 and
277.174526+8122<=8400. There is no automatic budget reset/extension or another retry
after attempt 2. Same GPU task retains failed attempt 1/max 2/new-evidence status.

CLI names exactly match bridge arguments `--train-dev-cap-seconds 6022` and
`--overall-cap-seconds 8122`. attempt_limits only accepts positive reduced/default
limits up to 6300/8400; process deadline subtracts 10s cleanup reserve. Actual limits
are persisted in manifest and immutable checkpoint identity; resume keeps tighter
existing deadlines. Retry schedule bytes equal the original fixed schedule:
all 13,116/52, seed 7, micro 1/effective 256, dev 13/26/39/52, same selection/masks/H2.
New output is `training-retry`, preserving first artifacts; no automatic resume.

The fixed bridge requires current changed-source formal approval and unchanged
prerequisites, exact receipt source/evidence hashes and main/worktree equality,
signed routing consent, nested STANDARD admission, systems runtime observation and
canonical shared-lock launcher. It pins the unchanged oracle. Root code receipt
must be regenerated only after this final report/formal approval. No current
approval or external command permission is manufactured by the review.

## Focused checks and remaining limits

Producer retained log
`.worktrees/systems/runs/ltc-highres/memory11100/telemetry-correction/tests.log`:
**12 passed, 39 deselected in 3.13s**. No unchanged suite was repeated.

Independent CPU stdin checks used:

```text
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python -
```

Full bodies/results remain in task execution records. Receipt boundaries and
post-boundary request checks pass; bounded no-CUDA hard-exit diagnostics pass;
actual execution-duration/debit/immutable-copy and exact bridge-command AST checks
pass. An initial isolated AST harness omitted the bridge's BASE variable; after
supplying that known global, the same actual command assignment passed. This was
a review-harness omission, not a production bridge failure. No bridge main,
prepare/provider, NVIDIA command or GPU task was executed.

No blocking finding in this exact telemetry/budget scope. Actual retry telemetry,
GPU memory compliance, transfer speed, full schedule completion, selected-checkpoint
oracle and forecast artifacts remain unmeasured/unapproved until the one separately
admitted execution and subsequent actual-result QA. A second failure requires stop;
this PASS does not authorize another retry, new budget, policy change or predictive
performance claim.
