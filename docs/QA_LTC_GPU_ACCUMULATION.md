# Independent QA: native GPU gradient accumulation

Outcome: **PASS for the frozen code and bounded scratch benchmark design only.**
Formal routing/review registration is **BLOCKED**; the GPU benchmark is **NOT RUN**.
No GPU measurement, model load, weight hash, download, training promotion or
predictive-performance claim was performed by this reviewer.

## Task and identity

- `task_id`: `ltc-highres-gpu-accumulation-code-qa`
- `review_of`: `ltc-highres-gpu-accumulation-implementation`
- Reviewer: `/root/gpu_accumulation_qa`, distinct from the systems producer.
- Requested/effective route, supplied by overseer: live GLiDE
  `standard/qa/single/none`; STANDARD `gpt-6.1-sol`, medium effort under the exact
  user exception for accumulation/performance and developer admission. The logical
  advanced QA floor and global policy remain unchanged. This is not advanced review.
- Actual runtime: `gpt-6.1-sol`, `medium`, client `0.163.0`, session
  `01a141ab-6ad3-7bf1-a05a-f3d0493e37bd`, observed
  `2026-10-15T22:25:16.476Z`. Overseer independently inspected the real runtime file
  `/home/linde/.codex/sessions/2026/10/15/rollout-2026-10-15T18-25-15-01a141ab-6ad3-7bf1-a05a-f3d0493e37bd.jsonl`.
  Reviewer read its retained observation at main-project
  `runs/ltc-highres/gpu-accumulation/qa.runtime-observation-unregistered.json`;
  the recorded runtime-file SHA256 is
  `636d91438ff741c46e1cbc8133509bc5d25d42d894f2868e084ea681fce8b228`.
  Requested route and actual observed identity remain distinct records.
- All review commands ran in
  `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`. Sole owned output is
  this report. Producer sources were read directly from the isolated systems
  worktree; no producer source was changed or copied into this worktree.

## Frozen reviewed source hashes

All relative paths below are under
`/home/linde/Desktop/crypto-predictor/.worktrees/systems`.

| Path | SHA256 |
| --- | --- |
| `crypto_predictor/highres_memory.py` | `9c6854234fec7b991a8e83b201be33a9a2cdb18004ad47edd0d789b6b4dccb1a` |
| `crypto_predictor/highres_full.py` | `c3ad2da61f3e9fc2bd08ec469cbb58ecdb58d1f8230bb7926d05ecdbd1bf2d57` |
| `tests/test_highres_gpu_accumulation.py` | `3032ac73222daffbff6d29e982edb8684ea8dd1bd577be5d43b0c324978b4f5a` |
| `scripts/benchmark_highres_accumulation.py` | `e392e0a144ebf8610eec630f0b643096879c0bb1242d8bdaa858b8cb3f7bf141` |
| `docs/LTC_GPU_ACCUMULATION.md` | `828cb8d623fef45a019d691a699b88a9bd695db74b6306546ccdfcedebae4fa1` |

## Verification actually performed

Read applicable AGENTS, architecture QA/systems and parallel-work rules, and
compact workflow. Inspected complete diffs of the two edited modules against
main-project `runs/ltc-highres/gpu-accumulation/baseline-source`, the full new
test module and harness, producer design/evidence, and relevant unchanged
optimizer, loss-call, identity, checkpoint, deadline, guard and failure paths.
`diff -u` returned its expected exit1 for changed source; source reads and
`sha256sum` completed successfully.

Reused the existing producer focused-test log at
`/home/linde/Desktop/crypto-predictor/.worktrees/systems/runs/ltc-highres-gpu-accumulation/tests.log`:
**84 passed in 9.10s**, covering the new tests and constant AdamW/full/memory
regression scope. This is producer evidence, not an independently rerun 84-test claim.

Independently ran the nine new focused CPU tests against the actual producer
module, exit0, **9 passed in 3.07s**:

```sh
/home/linde/Desktop/crypto-predictor/.venv/bin/python -c 'import sys; sys.path.insert(0,"/home/linde/Desktop/crypto-predictor/.worktrees/systems"); import crypto_predictor.highres_memory as m; print("reviewed_module="+m.__file__); import pytest; raise SystemExit(pytest.main(["-q","/home/linde/Desktop/crypto-predictor/.worktrees/systems/tests/test_highres_gpu_accumulation.py","-p","no:cacheprovider"]))'
```

The command printed the systems `crypto_predictor/highres_memory.py` path before
testing. An earlier invocation using only `PYTHONPATH` failed collection, exit2,
because Python prioritized the QA working directory and imported its baseline
module without the candidate class. Explicit `sys.path.insert` corrected the
invocation; this was not a producer test failure. No dependencies were installed.

Reuse unchanged prior approval scope from main-project
`docs/QA_LTC_HIGHRES_DATA.md`, `docs/QA_LTC_HIGHRES_FEATURES.md`,
`docs/QA_LTC_HIGHRES_MODEL.md`, `docs/QA_LTC_MEAN_VARIANCE.md`,
`docs/QA_PHI4_SHARD1_REPAIR.md` and `docs/QA_LTC_CONSTANT_ADAMW_CODE.md`.
These prior approvals do not replace mandatory current official-weight verification
or establish future storage integrity.

## Findings

No blocking finding remains in this exact code revision.

Normalization uses each microstep's actual valid-cell count divided by the actual
window count, including unequal masks and partial tails. Candidate counts come
from the same host mask copied by `batch`. Deferred reporting stores only detached
scalar tensors; no forward/backward graph is retained across microsteps.
The loss and variance input/residual separation are unchanged. Candidate CPU tests
check variance-only gradients and frozen-backbone preservation.

The candidate inherits the same FP32 CPU masters, three named AdamW groups,
rates 0.0003/0.0003/0.0001, decoupled decay 0.0001, betas, epsilon, foreach=False,
group membership/order validation and optimizer-state handling. Autograd accumulates
in native model `.grad`; no second device accumulator exists. Finalization transfers
each full gradient once to its CPU shadow, is idempotent, and prevents appending to
a finalized window. Missing/nonfinite gradients fail before update; bounded device
finite reductions preserve one combined boolean synchronization per backward.
Both native and shadow gradients clear together. Partial accumulation cannot be
serialized. Regular resume still requires exact backend/source/config identity;
unchanged `Caps.restore` preserves expired absolute deadlines. Explicit scratch
transport migration changes only permitted optimizer transport metadata.

The benchmark requires current PASS source/report hashes, shared launcher lock,
immutable CP27 hash and schedule, archived original edited sources plus matching
unchanged sources, data/scalers/alignment/model identity, and strict sampler/update/
selection restoration. Both arms call the same strict restore and restore the same
CP27 RNG before a fixed next 256-origin, microbatch1 update. Both run the same FP32
CPU AdamW. Full accumulated gradients, custom model parameters and every candidate
native AdamW state tensor are compared at the declared fixed tolerances. Official
weights are verified locally before loading; mandatory sampled total-device11100MiB
guard, allocator margin/freshness, per-microstep caps and complete frozen-backbone
fingerprints remain active.

The separate 600s deadline starts after synchronized model load and includes checks,
fingerprints, original scratch copy/hash, restores/migration, both updates,
gradient snapshots, checkpoint I/O/reloads/comparison, cleanup and final telemetry.
An additional 1200s overall watchdog includes preflight/load. Ordinary production
deadline restoration remains unchanged. Errors are recorded and rethrown; watchdog
time/memory exits retain separate incomplete receipts and do not retry. Original
CP27 is read/copied only; output must be new, and no production sampler/checkpoint
is advanced. The 494s estimate is a conservative plan, not measured candidate time.

Scratch checkpoint names and identity explicitly mark comparison-only artifacts;
added `benchmark_only`, `benchmark_transport` and `benchmark_scope` prevent ordinary
production immutable-identity restore. Saved sampler/update state deliberately
remains historical CP27 while scratch weights/moments reflect one experimental
update. These are not valid committed training resumes. Each arm reports
`source_update=27` and executes exactly one step; explicit local completed-update
metadata would improve clarity but does not change this gate's outcome.

## Limitations and handoff

CPU exact equality does not establish CUDA rounding equality, throughput, physical
peak memory or hardware/storage reliability. The bounded real benchmark and its
results need a separately routed systems launch and independent results QA. A
single ordered pair retains cache/order uncertainty and provides no predictive
evidence. This report permits the scoped code gate only; it grants no host/GPU
permission and does not promote an optimizer or authorize long training.

The overseer must bind the final report hash and the five exact source hashes in
the receipt, register runtime identity/review, and maintain shared STATUS. Relevant
source edits invalidate this PASS until bounded renewed review.

At handoff, the overseer reported `Router.record_invocation` blocked because the
existing signed state is 1,072,782 bytes, exceeding `_load`'s 1,048,576-byte default.
Invocation/exception/review registration and a new GPU route are blocked. This
reviewer did not edit routing code, truncate state, bypass registration or grant
formal approval. Code PASS is distinct from an absent formal registered PASS.
No GPU launch may occur until formal approval and admission complete.
