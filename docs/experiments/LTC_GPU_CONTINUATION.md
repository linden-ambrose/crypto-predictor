# Explicit CP27 native-accumulation continuation

Implementation candidate only: **no continuation GPU job has been launched**.
This adapter prepares a separately authorized execution window, then invokes the
unchanged approved full runner. Independent code QA owns
`docs/QA_LTC_GPU_CONTINUATION_CODE.md`; formal approval and the reviewed fixed
host bridge are required before a launch.

## Fixed scope

The authorization is main-project
`runs/ltc-highres/gpu-continuation/authorization.json`. It permits exactly one new
attempt, with **2400 seconds of train/dev time after actual model readiness** and
**3600 seconds overall**, including a 10-second cleanup reserve. The new internal
overall deadline is 3590 seconds after the adapter's recorded start. These are
explicit new windows; the old exhausted deadlines remain unchanged. Historical
production budget is 0; the previously unused 1941 seconds expired and are not
credited to this attempt.

The remaining work is 6204 fit origins in 25 updates from committed CP27, ending
at update 52. Microbatch 1, effective batch 256, seed 7, actual valid-cell
normalization, the partial final 60-origin/178-cell update, frozen official Phi4
NF4/double-quant/BF16 computation, FP32 custom parameters, model/loss/data and
all optimizer settings remain unchanged. CPU shadow AdamW uses encoder/mean
rates `3e-4`, variance `1e-4`, decay `1e-4`, betas `(0.9,0.999)`, epsilon `1e-8`,
`foreach=False`, no scheduler or clipping. Sampled total-device cap remains
11100 MiB with the existing allocator/freshness/headroom guards. No live orders.

The selected eligible parent remains best CP26. Original DEV history 0/13/26 is
retained; only DEV 39 and 52 remain. Strict earliest-tie selection is unchanged.
The existing full runner owns final selected-model calibration, H1 evaluation,
prediction replay, comparison and integrity checks. There is no H2 scoring or
new tuning. Main-project `runs/ltc-highres/gpu-continuation/dev-zero-baseline.json`
is an external CPU-only comparator for later results QA: 2205 origins, 6429 cells,
standardized point 0.48104795667502626 using the same training-only scales. It does not enter
the adapter, schedule, selection criterion or budget. The final results should
compare the selected DEV point against both initialization and this zero baseline.

## Files and review boundary

The five new owned files are:

- `crypto_predictor/highres_continuation.py`: CPU staging and fixed entry point.
- `configs/ltc_gpu_continuation.json`: a copy of the original schedule with only
  `memory_backend` changed to `gpu_accumulated_cpu_adamw_fp32_v1`.
- `configs/ltc_gpu_continuation_plan.json`: reviewable fixed paths, full parent
  hashes, original/new schedule hashes, authorization, all twelve approved current
  core source hashes, data IDs, original-source archive, oracle/baseline pins,
  output directory, limits and remaining-work arithmetic.
- `tests/test_highres_continuation.py`: CPU-only transition fixtures.
- This design/evidence document.

`highres_full.py`, `highres_memory.py`, model, loss and all other approved core
files are unchanged. Their previous data/loss/code approvals and the real
accumulation benchmark remain applicable. The adapter's approval receipt must
have exactly `status`, `source_hashes`, `report_path`, `report_sha256` and
`host_source_sha256`, with PASS, the exact five owned hashes, the independent
report hash and the reviewed main-project
`runs/ltc-highres/gpu-continuation/approved_training_once.py` hash. The host call
site is also part of independent review. Routing grants no permissions itself.

The accepted child CLI, called only inside the canonical locked GPU job, is:

```sh
python -m crypto_predictor.highres_continuation \
  --plan /home/linde/Desktop/crypto-predictor/.worktrees/systems/configs/ltc_gpu_continuation_plan.json \
  --approval-receipt /home/linde/Desktop/crypto-predictor/runs/ltc-highres/gpu-continuation/code-qa-receipt.json
```

Both argument paths are fixed and checked. There are no command, source parent,
output, budget or configuration overrides. The overseer owns the external
one-time approved host bridge, provider admission, runtime observation and status.

## Parent validation and derived checkpoints

The only accepted original inputs, under the systems worktree, are:

| Parent | Path | SHA256 |
|---|---|---|
| Latest27 | `runs/ltc-highres-constant-adamw/training/latest.pt` | `44000843118204ce0ce798d5992e9bb788a5df0c7dcab38630ae63548d0dd6d6` |
| Selected best26 | `runs/ltc-highres-constant-adamw/training/best.pt` | `bf327b39b53d306b28267cebb22d78991e51f7fc07b13f4df3cb1434ab6bd3b6` |

Benchmark scratch checkpoints are never inputs: they are nonresumable comparison
artifacts with historical progress labels. The adapter opens original parent
files for reading only. It checks full file hashes, original schedule hash,
source archive/current source pins, data/scalers/alignment/model identity,
telemetry/oracle identity and parent-pair consistency. Only the two previously
approved transport implementation source hashes may differ from the original
CPU checkpoint; every other tracked core source must equal its original hash.

A CPU-only parameter shell constructed from the pinned custom tensors and named
optimizer metadata lets existing `restore_checkpoint` validate the complete
saved permutation, offsets, valid-cell totals, DEV/selection history, committed
update history, native AdamW preset/groups and CPU RNG format. CPU parent weights
and native optimizer state must be finite. The original CUDA RNG must exist;
it is retained untouched and restored by the actual GPU runner later. No Phi4
model is loaded by staging.

The new identity comes from the existing `identity_record` with verified store
scalers, saved target scales and a metadata-only proxy returning the pinned
parent model metadata. Existing telemetry, new attempt limits and fixed oracle
fields are added exactly as the actual unchanged full runner constructs them.
All immutable identity fields outside schedule/source/backend/rounding/attempt
limits must match the parent. Thus ordinary strict resume can compare the derived
identity against the real loaded model's reconstructed identity; no source,
deadline or format bypass is added to the core.

The adapter derives copies of latest27 and best26. Custom weights, all native
AdamW moments, timings, RNG, permutation, offsets, valid-cell progress, history,
best score/update and selected flag are copied unchanged. Optimizer metadata
changes only through the existing tested `transport_only_optimizer_state`;
`execution_contract` becomes `constant_contract(new_schedule)`. The new explicit
budget replaces the active budget in the copies only. Original budgets and
identities are retained verbatim in `state.continuation_lineage`, together with
full original parent hashes, source identity, authorization/plan/adapter/QA hashes,
original execution contract, explicit prior CPU update history and the new window.
Latest27 labels prior updates 1–27 as CPU history; selected best26 labels its own
history through 26. The new native backend begins at update 28. Past CPU updates
are not relabelled as GPU updates. The core's existing deep-copy/save path
preserves this lineage in subsequent checkpoints.

The dedicated output is
`/home/linde/Desktop/crypto-predictor/.worktrees/systems/runs/ltc-highres-gpu-continuation/training`.
Directory creation is atomic and refuses any existing output, including a partial
failed attempt. Staged `latest.pt`, `best.pt`, `continuation-window-start.json`
and `continuation-window.json` record the new window, lineage, source selection,
derived identity and staged checkpoint hashes. Failures retain a separate
`continuation-failure.json`; the normal runner retains its own detailed receipts.
No original file or benchmark scratch file is overwritten.

## Deadline behavior and one-attempt limit

The adapter records a monotonic start before CPU staging. The budget is exactly
`started=start`, `overall_end=start+3590`, `train_end=None`. An independent
instance of the existing `Caps` watches the pinned overall end through staging
and delegated execution. Its receipts live in the distinct
`execution-window-watchdog/` subdirectory, preventing receipt races with the
unchanged inner runner's own watchdog and telemetry diagnostics. No new watcher
framework or loop is added.

After staging, unchanged `full_run` receives `resume=staged latest.pt`, the fixed
new config/output and runtime limits 2400/3600. Its ordinary `Caps.restore` first
consumes the pinned new overall window before loading. Its normal `model_ready`
starts the 2400-second train/dev cap after actual loading; subsequent ordinary
restore of the initial `train_end=None` record does not clear that active cap.
Every committed update records the finite actual train/dev deadline. Later
ordinary restore of those committed checkpoints can only tighten that deadline
and the pinned overall end. The old ordinary expired-resume path still fails.

Before the first new commit, a staged checkpoint with `train_end=None` does not
guarantee preservation of the phase start under an arbitrary manual invocation.
**No such retry is authorized.** Fresh-output refusal, the fixed one-time host
log, and the no-retry authorization prevent this adapter from starting another
attempt. There is no automatic resume, restaging, extension or alternate path.
The outer host wait is 3590 seconds plus at most 8 seconds cleanup, fitting the
3600-second authorization and only tightening the child's internal deadline.
Any expiry, OOM, stale/invalid telemetry, missing/nonfinite gradient, frozen-state
failure or integrity mismatch ends the attempt and preserves its receipts.

## Evidence and feasibility

Focused CPU-only command, from the systems worktree:

```sh
/home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_highres_continuation.py
```

Result: **7 passed in 3.15s**, log
`runs/ltc-highres-gpu-continuation/tests.log`. Fixtures cover exact weight/moment/
RNG/scaler/order/selection preservation, source object immutability, derived identity
parity with the standard helper, retained earlier best on a strict tie, resumed
partial-tail normalization and future lineage persistence. They also cover wrong
schedule/identity/metadata/file/source/host/approval rejection, repeated derivation
and output refusal, unchanged expired parent budgets and nonextension of committed
phase/overall deadlines. No synthetic result is a predictive-performance claim.

Python compilation and CLI help checks passed. A CPU-only validation of the actual
fixed plan passed all parent/config/authorization/oracle/baseline file pins, the
sole backend schedule transition and all twelve original/current core source pins.
It created no staging output and performed no dataset audit, Phi4 load or GPU work.
Unchanged 84-test core evidence and the independently reviewed real benchmark are
reused; they were not rerun for this adapter assignment.

The real single-pair benchmark measured 4.494432 origins/s for the native backend,
56.959373 seconds/full 256 update, forward CUDA intervals 15.155183 seconds/256,
and scratch checkpoint write 4.187082 seconds. Those are measured observations,
not a throughput guarantee for the continuation. At that fit rate 6204 origins
project to about 1380 seconds. Two 2205-origin DEV passes projected from the forward
intervals add about 261 seconds; 25 checkpoint writes add about 105 seconds. This
gives about 29.1 minutes before extra DEV/selection saves and post-load evidence,
or roughly 29–30 minutes of train/dev work against the 40-minute cap. The prior
overall proposal of about 38 minutes adds loading/preflight/staging and final
calibration/H1 streaming; final reporting, CPU comparison work and variability
still consume the remaining 60-minute allowance. The hard caps remain authoritative
if these single-pair projections are optimistic. No tuning or extension follows
a failure. The benchmark's 10163 MiB sampled conservative peak passed 11100 MiB;
actual continuation memory must still be measured under the same guards.

The next bounded milestone is independent review and formal admission of these
five files plus the fixed host call site, followed only if approved by the single
authorized continuation launch. Final results and selected DEV comparisons belong
in separate run/result artifacts; they must not modify this frozen design or the
approved core during execution.
