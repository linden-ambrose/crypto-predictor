# Native GPU gradient accumulation candidate

Code candidate only. Production remains the CPU accumulation backend. No GPU
benchmark, resumed training, predictive-performance claim or promotion is part of
this implementation handoff. Independent code QA owns
`docs/QA_LTC_GPU_ACCUMULATION.md`. Any measured result belongs in a separate
benchmark document and needs independent results QA.

`GPUAccumulatedCPUAdamW` selects
`gpu_accumulated_cpu_adamw_fp32_v1`. PyTorch backward adds directly into each
FP32 custom parameter's native `.grad`; there is no second GPU accumulator.
The gradient survives subsequent microsteps and transfers once, after the entire
effective update, to the CPU shadow parameter's gradient. CPU master weights,
native AdamW moments, decoupled decay, named groups and rates remain unchanged:
encoder/mean `3e-4`, variance `1e-4`, decay `1e-4`, betas `(0.9,0.999)`, epsilon
`1e-8`, `foreach=False`, no scheduler or clipping. Ordinary schedule/resume
identity includes the distinct backend; the old checkpoint cannot silently load
into the new optimizer.

The existing loss, model, masks, FP32 custom computation, frozen official
NF4/double-quant/BF16 Phi4 and data path remain unchanged. Each microstep's
valid-cell mean receives `micro_valid_cells / update_valid_cells`, including
unequal masks and partial final updates. Candidate host mask counts come directly
from the same immutable store that builds the device mask. At most 256 rows of
seven detached scalar metrics are retained, never forward/backward graphs.
Loss/sigma reporting transfers at the update boundary. Small reporting differences
can occur because candidate weighted scalar reductions round in FP32 before CPU
FP64 reporting; they do not change the objective or backward weights.

Safety remains active each microstep. The unchanged loss checks valid
predictions/targets and objective finiteness. Native accumulation checks every
required gradient after backward using bounded 262144-element finite reductions
on the device and one combined boolean synchronization. Thus NaN/Inf gradients
are rejected immediately, before another microstep or optimizer update. This
deliberately retains one scalar safety synchronization, while avoiding the
baseline's parameter-by-parameter full-gradient copies and reporting scalars.
Missing gradients, frozen-backbone trainability/gradients, CPU optimizer finiteness
and updated weights retain their checks. Existing per-microstep Caps checks,
watchdog and sampled whole-device guard are unchanged. Deferred metrics are
labelled pending in runtime diagnostics; current microstep/stage/telemetry remain
available to the watchdog.

Partial accumulation cannot be checkpointed. Clearing gradients clears both CPU
shadows and native model gradients. Regular checkpoint restore still checks the
entire immutable identity and calls the unchanged `Caps.restore`, preserving the
original absolute deadlines. Interrupted updates roll back through the existing
last-committed-checkpoint path. The explicit
`transport_only_optimizer_state` helper accepts only the approved CPU-to-native
transport change with identical names, shapes, groups, optimizer preset and all
remaining metadata; it does not rewrite checkpoint identity, progress, sources,
RNG or deadlines.

## CPU evidence

Run from `/home/linde/Desktop/crypto-predictor/.worktrees/systems`:

```sh
/home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_highres_gpu_accumulation.py tests/test_highres_constant_adamw.py tests/test_highres_full.py tests/test_highres_memory.py
```

Result: **84 passed in 9.10s**. Python compilation checks also passed for both
implementation modules, the harness and the new test module.

The focused checks compare accumulated gradients, parameters and all native
AdamW moments across repeated updates with unequal valid counts and partial
windows. They cover variance isolation, frozen weights, exactly-once gradient
finalization, partial checkpoint rejection, clearing both devices, explicit
transport migration, strict metadata/source rejection, checkpoint/resume,
midwindow timeout rollback, preserved expired deadlines and fail-closed original
source/QA audits. CPU exact equality establishes the transport contract on CPU;
it establishes neither real CUDA rounding equivalence nor GPU performance.
The detailed test log is the ignored
`runs/ltc-highres-gpu-accumulation/tests.log`. The backbone environment lacks
pytest; tests use the existing project `.venv`, without installing packages.

## Bounded real benchmark plan

`scripts/benchmark_highres_accumulation.py` is prepared and has not been launched.
Only the systems worker may invoke it through the existing shared-lock launcher.
It requires a new scratch output directory and independent code QA JSON with
`status: PASS`, exact `source_hashes` for this document plus the two implementation
files, test file and harness, and `report_path`/`report_sha256` for the independent
QA report. Subsequent edits make that receipt stale and require renewed QA.

The source is the read-only committed CP27:

```text
.worktrees/systems/runs/ltc-highres-constant-adamw/training/latest.pt
SHA256 44000843118204ce0ce798d5992e9bb788a5df0c7dcab38630ae63548d0dd6d6
```

The harness checks its exact hash, original schedule hash, all twelve original
source hashes, original data/scalers/alignment/model/optimizer identity and
complete saved sampler/selection/update history through strict checkpoint
restore. The original sources for the two edited modules are under main-project
`runs/ltc-highres/gpu-accumulation/baseline-source`; unchanged modules must match
their original checkpoint hashes in the worktree. A CPU-only audit verified all
twelve hashes against the actual CP27. The original deadline record is audited
and reported unchanged. It is not an ordinary production resume: the harness
creates an explicit, separate 600-second post-load benchmark budget and does
not invoke `Caps.restore` on that historical budget. Normal production deadline
and source gates are unchanged.

The official local weights are verified before loading; no downloads occur.
After one actual Phi4 load completes and synchronizes, the 600-second watchdog
window starts. That window includes post-load checks, allocator tightening,
full backbone fingerprints, scratch CP27 copy/hash, both complete checkpoint
restores, explicit candidate transport migration, one full 256-origin update for
each arm, CPU gradient snapshots, scratch checkpoint writes/reloads and numerical
comparison, cleanup and final fresh telemetry. Load time is reported separately;
an additional 1200-second process cap bounds preflight/loading plus the benchmark.
There is one ordered baseline/candidate pair, no retry, development/selection or
production sampler advance. Both arms restore the same CP27 RNG and fixed next
256 sampler origins at offset 6912. CP27 and selected CP26 are never overwritten.
Scratch checkpoints are explicitly labelled benchmark-only and retain original
sampler progress; they are comparison artifacts, not promotable training resumes.

The baseline uses the existing CPU accumulation class and reporting path; the
optional timing callback adds identical CUDA event boundaries to both arms.
The candidate changes only gradient transport and deferred reporting. The report
separates update wall time from restore/migration/checkpoint cost and records
forward/backward CUDA event intervals, transfer/CPU accumulation/CPU optimizer/
weight-transfer host timers. Blocking GPU-to-CPU transfer timings include pending
CUDA work, so the old `2058.384 / 5303.607 = 38.81%` transfer-plus-addition share
is not a removable-time estimate. Host/CUDA timings overlap and must not be
summed. CUDA intervals can include host idle gaps inside each measured operation.

At the prior last-ten mean `1.37056 origins/s`, two unchanged full256 updates
would take about `373.6s`. A conservative planning allowance of `120s` for both
restores, scratch CP copy/checkpoints/reloads, full fingerprints, comparisons and
cleanup gives about `494s`, leaving about `106s` within the hard600s window.
The `120s` is an estimate, not a measured guarantee; retained immediate finite
checks and filesystem variability may consume that margin. The harness stops
at the deadline without retry. Baseline sampled conservative total-device peak
was about `9881MiB`; native FP32 gradients add about `384MiB` persistent storage.
This suggests feasibility but cannot establish the actual backward/update peak.
The unchanged sampled `11100MiB` whole-device cap, freshness checks, preflight,
allocator budget with128MiB margin and shared project lock remain mandatory.

Every accumulated gradient, custom parameter and native AdamW state tensor is
compared at declared `rtol=2e-5`, `atol=2e-7`; CPU comparisons are exact. The CUDA
tolerance allows FP32 host-versus-device accumulation rounding and small values
near zero; failure blocks the candidate rather than permitting silent adjustment.
The frozen backbone must match complete fingerprints before/after both arms.
Losses are also compared at the same tolerances. One pair remains susceptible
to ordering/cache variability and cannot establish predictive performance.

After independent code QA and a separately routed systems launch assignment,
the bounded invocation is:

```sh
/home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python scripts/gpu_job.py --nonblocking -- \
  /home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python scripts/benchmark_highres_accumulation.py \
  --checkpoint runs/ltc-highres-constant-adamw/training/latest.pt \
  --original-sources /home/linde/Desktop/crypto-predictor/runs/ltc-highres/gpu-accumulation/baseline-source \
  --store /home/linde/Desktop/crypto-predictor/data/ltc-history-60d-v1 \
  --weights /home/linde/Desktop/crypto-predictor/weights/phi4 \
  --schedule /home/linde/Desktop/crypto-predictor/runs/ltc-highres/constant-adamw/schedule.json \
  --alignment-report /home/linde/Desktop/crypto-predictor/runs/ltc-highres/full-data-plan/targets/alignment.json \
  --code-qa-json /home/linde/Desktop/crypto-predictor/runs/ltc-highres/gpu-accumulation/code-qa-receipt.json \
  --output runs/ltc-highres-gpu-accumulation/benchmark-once
```
