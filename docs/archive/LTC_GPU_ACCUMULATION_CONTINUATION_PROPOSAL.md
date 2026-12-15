# Proposal only: finish the full Litecoin pass with GPU accumulation

No long run is authorized or started by this proposal. The original training/
development budget is **0 seconds**; the historical **1,941 seconds** unused overall
accounting has expired absolute deadlines. The benchmark was separately authorized
and did not renew those budgets. Preserve the older 95/120-minute CPU-accumulation
proposal as historical evidence.

The one real comparison passed independent QA. Full-update throughput was
1.289 versus **4.494 origins/s**; including each checkpoint write it was
1.261 versus 4.187 origins/s. One ordered pair does not establish repeatability or
forecast skill. The candidate's sampled conservative whole-device peak was
**10,163 MiB**, leaving **937 MiB** to the unchanged 11,100 MiB cap. Actual
future memory must pass fresh admission and telemetry; these measurements do not
reserve headroom or explain historical system instability.

## Fixed continuation

Continue from the original **latest update27**, not either nonresumable benchmark
snapshot. Preserve original best26 and development history0/13/26. Process all
remaining **6,204 origins / 25 updates28–52**, completing the original13,116-origin
pass. The last update has60 origins and178 valid cells, normalized by actual cells.
The two experimental benchmark updates do not advance production progress.

Keep seed7, hourly origins, canonical five-minute labels,880buckets/17,600inputs,
frozen pinned Phi4 NF4/double/BF16, FP32 custom model/loss/CPU AdamW, microbatch1,
effective256, encoder/mean3e-4 andvariance1e-4, and all other settings unchanged.
Use native GPU accumulation with once/update CPU gradient transfer. No scheduler,
extra evaluation, epoch, seed, subset or tuning.

Evaluate full development point loss only at39 and52. Preserve initialized and
previously evaluated checkpoints as eligible candidates, including best26; exact
ties favor the earlier checkpoint. Save a resumable checkpoint after every
completed update. Calibration fits only Q4 2024, then validation uses the matched
4,176 H1 2025 origins against identical canonical target cells. Historical models
used hourly labels/different features; this is not an architecture-only comparison.
Keep H2 2025 unscored. Evaluation microbatch1, inference-mode outputs streamed to
CPU, no retained graphs or per-origin CUDA tensors.

## Phase estimates and proposed caps

| Phase | Planning seconds | Basis |
|---|---:|---|
| Integrity/data/parent-lineage preflight |70|Estimate: benchmark pre-model-ready minus model load was 55.58s; allow extra parent provenance I/O|
| Official model load |90|Measured90.16s in this benchmark; not a guaranteed future time|
| Restore/transport transition |3|Measured candidate2.36s scratch restore; extrapolated for reviewed production transition|
| Remaining training |1380|Extrapolated6,204 / 4.494432 origins/s from one full256 update|
| Development39/52 |216|Extrapolated two historical full evaluations averaging108.03s; not measured with this candidate|
| Regular25 checkpoint writes |105|Extrapolated25 x measured4.187s|
| Up to4 extra development-selection writes |17|Planning allowance using same measured checkpoint cost|
| Calibration predictions and fit |120|Inference projection108.0s at historical development rate; fit cost unmeasured, allowance included|
| Matched validation predictions |205|Extrapolated4,176 origins at historical no-grad development rate; not measured here|
| Final fingerprint, reload/replay and metric evidence |90|Unmeasured future composite; explicit allowance, not a measured guarantee|

Central planning total is approximately **38 minutes**. Training/development plus
checkpoint I/O projects approximately **29 minutes** before contingency; this does
not assume the first-pair speed is sustained. Propose a **NEW 40-minute training/
development cap and NEW 60-minute overall host-job cap**. Overall covers preflight,
loading, restore, training, development, all checkpoint writes, calibration,
validation, required in-job replay/metric evidence and cleanup. No automatic
extension/retry. Independent agent review after the job is separate wall time,
not silently counted as zero or guaranteed inside the host-job cap.

## Prerequisite before any launch

Explicit user approval of the new runtime window is required. Implement and
independently review the smallest production transition binding the unchanged
parent27 and best26 hashes, full original identity/budget history, optimizer
moments, saved RNG/permutation/offset/preprocessing/selection and the exact new
source/backend. Neither ordinary immutable identity checks nor expired
`Caps.restore` may be bypassed. Use a new run directory and an explicit separate
execution-window ledger; never rewrite original checkpoints or deadlines.
The transport-only scratch migration and equivalence are verified, but are not
this production-window adapter. Parent best26 must remain selectable even if no
later checkpoint improves it.

Create fresh reviewed receipts/configuration for that transition. Old one-time
launchers and the manual fresh-run script must not be used to evade source hashes,
start from scratch, or reset the old cumulative budget. No continuation command is
ready until that bounded implementation/review passes. On integrity/nonfinite/
OOM/cap/telemetry/deadline failure, preserve the last committed checkpoint and stop.
User-accepted historical reliability uncertainty remains; no new RAM-test gate.

Evidence: [benchmark](../LTC_GPU_ACCUMULATION_BENCHMARK.md),
[independent results QA](../QA_LTC_GPU_ACCUMULATION_BENCHMARK.md),
[reader repair](../routing/LEDGER_SIZE.md). Detailed numerical estimates are in
`runs/ltc-highres/gpu-accumulation/continuation-estimate.json`.
