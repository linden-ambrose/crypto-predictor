# Approved full-data Litecoin history-token comparison

Status: **schedule approved; final runner/target QA and resource admission required before launch**. This replaces the subset
proposal as the intended next experiment, without deleting that historical
proposal. Reuse approved ingestion, feature/loss/encoder and actual GPU evidence;
do not fetch again, repeat probes, add coins, epochs, seeds or tuning.

## Fixed experiment

- Representation `ltc-5m-history-60d-v1`: all880 buckets/17,600 coordinates,
 100,629,504-parameter FP32 encoder, learned LTC identity and two-token frozen
 official Phi-4, unchanged NF4 double quantization/BF16 compute/SDPA.
- Seed7; microbatch1 for training **and every evaluation phase**; effective
 batch256 (256 accumulation microsteps per full update). One full training pass.
- All13,116 trainable fit origins, not a subset. The store has13,119 eligible
 fit input rows; only the final three origins have no matured target at any
 horizon and cannot contribute a loss. These are2024-06-30 21:00/22:00/23:00UTC.
 All other rows remain, including rows with partially missing/maturing targets.
 Mature fit targets per3/24/168h remain13110/13086/12942; total39,138 valid cells.
- Chronology unchanged: fit Jan2023–Jun2024; development Jul–Sep2024;
 calibration Oct–Dec2024; validation Jan–Jun2025; H2 final holdout untouched.
 Training-only positional feature normalization and target scales stay fixed.
- Reviewed accuracy-first mean/variance objective: float32 arithmetic, safe
 masking, uncertainty weight1, standardized variance floor1e-4, detached
 variance features/residuals, mean gradients through frozen Phi-4, separate
 clipping groups. No training `no_grad`, detached mean or cached backbone outputs.
- Retain the reviewed **forecasting** Adam preset: lr.001, weight_decay.0001.
 Explicit `foreach=False` uses the measured lower-memory execution backend.
 This is not AdamW or a switch to the probe's lr1e-4/zero-decay settings.
 The existing forecasting constructor leaves foreach unspecified; the new
 adapter must set it explicitly and record it. Accumulation and nonzero decay
 memory/throughput were not directly measured by the short probe.

Data/layout/preprocessing hashes and approved source receipts are in
`runs/ltc-highres/full-data-plan/schedule.json`. No global policy/configuration
changes are part of this proposal.

## Updates, normalization and checkpoint selection

Preserve the reviewed NumPy default_rng(seed7) permutation of all trainable rows.
There are51 full256-origin updates and a final60-origin update: **52 updates /
13,116 microsteps**. For that exact permutation, the final window has178 valid
cells (60/60/58 by horizon). Each microbatch's valid-cell mean is weighted by
its valid count divided by the **actual full-update valid count**. Never divide
the final update by256 origins or768 nominal targets. Recompute and verify the
count from the saved sampler; no invalid labels enter arithmetic.

Evaluate the entire development set with at least one matured label
(2205 rows;6429 valid cells) at updates **13,26,39,52**, including end-of-pass.
Use the existing standardized point-loss criterion exclusively, minimum
improvement1e-4 and earliest checkpoint on a tie. Preserve patience3; with these
four events it cannot stop before the final event. Complete the full pass;
never use calibration or validation for epochs, stopping or selection.

At every completed update, atomically save resumable `latest.pt`, including all
custom weights, Adam moments, scheduler state (`None` for constant lr), CPU/CUDA
RNG, sampler permutation/offset, valid-count progress, pending development event,
phase times and exact config/data/preprocessing/model/source provenance. Save
`best.pt` only after a completed qualifying development event. Keep bounded
latest/best files, not52 separate1.2GB copies; temporary writes must preserve
previous complete checkpoints. Save best-selection scores/events separately.

An incomplete accumulation or partially failed optimizer update must never be
saved as committed. On OOM/nonfinite state, abort and preserve the previous
durable checkpoint; record any completed-but-not-durable update separately.
No automatic restart or retry. A later approved resume continues the saved
permutation, not a new pass or new budget. Existing CPU/full-encoder and actual
GPU reload evidence is reused; no additional GPU shadow test is required here.

## Phase estimates and concrete caps

Saved real probe: eleven steady microbatch1 steps yield **4.6683345 examples/s**;
first step1.257s; model load79.785s; total preflight/bootstrap/current full weight
hashing66.715s; checkpoint save/reload/hash/resumed step3.960s. These observations
are measured. All full-run phase totals below are **extrapolations/allowances**.
The probe performed an optimizer step per example; the proposed run accumulates
256 examples. Sustained accumulation and forward-only evaluation are unmeasured.

| Phase | Rows/work | Estimated minutes | Basis |
|---|---|---:|---|
| Loading/preflight | existing checkpoint, source/store checks |2.44|Measured load+preflight proxy |
| Training |13,116 microsteps,52 updates |46.83|Measured steady rate extrapolated |
| Development |4 ×2205 streamed rows |31.49|Training rate used as forward-only proxy |
| Checkpoint I/O/selection restore |65 roundtrip-equivalents budget |4.29|Measured3.960s combined operation proxy |
| Calibration |2204 rows with any valid label |7.87|Training rate proxy; masks retained |
| Validation |4176 common origins |14.91|Same proxy; all models share events |
| Final fingerprint/CPU metrics/evidence | bounded artifact work |2.00|Allowance, not a measurement |
| **Expected job total** | |**109.82**|No claim of measured full-run runtime |
| **Overall hard cap** | |**140.00**|**30.18min contingency (~27.5%)** |

The I/O estimate budgets52 latest saves, four development-related latest saves,
up to four best saves, final persistence/selected restore and remaining margin.
Save-only/read-only durations were not individually measured; applying the
entire roundtrip cost is a conservative planning proxy, not a guaranteed bound.
Forward passes may be faster than the training proxy; do not shorten or enlarge
the schedule based on validation outcomes.

**Training/development/checkpoint cap:105minutes (6300s)** from full model-ready
state. Base estimate is82.61min; contingency22.39min. **Overall cap:140minutes
(8400s)** starts before environment initialization/weight verification/loading
and includes all checkpointing, calibration, validation, fingerprints and job
evidence. The reviewed host boundary must stop work by8390s, reserve the existing
launcher's8s cleanup grace and2s receipt allowance, and provide a direct host
STOP receipt independent of worker availability. No automatic extension.

If the pass or required development selection fails to complete, mark the
full-data run incomplete and preserve latest/best; **do not score an incomplete
pass as this full-data comparison**. If the full pass/selection succeeds but
remaining time cannot accommodate calibration plus validation, preserve the
selected checkpoint and mark scoring pending. Partial predictions are explicitly
incomplete and cannot be published as full validation metrics.

This140-minute cap covers the single new Phi-4 job and its bounded CPU evaluation
work. Independent review wall time is separate. It does not authorize an extra
model fit or a capacity-matched control run.

## Tight-memory execution

Systems alone launches through the canonical shared lock and a specifically
approved, independently reviewed **full-data** host entrypoint. Do not extend
or repurpose the600-second feasibility bridge. Check live device/process memory
after lock acquisition and before loading: require at least the proven
11,301MiB free starting condition, no competing GPU job and enough host/disk
space for bounded checkpoint staging. If unavailable, stop without preempting
other work, changing environments or repeatedly retrying.

The probe's final686MiB free memory is tight. Nonzero weight decay and accumulated
gradients may add transient allocations; the preflight condition is necessary,
not proof of safety. Log actual headroom/peaks at the first complete accumulated
update within the approved fit, and abort on OOM or unsafe headroom. Do not shrink
the encoder, change precision/optimizer, offload or substitute a subset.

Release per-iteration outputs/loss references and computation graphs after
backward. Development/evaluation use inference-only no_grad/inference_mode,
microbatch1, immediately transfer predictions to CPU and append them to files;
never accumulate GPU outputs. Do not instantiate a second Phi-4 or duplicate
GPU custom/optimizer states to load the selected checkpoint. Before post-fit
evaluation, clear gradients and discard live optimizer state after durable
checkpoints exist; restore selected custom weights into the same backbone.
Unused allocator blocks may be released at phase transitions; record this
explicitly rather than assuming reserved memory is free.

## Comparison and calibration contract

The archived baselines include zero-return, volatility intervals, ridge,
small numerical raw/calibrated and earlier hourly Phi-4 raw/calibrated. All
seven record sets intersect the new store at the same **4176 hourly origins /
12,528 horizon events**. Also require identical forecast times, endpoint and
label-availability semantics, asset/venue/quote and valid masks.

**Important matching finding:** archived recorded targets are not identical to
the new five-minute labels. Maximum absolute difference is.001587123 log-return
units; differences above1e-12 occur at4121/4150/4161 events by horizon. This
original saved-target check included float32 rounding. The subsequent raw-source
audit identifies261/260/251 meaningful differences above1e-6, maximum
.00158712197469538. No local alignment/construction defect was found; upstream
granularity or retrieval/revision cause remains unresolved. Independent canonical
target approval is docs/QA_LTC_FULL_TARGETS.md; historical records remain unchanged.

All new comparison losses must use one canonical truth: the independently
approved five-minute exact-endpoint labels. Create a separate, explicit
**archived-prediction replay against canonical five-minute truth**, preserving
archived predicted means/bounds and raw/calibrated provenance; never copy old
metric tables or silently replace targets inside historical artifacts. The
prelaunch comparison review must establish compatible return definitions and
origin-price anchors; if incompatible, block that comparison and propose a
bounded baseline reproduction separately rather than rebasing silently.
Legacy calibration factors were fitted on legacy targets; disclose this and
make raw forecasts the primary archived uncertainty comparison. Historical
calibrated results are not identically calibrated on the new truth.

New Phi-4 calibration uses only the2204 Q4 rows with any valid target, retaining
per-horizon mature masks (2203/2182/2038 cells). Save **raw Q4 predictions** and
factor-fitting inputs so independent numerical reproduction is possible.
Apply frozen factors on H1 validation only. Report raw and calibrated results
separately; calibration cannot change checkpoint choice or point predictions.

Report MAE/RMSE; Gaussian NLL for explicitly Gaussian models; proper interval
scores,80% coverage and width; predicted sigma summaries and raw standardized
variance-floor saturation by3/24/168h. Do not invent Gaussian sigma from a
quantile-only interval. Define floor saturation asv<=floor×(1+.001), before
calibration; unsupported baseline floor/NLL fields are N/A, not zero. Inverse
scale both mean and sigma with saved training-only scales. Sigma is not an
interval half-width or a guaranteed confidence bound.

Disclose native new horizon eligibility4341/4320/4176 and common-intersection
exclusions165/144/0. Prespecify paired14-day time-block resampling with7-day
sensitivity; H1 gives only about13 primary blocks and weekly target losses
overlap. One seed/one pass is preliminary.

This compares complete forecasting pipelines: source resolution, much larger
encoder, historical optimization budgets and calibration truth differ.
It cannot attribute improvement solely to temporal resolution or Phi-4.
A new capacity-matched numerical control remains a separately approved future
experiment. No profitability, other-coin transfer or final-test claim follows.

## Required review and reproduction

Prelaunch, distinct independent QA reviews only the **new full-data adapter and
fixed entrypoint**: exact full row admission;52 updates and178-cell final-window
normalization; four full development events; selection/commit/resume boundaries;
foreach/decay/clip groups; streamed microbatch1 inference and no graph retention;
single-backbone selected reload; immutable checkpoints/provenance; OOM/deadline/
STOP cleanup; canonical-target comparison semantics. Reuse existing data/loss/
representation/GPU approvals. Register report paths first and route genuine
implementation/review assignments under standing GLiDE consent and existing QA
floors/applicable scoped exceptions. This proposal is not new QA approval.

Postrun, QA checks selected-checkpoint identity, saved sampler/full-pass progress,
raw Q4 factor fitting, raw/calibrated H1 predictions, common-event baseline replay,
metrics, peak memory/timings and absence of H2 scoring. Preserve prior evidence.

Reproduce schedule arithmetic from the repository root now:

```bash
.venv/bin/python runs/ltc-highres/full-data-plan/estimate.py
```

The approved settings are in `runs/ltc-highres/full-data-plan/schedule.json`.
The full-data adapter is implemented; final independent runner/entrypoint review
and fresh memory admission remain required. After those gates, only the systems
worker launches this fixed host entrypoint from the repository root:

```bash
.venv-backbone/bin/python runs/ltc-highres/full-data-plan/approved_training_once.py
```

It uses the canonical shared GPU lock and isolated systems worktree, validates
formal approvals/source receipts, and enforces the approved hard caps. No manual
bypass or second run is authorized. Checkpoints and progress are under
`.worktrees/systems/runs/ltc-highres-full/training/`; the host PID receipt is
`runs/ltc-highres/live-launcher.json`.

First-update admission requires at least512MiB sampled actual device free memory,
not total-minus-used. If a finite completed update falls below that gate, save it
if safe, stop without further training/scoring, and report a resource blocker.

The independently authored, source-hash-pinned prediction oracle reloads selected
custom weights into the same backbone and checks first/middle/last calibration
and validation origins within this job. It compares saved raw/calibrated outputs
at1e-4 standardized tolerance. This is six-origin checkpoint prediction parity,
not a full independent CUDA trajectory or full prediction replay.
