# Two-asset synchronized pilot — refined proposal (2026-10-25)

This document grants no execution, budget or GPU use. The scientific design inherits
[ASSET_SET_EXPERIMENT_PLAN.md](ASSET_SET_EXPERIMENT_PLAN.md); only the deltas are below.
Adapter: `crypto_predictor/multiasset_sets.py`, reviewed in
[QA_MULTIASSET_ADAPTER.md](QA_MULTIASSET_ADAPTER.md) (PASS_WITH_CONDITIONS; report preserved).
The condition fixes are listed at the end and need a new independent review.

## Pair, registry and scored population
The pair is BTC-USD + ETH-USD. It was chosen on coverage and engineering grounds only: no
gaps, no late start, the two most liquid products, and N=2 is the only size measured so far.
Forecast performance played no part. The universe is not survivorship-free, and two
correlated coins are not independent evidence.

The pilot registry is the pair only, `coinbase_exchange:BTC-USD`=0 and
`coinbase_exchange:ETH-USD`=1, in canonical relative order. A pair registry is needed because
the strict checkpoint requires target scales for every registry key. The earlier text gave
IDs 1, 2 from the 12-key registry; this replaces that. `to_model_inputs` now requires the
model registry and rejects any key, order or ID-mapping mismatch.

Inputs depend only on information available at origin T: a store row admitted at T, published
by T+60 s. Target validity selects which cells are scored and drops origins with zero valid
cells. It never feeds features, identities, `input_available` or the attention mask; a test
erases every dev label and checks that inputs are unchanged. The counts below were recomputed
from the approved stores (eligible means at least one valid cell). Calibration and validation
appear for reference only; this pilot does not touch them.

| Split | Candidates | No input | No valid target (maturation-only / future-dependent) | Eligible | Both available |
|---|---|---|---|---|---|
| fit | 48192 | 16 | 3 (3 / 0) | 48173 | 48169 |
| dev | 2208 | 0 | 3 (3 / 0) | 2205 | 2205 |
| calibration | 2208 | 1 | 3 (3 / 0) | 2204 | 2204 |
| validation | 4344 | 0 | 3 (3 / 0) | 4341 | 4340 |

Scored cells (3/24/168 h) among the eligible fit origins:
- Valid: 96308 / 96264 / 95976 (BTC 48150/48128/47984, ETH 48158/48136/47992).
- Unscored because the input was unavailable: 4/4/4.
- Unscored because the label had not matured (a deterministic function of T): 0/42/330.
- Unscored because a matured endpoint was unobserved (depends on the future): 34/36/36.

In dev, the valid cells are 4410 / 4368 / 4080 and there are no unobserved endpoints. No
origin is excluded because of future data. `SynchronizedSets.label_selection()` reports these
counts.

## Arms
All four arms use the same eligible origins, canonical targets, fit-only scales, masks,
preprocessing and development cells.
- **(a) Zero-return.** A comparator only: point forecast 0 on the same scored cells. It has no
  optimizer and gets no GPU time.
- **(b) Independent per-asset.** One shared model. Each origin's [1,2] set is reshaped to
  [2,1], so each asset is its own one-token set and there is no cross-asset attention.
  - Training: one origin per microstep, the same 256-origin updates as (c).
  - Identity: the same registry embedding.
  - Readout: the same per-token mean/variance head.
  - Normalization: the same valid cells, pooled valid-cell normalization and loss.
  - Optimizer: a fresh optimizer with the same preset and clipping.
  - Initialization: `torch.manual_seed(7)` immediately before model construction, so its
    initial trainables are bit-identical to (c). The runner checks this.
- **(c) Joint, frozen backbone.** Both assets in one position-free set; the encoder,
  identity, token norm and heads are trainable, with no LoRA.
- **(d) Joint + rank-8 Q/K LoRA.** (c) plus alpha 8, dropout 0 Q/K-only adapters, with V
  exactly zero. LoRA B starts at zero, so its initial forecasts equal (c) exactly; the shared
  initial trainables are checked against (c).

Remaining differences, disclosed:
- (b) and (c) have identical parameters. They differ in per-token context and backbone
  sequence layout (two one-token sequences versus one two-token sequence), with near-equal
  FLOPs.
- (d) adds 5,324,800 parameters and the matching compute.
- Every arm sees the same data, but attention, LoRA capacity and optimization dynamics
  interact. The comparison is interpretable, not perfectly causally isolated.

LTC checkpoint 39 is a reference only and is not a controlled arm. Checkpoint 352 is not
promoted. Neither is retrained or replaced.

## Training schedule (bounded update budget)
- **Sampler.** The adapter's `epoch_order` with seed 7, epoch 0, a PCG64 permutation of the
  48173 eligible fit origins without replacement. There is one set per microstep and an
  effective batch of 256 sets.
- **Coverage.** 100 updates = 25,600 set presentations = 25,600 distinct origins, about
  0.531 of the fit population (one epoch is about 188.2 updates), with no repetition.
- **Resume state.** The sampler state (split, seed, epoch, position, total, order sha256),
  the torch/NumPy/Python/CUDA RNG states and the complete native AdamW moments go into each
  checkpoint. Resume continues at that position.
- **Normalization and losses.** Every update is normalized by its actual valid cells. The
  pooled mean means assets and horizons with more valid cells weigh more; per-asset counts are
  reported (QA finding 7). A final partial update, if ever scheduled, is normalized by its
  actual cells, as in the LTC continuation; this budget has none. The variance branch stays
  detached, and invalid cells never reach the loss or gradients.
- **Optimizer.** The approved constant rates are reused unchanged (`ADAMW_PRESET`): 3e-4 for
  the encoder group (encoder, identity, token norm, adapters), 3e-4 for the mean head and
  1e-4 for the variance head, with weight decay 1e-4, betas (0.9, 0.999), eps 1e-8 and no
  scheduler. The reviewed asset-set backend also clips the mean/shared and variance groups
  separately at 1.0. The LTC continuation had no clipping; this difference is disclosed.
- **Development and checkpoint selection.**
  - Dev point loss is computed on the 2205 dev origins at updates 0, 10, …, 100.
  - The checkpoint is the lowest dev loss, earliest on ties.
  - Updates, time and context exposure are reported separately.
- **Out of bounds.** No hyperparameter is chosen from validation outcomes. Calibration and
  validation execution are deferred, and the holdout is untouched.
- **Stops.** A run stops on any of:
  - a non-finite loss or gradient;
  - telemetry staler than 3 s;
  - a breach of the 11,100 MiB whole-device cap;
  - the wall cap;
  - a failed integrity check.

## Estimates and the required preflight
The current figures are extrapolated, not measured:
- **Measured, synthetic only.** N2/B1 sampled peak was 10401 MiB, against an 11100 MiB cap.
  That reference ran 2 synthetic updates of 1–2 microsteps each and recorded a cumulative
  `cpu_optimizer_seconds` of 2.77 s. The per-update CPU AdamW cost for the real pair is
  unmeasured. No CPU-optimizer figure feeds admission or any schedule estimate.
- **LTC N=1 continuation.** 52 updates × 256 microsteps took 2356 s of wall time.
- **Superseded guess.** The earlier 60–90 s/update guess is replaced by the measured profile below.

The revised preflight replaces that guess with profiling measurements. Code:
`crypto_predictor/pair_preflight.py` and `scripts/pair_preflight.py`, CPU-tested with a
lightweight double. It runs **isolated profiling updates of effective batch 32, not pilot
updates**. Every artifact is labelled `isolated_profiling_update_effective_batch_32`, and
none completes any part of the 100-update pilot above.

Inputs:
- the real synchronized fit inputs, in evidence mode, bound to the receipted full rehash and
  the approved index;
- the fixed config digest;
- a plan digest of 32 distinct eligible fit origins, fixed by a CPU dry run before launch.
  They are the first 32 of the seed-7, epoch-0 permutation, the same for every configuration,
  and never chosen by observed loss.

No development, calibration, validation or holdout data are read. Full-development
evaluation time stays unmeasured, so any pilot schedule remains provisional.

Configurations run in a fixed order within one session:
1. joint + rank-8 Q/K LoRA (d);
2. joint frozen (c);
3. independent per-asset (b), only if admission still permits.

Zero-return (a) gets no GPU time. Each admitted configuration builds a fresh model
(`torch.manual_seed(7)` immediately before construction), a fresh optimizer and its own
sampler progress and checkpoint. It then runs:
- 32 microsteps at microbatch 1;
- one valid-label-normalized optimizer update: each microstep loss × its valid cells,
  summed, divided by the update's total valid cells. This uses the approved accumulation
  contract, and point and uncertainty are both means over the same valid cells;
- a complete scratch checkpoint write;
- a strict reload, with a state-corruption and exact-restore check.

No trained state crosses configurations. Initial shared trainables and initial forecasts
must equal the first configuration's exactly; LoRA B is zero. The frozen-base fingerprint at
each checkpoint must equal the post-load fingerprint. For (b), set presentations (32 origins),
model sequences (64 one-token sets) and asset presentations are reported separately. Its
per-asset semantics are unchanged.

Each configuration records:
- construction time;
- per-microstep times, with warm-up (first microstep) separate from the steady state;
- accumulation/backward time;
- gradient normalization and transfer;
- CPU optimizer and weight-transfer deltas;
- checkpoint write, file hash and strict reload;
- valid-label counts;
- sampled whole-device and PyTorch peaks, and telemetry gaps.

Per-microstep synchronization and periodic manifest commits are instrumentation overhead
and are reported as such.

Each completed configuration also gets an estimate for a 256-set update, labelled as an
estimate and not a benchmark. Accumulation is the first microstep plus 255 × the steady
mean. Gradient transfer and the optimizer step count once. It is not the 32-step duration
multiplied by eight. Warm-up, accumulation-length and memory uncertainties remain: a 32-step
profile does not establish memory safety or equivalence at effective batch 256.
Unmeasured configurations get no estimate; none was unmeasured in the executed session.

Limits and outputs:
- The post-load budget is 600 s, the reviewed watchdog cap, which is stricter than the 15 min
  spec limit.
- The overall cap is 1500 s on the monotonic clock from launch entry. It includes:
  - pre-lock validation and integrity checks;
  - loading;
  - child finalization (60 s reserve) and child exit (30 s);
  - host SIGTERM shutdown (8 s, covering gpu_job's 5 s grace and SIGKILL);
  - the read-only cleanup receipt (12 s, two `nvidia-smi` queries of at most 4 s each,
    skipped if the budget is gone).

  The host sends SIGTERM at 1480 s. These are best-effort wall-clock bounds: host stalls
  delay every timer and signal, and overruns are recorded, not hidden.
- Admission rules (the guard, watchdog and allocator quota are unchanged):
  - the first configuration uses the reused N2 reference (peak plus 512 MiB spare, below the
    cap) and needs at least 180 s;
  - each later configuration needs the prior configuration's sampled peak plus 512 MiB to fit
    under the cap, plus enough time;
  - an accumulation projected to cross the deadline stops before the optimizer step. Its
    gradients are discarded, no checkpoint is written, and the configuration is reported as
    interrupted.
- Only whole profiling updates run. There is no reduction below 32, no reordering, no trial
  ladder, no OOM ladder and no retry.
- There is one launch through `scripts/gpu_job.py` and the shared lock.
- Before the lock is taken, `launch` validates:
  - the exact independent PASS receipt, with no open conditions and the reviewer bound to the
    router-recorded distinct invocation;
  - router approvals, with root bytes equal to the approved worktree bytes;
  - the dry run, recomputed from current sources and stores, so that a forged or stale dry
    run is rejected;
  - the authorization;
  - the durable reference copy;
  - the route and invocation, through the existing approved-host router.

  The child rechecks all of these under the lock. Failure evidence is written atomically.
  The host approval is a permission-prompt decision and is not recorded as CLI proof.
- The reused allocation manifest is copied byte-for-byte to
  `runs/pair-preflight-v1/evidence/` with provenance; the original is left unmodified.
- Output is scratch only, under `runs/pair-preflight-v1/actual-preflight`. It is never
  promoted.

## Preflight results (executed once, 2026-10-25; profiling, effective batch 32)
One launch, exit 0, cleanup PASS (processes absent, lock reacquired), 292 s wall inside the
1500 s cap, 133 s post-load inside 600 s, frozen-base fingerprint unchanged, no promotion, no
retry. Evidence: `runs/pair-preflight-v1/` (`actual-preflight/manifest.json`, `gpu-launch.json`,
`cleanup-receipt.json`). Route: deterministic local policy (`fallback:no_key`; the launch process had no provider key), claude-opus-5-5/high, matching the recorded invocation. Code QA: attempt 1
FAIL (approvals under the wrong router config, found by the reviewer and by a pre-lock stop
that spent no launch), attempt 2 PASS_WITH_CONDITIONS, conditions closed. Artifact QA: see
the results review. All three configurations were admitted and completed; none is unmeasured,
declined or interrupted. Real fit inputs only (same 32 origins, 192 valid cells each), no
development scoring, so evaluation throughput stays **unmeasured**.

Model load 89.1 s (+56.4 s full weight SHA check, 6.6 s frozen fingerprint). Per configuration
(one 32-microstep update, then checkpoint write and strict reload):

| Config | first microstep | steady microstep | accumulate | grad norm/clip/transfer | CPU AdamW step | update total | ckpt write | strict reload | sampled peak |
|---|---|---|---|---|---|---|---|---|---|
| d joint + Q/K LoRA r8 | 0.67 s | 0.320 s | 10.64 s | 0.69 s | 2.40 s | 14.40 s | 11.1 s | 9.7 s | 10231 MiB |
| c joint frozen | 0.23 s | 0.236 s | 7.60 s | 0.46 s | 2.13 s | 10.80 s | 11.1 s | 9.6 s | 10173 MiB |
| b independent N=1 | 0.24 s | 0.238 s | 7.67 s | 0.46 s | 2.18 s | 10.92 s | 10.9 s | 9.6 s | 10191 MiB |

Sampled peaks are whole-device conservative figures at 0.1 s sampling (cap 11100 MiB,
about 870 MiB of sampled headroom); 1630 samples, no gaps over the 3 s freshness limit
(max gap 0.36 s). Brief spikes can be missed, and 32 microsteps do not establish memory
safety at effective batch 256. Instrumentation (a device synchronize per microstep,
manifest commits every 8) adds overhead an unsynchronized loop would not have.
Measured CPU AdamW is about 1.4 s inside the 2.1–2.4 s step (the earlier unsupported CPU-AdamW
figure is not used anywhere). Initial-state checks: all three arms start from the same seed-7 shared
trainables (arm d ran first; its LoRA B is zero) and (c)/(b) initial forecasts match exactly; (c) and (d) report identical fit objective, as
expected with zero-initialized LoRA B. These are fit-only training objectives, not evaluations.

**Estimates for one 256-set update** (estimate, not a benchmark: first microstep + 255 × steady
mean, fixed gradient transfer and optimizer counted once; not 32-step time × 8):
d ≈ 85.4 s (accumulate 82.3), c ≈ 63.1 s (60.5), b ≈ 63.7 s (61.0).
For 100 updates (25,600 distinct origins, about 0.531 of the 48,173 fit origins): d ≈ 2.4 h,
c ≈ 1.75 h, b ≈ 1.8 h, about 5.9 h for all three arms together (not per arm), **before**
development evaluation and checkpointing. (The estimate also omits a measured ≈0.6 s per update of data assembly, under 1%.) Checkpoint cost is about 21 s per save plus reload (up to 11 saves per arm at
every-10-update development points if each improves, ≈ 4 min). Uncertainties: warm-up beyond
the first microstep, extrapolation from 32 to 256 microsteps, synchronize overhead, sampled
memory, and that every profiled origin had all six cells valid (the real pilot has a few
unmatured cells). Development evaluation time is unmeasured, so every pilot window is
provisional until a bounded dev-throughput measurement (≤128 origins) is approved.

**Practicality.** All three trainable arms are individually practical on the measured
hardware: ≈ 63–85 s per 256-set update, memory margin positive in sampled telemetry. They
are not free: ≈ 5.9 h of GPU training for 100 updates in each of the three arms, plus dev evaluation. The measured
fixed costs are small, so the Q/K-LoRA arm costs about 35% more per update than frozen.
The existing runner is a one-shot profiler, not a trainer: a multi-update, resumable,
reviewed trainer (persisted sampler/RNG/optimizer state, per-window stop rules like the LTC
process continuation) must be written and independently reviewed before any pilot run.

**Scientific comparisons supported.** Zero-return (no GPU) vs the three arms on identical
dev origins and masks; (c) vs (b) isolates cross-asset attention with a frozen backbone; (d)
vs (c) isolates Q/K adapter capacity on the joint model. Confounds remain: (d) adds
5,324,800 trainable parameters and ~35% more compute per update; (b) processes 64 one-asset
sequences while (c)/(d) process 32 two-asset sequences (same cells, same normalization, same
shared trainables and initialization, but different attention context and token counts);
two correlated coins, one seed, development-only selection, no survivorship-free universe.
The pair preflight supports no twelve-asset feasibility claim.

## Batch-256 resume verification (executed once, 2026-10-26; scratch, not pilot progress)
Joint Q/K-LoRA arm, real BTC/ETH fit inputs, `pair-trainer-gpu-verify-v1`. Route: live GLiDE
(`source: glide`), claude-opus-5-5/high. One launch, exit 0, cleanup PASS (processes absent, lock
reacquired), 416 s wall inside 1500 s, 262 s post-load inside 600 s, no telemetry gap over 3 s
(max 0.44 s), sampled peak 10,256 MiB of 11,100 (844 MiB headroom), frozen base unchanged. Evidence:
`runs/pair-trainer-v1/actual-verification/`, `gpu-launch.json`, `cleanup-receipt.json`. Code QA:
attempt 1 review (PASS_WITH_CONDITIONS with a launch blocker, recorded in the router as a failed attempt) found before any launch, attempt 2 PASS
([QA_PAIR_TRAINER_CODE.md](QA_PAIR_TRAINER_CODE.md), [_2.md](QA_PAIR_TRAINER_CODE_2.md)).

Exactly two scratch 256-set updates (labelled `scratch_resume_verification_effective_batch_256`;
`pilot_updates` 0, never promoted, never a pilot initialization):
- **Update 1:** 256 distinct origins (sampler 0 to 256), 1532 valid cells, complete update 85.5 s
  (first microstep 1.38 s, steady 0.31 s, accumulate 81.8 s, normalize/clip/transfer 0.68 s, CPU
  AdamW step 2.35 s). Checkpoint written (1.27 GB), AdamW steps [1].
- **Destroy and reconstruct:** model, optimizer, parameters and CPU masters released (weakref proof)
  around the same frozen backbone (0.6 s), reconstructed in 1.4 s, strict reload 10.3 s: progress,
  optimizer state, CPU masters, torch/numpy/python/CUDA RNG states all restored; reloaded
  predictions on the fixed fit-derived check input: maximum absolute difference 0.0 on one probe
  origin (mean and variance outputs), tolerance 1e-5; the bytes were not compared, so this is value
  equality on one probe, not a bitwise or general CUDA-equivalence claim.
- **Update 2:** consumed the next scheduled origins (sampler 256 to 512), 1526 valid cells, 83.5 s,
  AdamW steps [2]. Cumulative: 512 set presentations, 1024 asset presentations, 3058 valid cells.
Model loading: 83.6 s + 53.2 s weight SHA check + 6.4 s frozen fingerprint (about 143 s).
The batch-256 measurements (85.5 s, 83.5 s per update) match the earlier extrapolation (85.4 s)
within about 2%, which supports the same extrapolation for the frozen and independent arms; those
two remain **untested at batch 256 and for resume on GPU**.

**Development forward timing** (256 predetermined eligible dev origins, 16-origin warm-up inside,
1536 valid cells, scores discarded; timing only, no optimizer updates):
d (scratch model after the two updates) 13.1 s total, 0.050 s/origin steady; c (fresh init, no
training) 10.5 s, 0.040 s/origin; b (fresh init) 10.3 s, 0.040 s/origin; streaming reduction about
0.25–0.37 s per 256 origins. Full-dev (2205 origins) extrapolation: d ≈ 113 s, c ≈ 91 s, b ≈ 89 s per
evaluation (a linear extrapolation; synchronize instrumentation included).

## Proposed pilot execution (for separate approval; nothing authorized)
Per arm, 100 updates = 25,600 distinct origins, about 0.531 of the 48,173 fit origins, with
predetermined dev evaluation at updates 0, 10, …, 100 (11 evaluations) and a latest-resumable
checkpoint at each, best-dev kept distinct. Per-arm total runtime, not training alone:

| Arm | 100 updates | 11 dev evals | 11 checkpoints | load/verify | total | +25% contingency on train/dev |
|---|---|---|---|---|---|---|
| d joint + Q/K LoRA | 8,450 s (measured per-update) | ≈1,250 s | ≈130 s | ≈143 s | ≈2.8 h | ≈3.4 h |
| c joint frozen | ≈6,310 s (estimate) | ≈1,005 s | ≈130 s | ≈143 s | ≈2.1 h | ≈2.6 h |
| b independent | ≈6,370 s (estimate) | ≈990 s | ≈130 s | ≈143 s | ≈2.1 h | ≈2.6 h |

Total ≈ 7.0 h, ≈ 8.7 h with contingency, not the 5.9 h training-only figure. Order c, b, d
(all three are in scope; LoRA is not conditional on another arm beating zero-return). Retained
immutable checkpoints are about 1.2–1.3 GB each, ≈ 14 GB per arm if every evaluation checkpoint
is kept; plan disk or pruning of non-latest/non-best files.

**Provenance of the provider key.** The route used the provider key loaded into the launcher environment
by `runs/pair-trainer-v1/with_key.py` (sha256 49a419ac…; prints only a boolean, stores nothing). The user
authorized loading `FASTINO_API_KEY` from `.env` for GLiDE routing in this session ("I give permission
for you to load .env to obtain the fastino API key"). The script was written after the launch
authorization file and is bound by neither it nor the code QA receipt; the GPU child environment
filter (names containing KEY/TOKEN/SECRET/PASSWORD/CREDENTIAL) is verified by code review and tests,
but the child's actual environment names were not recorded. Route metadata has `usage_valid=false`
and `cost_verified=false` (provider-reported).

**Windows.** Thirteen short windows are not warranted: each window costs about 143 s of
load/verification plus an approval. The preferred design is one window per arm (3 launches)
with the resumable trainer making interruption safe: a window cap of about 1.3 × the estimate
(d ≤ 3.6 h, c and b ≤ 2.7 h). That requires a **separately reviewed window watchdog** with a
post-load cap far above the current 600 s, which this task did not change or request. If that
is not approved, the fallback is windows within the existing reviewed limits, which fit only a
handful of updates per window and are impractical for 100 updates. Each window needs its own
host approval, the 11,100 MiB / 3 s / headroom rules, lock and telemetry, and an artifact QA
before the next; the scratch verification updates count for nothing toward pilot progress.

**Training-stability signal (disclosed for the approval decision).** The scratch run shows a
fit-only objective jump between its two updates: total 2.52 -> 24.73 (point 1.26 -> 12.59,
uncertainty 1.26 -> 12.13), with pre-clip gradient norms 152.6 / 17.7 -> 299.4 / 272.6 (mean-shared /
variance groups, clipping at 1.0). The preflight's 32-step updates showed no such second-update
data. The two losses were measured on DIFFERENT origin sets (update 1 and update 2 batches), so
this does not show that the optimizer step caused the increase; batch composition is an untested
alternative. A CPU audit (QA_PAIR_DIAGNOSTIC_CODE.md) found no arithmetic defect and noted that
Adam's first step moves each element by about lr x sign(g) regardless of gradient size, so clipping
cannot bound it: a candidate mechanism to test, not an established cause. This is a fit-only
training objective on one seed, not an evaluation. It does not change the preserved
rates, which this task may not alter, but a pilot run on these settings may diverge or waste its
budget. Any change to learning rates, warm-up or clipping needs its own review and approval. The
same-example A/B diagnostic built for this question (rates A and 0.1x B, two 256-set updates each,
before/after on identical origins) was approved and launched once on 2026-10-26 but **did not
run** (see below); the question remains open.

**Host integrity event (2026-10-26).** The diagnostic launch stopped in 30 s, before any CUDA work,
because the full Phi-4 weight check rejected `model-00003-of-00006.safetensors` (the launcher did not
record its computed hash or which condition failed). A read-only investigation (overseer commands,
not the launcher) recorded: size and minute-precision mtime (Oct 11) unchanged; three buffered
(page-cache) reads by two tools (Python, `sha256sum` twice) gave 3088b1d5…, all from the same cached
pages; the manifest/official LFS hash is 19537df7…; one `dd iflag=direct` read at 15:06:54Z gave
19537df7… (15.3 s, SSD speed); after `dd iflag=nocache count=0` on that file the buffered read gave
19537df7…. This supports a **cached-versus-direct read inconsistency for that shard at that time**.
It does not establish the cause (RAM, SATA/SSD I/O at cache fill, controller, kernel), does not show
the disk is healthy in general (only this shard, once; shards 1/3/6 had earlier hash problems never
checked directly), and no inode/device/stat-after, byte count, cache residency or writer check was
recorded. Independent review: [QA_SHARD_READ_DISCREPANCY.md](QA_SHARD_READ_DISCREPANCY.md)
(PASS_WITH_CONDITIONS, router-approved). Nothing was repaired or re-downloaded. Earlier results are
not shown to be corrupt, but launch-time hashes do not certify later computations either; no claim of
corruption or of certification is made. The authorized launch is consumed; a re-launch needs a new
decision after the integrity steps in STATUS.

**Remaining uncertainty.** Frozen and independent batch-256 times are extrapolated; only the
LoRA arm was run at 256. Full-dev evaluation time is extrapolated from a 256-origin slice. One
seed, two correlated coins, no survivorship-free universe; no twelve-asset claim. Sampled
memory can miss brief spikes. Confounds as listed in the arms section remain.

## Preconditions and QA conditions
1. Full verification: done by the overseer, and its receipt is bound.
2. Registry/ID equality and duplicate-origin rejection: implemented and tested.
3. Shared `eligible_origins` and the exclusion counts: above and in `label_selection`.
4. The canonical index lives at `docs/MULTIASSET_ARTIFACT_INDEX.json`. Tests resolve it
   relative to the repository and check `APPROVED_INDEX_SHA256`.
5. Zero-filled unavailable slots: unchanged. They are masked by `input_available`.
6. The real-store test now asserts the reported eligibility numbers.
7. Pooled normalization: disclosed above.

## Sequencing (each step needs its own approval)
1. Code QA of this scope — done.
2. The profiling preflight (effective batch 32), once — done; artifact QA pending/recorded separately.
3. Reviewed resumable pair trainer and bounded batch-256 resume plus 256-origin dev-throughput verification — executed once; artifact QA PASS_WITH_CONDITIONS (conditions closed in this text; the earlier 128-origin dev-slice plan is superseded by the authorized 256-origin measurement). A reviewed window watchdog for long windows — pending.
4. Decision on the stability signal above (diagnostic or accept), then the three pilot arms in the order
   c, b, d under identical declared budgets. LoRA is not conditional on another arm beating zero-return.
   If time or funding later restricts the arms, that needs a concrete decision, and any conditional
   design is labelled exploratory.
5. Stop.

GPU work goes only through systems, `gpu_job.py` and the shared `.gpu.lock`. Independent QA
of the code and of the results comes before any claim.

## Larger sets (separate path, not implemented)
N4 was declined by admission (13,065 MiB projected against 11,100). N8 and N12 are untested.
This proposal makes no claim about twelve-asset feasibility.

## C-rate short run (prepared and reviewed 2026-11-01; NOT authorized to run)
Fresh-start, 12-update joint rank-8 Q/K-LoRA run at v3 branch-C rates (3e-6 / 3e-6 / 1.0000000000000002e-06), dev evaluation
at updates 0, 4, 8, 12 against the CPU zero-return comparator (0.33730761623193123 pooled dev point loss), checkpoints at each,
one window capped at 2,400 s post-load / 3,000 s overall. Plan: [PAIR_C_RUN_PLAN.md](PAIR_C_RUN_PLAN.md); record corrections:
[PAIR_RECORD_CORRECTIONS_2026-11-01.md](PAIR_RECORD_CORRECTIONS_2026-11-01.md); QA [QA_PAIR_C_RUN.md](QA_PAIR_C_RUN.md) (PASS_WITH_CONDITIONS, closed),
[QA_PAIR_C_RUN_R2.md](QA_PAIR_C_RUN_R2.md) (PASS). C is a stability candidate, not a proven best rate; this does not decide the
three-arm pilot above, which still needs its own window watchdog review and authorization.

**Result (2026-11-01):** the C-rate run executed once and completed 12 updates; dev point loss 0.9585 -> 0.6335 vs zero-return 0.3373. See STATUS and [QA_PAIR_C_RUN_ARTIFACTS.md](QA_PAIR_C_RUN_ARTIFACTS.md). Stability evidence only, no skill claim.
