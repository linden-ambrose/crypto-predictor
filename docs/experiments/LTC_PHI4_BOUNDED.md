# Approved one-pass Litecoin Phi-4 schedule

The user approved `PHI4_NEXT_RUN.md` subject to launch checks, 2026-10-13.
This records that authorization without rewriting the earlier proposal or QA.

Fixed settings: seed7, microbatch2, effective256 (128 accumulation microsteps),
13,119 eligible fit origins once, maximum52 optimizer updates; last63 origins
use32 microsteps and actual valid-target normalization. Use the existing frozen
official Phi-4 NF4/BF16, four-token representation, float32 accuracy-first
mean/variance objective, floor1e-4/weight1 and Adam.001/decay.0001.

Development: full existing development partition at13/26/39/52 updates; update52
is also the end-of-pass event. Existing point-loss selection/minimumdelta.0001/
patience3. No calibration/validation selection. Save latest after every completed
update and best only after an improved completed development event.

Training/development cap2100seconds, including optional first-update CUDA resume
parity work; overall3300seconds includes loading, preparation, checkpointing,
calibration, validation, fingerprints, metrics and required evidence. Preserve
latest/best at timeout; no automatic extension/restart. Score only a completed
development-selected checkpoint if sufficient overall time remains. Partial
evaluation is incomplete evidence, not a successful validation result.

Preflight: measured train+fourdev estimate1753.392seconds fits2100 with346.608s
margin. Measured unclassified per-row overhead extrapolation adds about27.2s;
an optional two-shadow-update CUDA resume check is estimated~51s. Combined
estimate still fits with~268s margin. These are short-profile estimates, not
guarantees. Recheck measured device headroom before actual training.

Reviewed engine `_micro` multiplies each valid-cell mean by micro-valid-count /
full-update-valid-count; the full-update denominator comes from the actual
window, including the63-origin final batch. No nominal256 denominator applies.
Checkpoint selection uses development point loss exclusively. Independent
review must confirm the fixed entrypoint, total-cap coverage and scoring gates
before launch; existing loss/data/engine/profiling reviews remain reused.

If feasible, compare continuous and checkpoint-restored CUDA next-update state
at the first saved update, using the same frozen backbone and CPU snapshots to
restore original model/Adam/RNG. Shadow work is separately counted, does not
advance published training, and consumes the2100/3300 caps. Otherwise report
GPU resume untested. CPU resume checks alone do not prove CUDA equivalence.

Calibration fitting uses Q4 2024 only, followed by evaluation on the same4,176
eligible H1 2025 validation origins and existing baselines/small-model artifacts.
H2 2025 is unscored. Report raw/calibrated metrics separately, actual progress,
timings, memory, provenance and preliminary limitations. This one-pass budget
differs from the historical CPU run's seven epochs; preserve that distinction.

Current user additionally authorized a NEW task-scoped actualSTANDARD
gpt-6.1-sol/medium developer-admission/code/results review exception for this
exact fixed entrypoint and its artifacts. Signed existing-router records must
preserve actual identities, hashes and that exception; globalfloors unchanged.
Systems alone launches through the canonical shared GPUlock and specific
supported host approval. Standing ordinary GLiDE consent remains bounded by
the existing guards, caching and truthful accounting.
