# Prespecified bounded experiments

## Small-model comparison
Hypothesis: contemporaneously available cross-asset numerical context reduces
held-out development/validation quantile loss versus independent processing.
Existing Coinbase immutable data and baseline predictions stay unchanged.
Training fit: Jan2023-Jun2024, labels available strictly before Jul1 2024.
Early-stop development: Jul-Sep2024, labels available before Oct1.
Calibration only: Oct-Dec2024, labels available before Jan1 2025.
Validation scoring only: Jan-Jun2025, labels available before Jul1.
Final Jul-Dec2025 never fitted, calibrated, selected or scored.
Matched variants: same encoder32, 4-head one attention block, FFN64, asset identity
and missingness, ordered .1/.5/.9 heads. A diagonal attention, B cross-asset.
Equal parameter counts and optimization: Adam lr0.001, weight_decay0.0001,
batch256, epochs<=12, patience3 on chronological dev normalized pinball loss,
minimum improvement0.0001. No dropout or tuning. RMS horizon scales and input
imputation/standardization fit only matured training labels. Seed7 correctness
preflight then prespecified seeds7/19/31 per variant; reuse valid seed7 run.
Budget: six fits, <=15min GPU total, no search. Record failures/time/peak VRAM,
checkpoint RNG/optimizer/preprocessing/scales, prediction parity tolerance1e-6.
Raw plus calibration-only residual quantile-adjusted intervals, ordered bounds.
Compare matched validation rows with frozen prior zero/vol/ridge artifacts.
Metrics by asset/horizon: MAE, three pinballs, mean quantile loss, proper80%
interval score, coverage, width. Paired336h moving-block bootstrap1000 draws
seed2026 preserves cross-asset dependence; primary mean-over-seeds joint minus
independent raw quantile loss. Weekly validation has ~13 effective blocks,
CIs descriptive and limited. Measurable value requires consistent three-seed
improvement and negative95% block CI for primary score; no profitability claim
or final-test claim. Independent causality/gradient/maturity/checkpoint QA gates.

## Phi-4 compatibility and memory
Chosen backbone MUST remain Microsoft Phi-4 14B. Inspect existing Ollama
phi4:14b digest/GGUF/architecture/context/residency without deleting files.
Research primary Microsoft/Transformers/bitsandbytes docs and pin official
checkpoint revision. No text-prompt/HTTP inference replacement. Assess whether
GGUF preserves practical training input gradients; no full dequantization.
Account official required shards (~28GB BF16 expected, measure exact), disk,
RAM and formats before any download; one shared weights cache, no duplicates.
Preserve .venv/.venv-gpu, use separate .venv-backbone. GPU jobs systems-only
through canonical .gpu.lock and approved host launcher. Unload Ollama resident
model if necessary (authorized), preserve its files. No driver diagnosis/changes.
Frozen actual Phi-4 hidden-state transformer, NF4 4bit+double quantization,
BF16 compute where officially supported; train encoder+heads only, no LoRA.
Disable KV cache/logits; preserve encoder autograd through frozen layers.
Batch1,16 numerical context tokens +2 asset queries appended after context;
nonreentrant checkpointing if needed. First+3 subsequent full optimizer steps,
encoder/head finite nonzero gradients+updates, frozen weight fingerprints,
load/peak allocated/reserved/whole-device/RAM/timing, checkpoint parity1e-4.
Escalate32 then64 tokens ONLY if >=1.5GiB free measured headroom after16;
stop at OOM or unsafe memory. Budget<=3 configurations, no broad sweeps/training.
Outcome A measured encoder/head feasibility; B offload needed (cost unmeasured
unless probed); C attempted configuration OOM/unsupported. No inference-only
feasibility claim. Independent actual model/quantization/mask/provenance audit.

### Primary weighting clarification
After the six fits, before numerical validation/bootstrap results were reviewed,
the overseer clarified ambiguous "raw quantile loss" terminology: raw means
uncalibrated intervals. The primary loss averages pinball at .1/.5/.9 divided
by the identical training-only RMS for each horizon, then equal-weight seeds,
assets and horizons on complete common origins. Original-unit pooled and all
per-asset/horizon comparisons remain descriptive sensitivity results. An initial
original-unit evaluator had launched but its numerical output was not inspected
before this clarification. This is a disclosed clarification, not a claim of
fully preregistered weighting. No choice between weightings based on outcomes.
