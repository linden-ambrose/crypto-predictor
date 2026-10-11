# Independent learned-model and Phi-4 QA

QA owns only the new learned/Phi tests, `tests/verify_learned.py`, and this
report. Model, training, evaluation and probe implementations were written
by other workers. All QA commands ran in `.worktrees/learned-qa`, on CPU
with one numerical-library thread. No GPU workload was launched by QA.

## Tests and small-model artifact review

The full CPU suite passed: 50 tests in 2.64 seconds, including 16 new gates.
The new learned tests verify exact pinball/width penalties and masked NaN
arithmetic; identical 10857 parameter counts across variants; independent
attention excludes peer values while joint attention passes peer gradients;
missing sentinel and unavailable-peer invariance; all-unavailable finite
zero outputs; identity-aware asset permutation; encoder gradients,
interval ordering and checkpoint parity.

Equal parameter counts are nominal, not equal effective capacity. Under the
independent one-key mask, attention softmax is always one and query/key
projections cannot affect predictions; joint attention activates them. This
caveat is correctly disclosed in MODEL_LEARNED.md and LEARNED_RESULTS.md.
Preserved ridge baselines also use a later fit cutoff than the learned models;
the primary matched-variant comparison avoids that training-window mismatch.

Training fixtures check strict label-availability/endpoint maturation in
fit, development, calibration and validation folds, including availability
exactly at a cutoff; train-only preprocessing/RMS scales; no holdout data
in prepared inputs; and identical optimizer weights, development histories
and selected epochs after poisoning calibration and validation inputs.
Two bounded CPU epochs test the actual selection implementation, rather
than only inspecting its code. Statistical fixtures independently verify
original-unit score arithmetic and calendar gaps/shared paired block draws.

All six actual GPU-fit artifacts passed independent review: complete
model/optimizer/RNG/preprocessing/scales/calibration checkpoints, identical
training-only means/std/scales, selected epoch reconstructed from chronological
July-September 2024 development loss, nonzero encoder gradient metadata,
and CPU-reloaded predictions matching saved GPU raw forecasts at 1e-6 absolute
tolerance for 32 validation origins per fit. Recorded model/training source
hashes match final sources. No July-December2025 rows are scored.

Saved evaluation metrics were independently reproduced for all 12 learned
seed/variant/raw-calibrated groups and all 3 unchanged baseline groups.
The initial pairwise event intersection has 25674 events; requiring both
assets and all 3 horizons leaves 4176 complete origins/25056 events, with 618
tail events excluded per group. Per-asset/horizon MAE, three pinballs,
quantile loss, interval score, coverage and width match at relative tolerance
1e-10. Baseline and learned targets agree on the exact common events.

The normalized primary statistic uses the fixed, identical matured-fit RMS
scales. Its independently reconstructed 336h moving-block bootstrap uses 1000
shared UTC draws, seed 2026, preserves paired asset/horizon/model dependence,
and matches the saved result:estimate -0.0004615757746,
95% CI[-0.001503417858,+0.001099167497]. The prespecified value criterion
fails. Original-unit sensitivity estimate is -0.00004062226778. Roughly 12.43
two-week blocks limit inference. No predictive-value or profitability claim
or model promotion follows. Weighting clarification was recorded before
the first numerical evaluation inspection; original-unit CIs remain sensitivity.

Reproduce from main after integration:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python tests/verify_learned.py --runs runs/learned-attention --baseline runs/coinbase-pilot-final --cache data/coinbase-pilot --evaluation runs/learned-evaluation-normalized/evaluation.json
```

## Phi-4 wrapper and actual feasibility boundary

Four fake-causal-backbone tests pass:all numerical context precedes appended
asset queries, every numerical cell fits the token budget, cache is disabled,
queries access both assets' context, missing values are ignored, frozen
backbone weights stay unchanged, and numerical encoder gradients/updates
remain connected through frozen layers. These fixtures prove wrapper
semantics only; they do not prove actual 14B compatibility or memory feasibility.

Static review of the systems-authored actual probe confirms the intended
hidden-state Phi3Model architecture, pinned official Microsoft Phi-4 revision,
NF4 double-quantization/BF16, no vocabulary logits, frozen backbone with
trainable encoder/head, canonical GPU lock, full first+three optimizer steps,
complete frozen parameter fingerprints and checkpoint reload parity.
Subsequent 32/64-token probes require measured 1.5 GiB free headroom.
The author added prelaunch official download-manifest/revision/shard checks
and checkpoint token-configuration/step metadata after QA review.

## Actual Phi-4 outcome: A, bounded encoder/head feasibility

Independent physical-file SHA256 verification passed for all eight files at
official revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`. All six shard
hashes match official LFS identities. The unique eight-file manifest records
29,319,064,158 total bytes, including 29,319,042,992 shard bytes. The index
maps 243 tensors and records 29,319,014,400 payload bytes; small shard-header
overhead accounts for the difference. No duplicate checkpoint was required.

Actual systems-launched `runs/phi4-nf4-feasibility/manifest.json` passed
independent read-only review. Source hashes match final probe and wrappers;
the recorded lock is the canonical main `.gpu.lock`. Loaded configuration
is the pinned official Phi-4 architecture: hidden 5120, 40 layers, 40 heads,
10 KV heads, intermediate 17920, with actual bare `Phi3Model` hidden states.
All 160 observed quantized modules are CUDA uint8 NF4 with nested/double
quantization and BF16 compute. The logical bare-backbone parameter count is
14,145,704,960; it excludes the unused vocabulary-logit head rather than
substituting a smaller transformer. KV cache, LoRA and vocabulary logits
remain disabled. Synthetic inputs establish numerical feasibility only.

All twelve actual GPU optimizer steps passed: first plus three subsequent
steps at each 16/32/64 numerical-context-token configuration, followed by two
asset queries. Every step records finite loss, positive encoder/head gradient
norms and weight-update norms, whole-device memory, host memory and timing.
The full frozen-parameter fingerprints before and after are identical.
Escalation to 32 and 64 tokens respected the measured 1.5 GiB free-memory gate.

| Numerical context | Peak allocated GiB | Peak reserved GiB | Free before GiB |
|---|---:|---:|---:|
| 16 | 8.028 | 8.738 | 2.414 |
| 32 | 8.142 | 8.762 | 2.304 |
| 64 | 8.367 | 8.762 | 2.281 |

Loading took 83.82 seconds; load peak allocated/reserved was approximately
8.197/8.647 GiB. Host peak RSS was 5.641 GiB. The final whole-device query
reported 9431 MiB used and 2336 MiB free, including non-project desktop use.
The first 16-token step took 1.684 seconds; subsequent steps ranged roughly
0.218–0.320 seconds. These measurements do not establish full training,
larger batch/context, adaptation or offload throughput.

The CPU-read custom checkpoint contains exactly the seven expected trainable
tensors (501,769 parameters), Adam state for all seven, CPU/CUDA RNG state,
revision/quantization configuration, all twelve completed steps, token budget,
assets/horizons/quantiles/scales and the exact numerical feasibility fixture.
No backbone tensors are copied into the custom checkpoint. The reviewed
actual probe intentionally perturbs custom weights, reloads the saved state,
and records zero maximum prediction error at the required 1e-4 tolerance
for the 16-token parity configuration. QA inspected this actual evidence and
checkpoint on CPU; it did not launch or independently reload the 14B model
on GPU. Outcome A is supported for these measured configurations; no outcome
B offload requirement or outcome C failure was observed.

Package metadata independently matches actual evidence: PyTorch 2.7.1+cu128,
Transformers 4.51.3, bitsandbytes 0.50.2 and Accelerate 1.6.0 in the separate
backbone environment. All 15 original CPU and all 26 GPU environment pins
remain unchanged after backbone setup and the actual job.

No forecasting-performance claim follows from this probe. Final holdout
remains unscored, and the small-model promotion criterion still fails.
