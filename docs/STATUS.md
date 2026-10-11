# Status

Current milestone complete: the six-run small-model comparison passed
correctness QA but failed its statistical promotion gate. The selected
Microsoft Phi-4 14B passed actual frozen-backbone encoder/head training
feasibility and independent review at 16/32/64 context tokens. No GPU jobs or
downloaders remain running. Final 2025H2 is unscored. Updated 2026-10-11.

The sections below through “Remaining blockers and next bounded milestone”
record the completed milestone B at ab4849c. Its unspecified-backbone blocker
is superseded by the current Phi-4 selection described at the end.

## Completed milestones

Milestone A: synthetic runnable CPU pipeline at `60c7bbe`, 16 independent
checks and twelve-step smoke; no predictive claims. Earlier detailed status
and worker assignments remain in that revision.

Milestone B: bounded real Coinbase hourly pilot plus read-only GPU diagnosis
and tiny CUDA readiness probe. Shared real interfaces were committed before
implementation in `2ac45f6`. Four existing completed worker threads were reused,
with at most four active subagents excluding overseer; no replacement threads
were spawned. Each operated in an isolated worktree with exclusive ownership.

| Role | Worktree / branch | Owned files | State |
|---|---|---|---|
| Data/features | .worktrees/pilot-data / pilot-data | coinbase.py, real_features.py, DATA_PILOT.md | REVIEWED, INTEGRATED |
| Baselines/statistics | .worktrees/pilot-baselines / pilot-baselines | real_baselines.py, BASELINES_PILOT.md | REVIEWED, INTEGRATED |
| Training/systems | .worktrees/pilot-gpu / pilot-gpu | scripts/gpu_diagnose.py, scripts/gpu_probe.py, GPU_DIAGNOSIS.md | REVIEWED, INTEGRATED |
| Independent QA | .worktrees/pilot-qa / pilot-qa | tests/test_real*.py, verify_real_metrics.py, QA_PILOT.md | independent review, INTEGRATED |
| Overseer | main / master | pilot_contracts.py, pilot.py, requirements-gpu.txt, integration/docs/status | complete |

Budgets:220 full HTTP pages plus two historical sample pages, <=1 request/s;
one CPU thread per worker, <2 GiB worker RAM; one tiny exclusive GPU step.
No large datasets/model weights, broad tuning, full training, trading orders,
portfolio decision model, system driver/CUDA/module/global-package changes.
No jobs are running. Worktrees retained for audit. Main CPU `.venv` preserved;
separate `.venv-gpu` is ignored. All worktrees resolve main `.gpu.lock` through
the Git common directory; GPU tensor/training operations ran only by systems.

## Real data and validation

Public Coinbase Exchange BTC-USD and ETH-USD hourly candle opens:
2023-01-01 UTC inclusive through 2026-01-01 exclusive. The deliberately chosen
two-asset engineering pilot is not a survivorship-free universe. Each has
26,296 observed / 26,304 expected candles, eight missing. Both lack opens
2023-03-04 18:00–20:00 and 2025-10-25 16:00–20:00 UTC; cause unknown.
Missing bars remain NaN, never forward-filled.220 immutable raw pages retain
exact bytes, URL/bounds, request/receipt times, HTTP status/headers and SHA256.

Dataset digest:
`40ac82549ca10016347472311f3376b979a7db92d86ff8adfeaa154b251689c6`.
Shared cache: `data/coinbase-pilot`. All responses rehashed on load/reuse.
Sample HTTP200 responses each returned 25 descending rows; trimming inclusive
end produced24 exact hourly buckets. Official semantics/rate guidance links
and measured build runtime/RSS are in DATA_PILOT.md.

Real contracts use UTC seconds: completed close=open+3600, assumed availability
close + 60 seconds. Historical publication delays/revisions are unknown; this is
an explicit assumption. Exact close-to-close3/24/168h target endpoints only.
Features preserve ordered multiscale buckets, ranges/volatility/volume, coverage,
history and missingness; no cross-gap returns or invented candles.

2023–2024 is training: fixed ridge fits before 2024-10-01, interval residuals
calibrate October–December 2024. Training-only imputation/scaling. Every label
must be available strictly before its fold cutoff; no refit after calibration.
January–June 2025 is validation, purged at July 1. Final July–December 2025 is
reserved: no fitting, calibration, selection, early stopping or scoring.
Configuration count 1; ridge alpha 10, nominal 80% intervals; no tuning.

Pooled validation results in original log-return units:

| Horizon | n per model | Zero MAE | Ridge MAE | Vol coverage / width | Ridge coverage / width |
|---|---:|---:|---:|---:|---:|
|3h|8682|0.00784516|0.00782680|0.80569 /0.02638134|0.79314 /0.02239457|
|24h|8640|0.02347813|0.02360337|0.77002 /0.07469097|0.79329 /0.07099518|
|168h|8352|0.05768394|0.06060096|0.77347 /0.19982047|0.75826 /0.18322905|

Volatility baseline has zero-return point center. Ridge pooled MAE is 0.23%
lower at 3h,0.53% higher at 24h,5.06% higher at 168h. These descriptive results
show no established forecasting skill or justification for promotion. Hourly
labels/horizons overlap; no independent-observation inference or net-of-cost
trading assessment. See PILOT_RESULTS.md for per-asset and interval-score results.

## Exact GPU diagnosis and readiness

Sandbox `nvidia-smi`: exit 9, empty stderr, exact stdout:

```text
NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. Make sure that the latest NVIDIA driver is installed and running.
```

Approved host execution: exit 0, device nodes visible, RTX 5070, driver 595.91.07,
compute capability 12.0. Query-time total 12,227 MiB / free 11,243 MiB; free VRAM varies.
Sandbox has no `/dev/nvidia*` nodes. This demonstrates sandbox visibility limits,
not host driver failure. `nvidia-smi` CUDA 13.2 is driver maximum, not installed
toolkit. Old 580 package entries are residual config-files; 595 is installed.
The separate fact: original `.venv` is torch 2.6.0+cpu/no CUDA build.

Current official NVIDIA/PyTorch guidance was checked before installing a known
supported historical torch 2.7.1+cu128 runtime into `.venv-gpu`; 26 exact packages
are pinned in requirements-gpu.txt. Current new-deployment guidance favors
cu130+, documented in GPU_DIAGNOSIS.md. CPU 15 pins unchanged, independently
verified after the GPU step; no global packages or drivers changed.

Actual approved-host GPU probe under inherited canonical `.gpu.lock` passed:
CUDA matrix multiply checksum 510720; full small-local float32 forward/backward/
first Adam step 4.423s, finite loss 1.56099, encoder gradient norm 0.421831,
encoder updated, frozen weights unchanged, ordered finite intervals. Compiled
sm120 present; BF16 support queried but no BF16 workload tested. Peak allocated
17065472B /reserved23068672B; whole-device after-query 777 MiB used,10990MiB free.
This establishes only tiny float32 workload readiness. No external backbone,
large-model memory feasibility, adapters, quantization or mixed precision claim.
Evidence: `runs/gpu-diagnosis/{sandbox,host,probe,cpu-env-unchanged}.json`;
source hashes identify exact executed probe/model even though worker Git was dirty.

## Checks and failures

- Main integrated suite: 34 tests passed, latest 3.61s.18 real-pilot tests plus
  inherited 16 gates. Future-feature invariance, exact labels/missingness,
  preprocessing/calibration, label maturity, schemas/hashes and holdout poison
  invariance passed.
- Independent audit: 220 actual pages/raw+sidecar hashes/provenance/missing counts.
- Independent reproduction: 77,022 saved validation forecasts, all original-unit
  metrics and matched events; every target checked against exact raw closes,
  each dataset ID/digest and forecast/label timeline checked. Documented direct
  verifier command passed.
- CPU pilot ran successfully and persisted full config/splits/fit state/metrics.
- GPU tensor and complete Adam step passed; independent evidence/source-hash
  review and original CPU pins audit passed. Only systems launched GPU workload.
- API sandbox DNS initially failed; approved host fetch succeeded/resumed.
- First QA cached fixture omitted new schema/statistics fields; corrected fixture,
  added tamper gates, and suite passed. No weakened implementation validation.
- Standalone verifier initially could not import project from tests path;
  changed to independent UTC constants; documented direct command passed.
- QA initially inspected stale probe snapshot; refreshed snapshot matches saved
  executed source SHA256. No post-probe implementation change was required.

## Artifacts and reproduction

Ignored artifacts: raw cache; `runs/coinbase-pilot-reviewed/` and final
committed-source `runs/coinbase-pilot-final/` contain manifest.json,
predictions.jsonl and state.json. Run manifest includes source/Git/environment,
config/data digest/provenance, exact fold boundaries/counts, runtime, metrics.
State includes preprocessing, coefficients, calibration and latest matured labels.
Main CPU environment remains default. Use fresh output directories:

```bash
bash scripts/setup_env.sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m crypto_predictor.pilot sample
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m crypto_predictor.pilot fetch
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m crypto_predictor.pilot evaluate --output runs/coinbase-pilot-reproduce
.venv/bin/python tests/verify_real_metrics.py runs/coinbase-pilot-reproduce --cache data/coinbase-pilot
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q
```

Systems-only GPU probe (normal terminal/approved host; sandbox cannot see GPU):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-gpu/bin/python scripts/gpu_job.py -- .venv-gpu/bin/python scripts/gpu_probe.py --output runs/gpu-probe-reproduce.json
```

See GPU_DIAGNOSIS.md and requirements-gpu.txt for separate local environment
installation and official compatibility sources. Attached GPU jobs must retain
lock FD; daemonized/escaped jobs are unsupported.

## Remaining blockers and next bounded milestone

No correctness blocker remains for this engineering pilot or tiny GPU workload.
Historical publication times/revisions remain unobserved; 60s is assumed, so this
is not a verified executable historical backtest. Two selected surviving assets
and one descriptive validation period cannot establish general profitability.
Final 2025H2 remains untouched by all forecasting scores and model selection.

Next input required for pretrained work: exact repository/checkpoint identifier,
revision and precision/checkpoint format (8 GB is a weight footprint, not 8B
parameters). Then systems runs one measured max-input forward/backward/optimizer
memory probe under the shared lock with encoder gradients and headroom checked.
No pretrained download or substitution occurs until that identifier is supplied.
Keep any next small-model comparison fixed/bounded and on development data;
no broad tuning or portfolio decision model in this milestone.

## Milestones C/D: learned comparison and selected Phi-4

The overseer committed shared interfaces and the bounded specification at
`ca87a78` before implementation/training. Four completed worker threads were
reused, with at most four active workers, exclusive ownership and isolated
worktrees. No replacement threads were spawned.

| Worker | Worktree | Exclusive ownership | Current state |
|---|---|---|---|
| Model | .worktrees/learned-model | learned_model.py, phi4_model.py, MODEL_LEARNED.md | completed, integrated |
| Systems | .worktrees/learned-systems | learned_train.py, backbone setup/download/probe scripts, TRAINING_LEARNED.md, PHI4_PROBE.md | completed, independently reviewed, integrated |
| Statistics/compatibility | .worktrees/learned-stats | learned_eval.py, PHI4_COMPATIBILITY.md, LEARNED_RESULTS.md | completed, independently reviewed |
| Independent QA | .worktrees/learned-qa | learned/Phi tests, verify_learned.py, QA_LEARNED_PHI4.md | small-model and actual Phi audits complete, integrated |
| Overseer | main | experiment_contracts.py, specification, architecture/status/README, integration | integration complete |

All GPU work uses the existing main `.gpu.lock` through the approved host
launcher. Systems alone launches GPU jobs. No drivers, global packages, system
CUDA or kernel modules were changed. Existing .venv and .venv-gpu are preserved.

### Completed and independently verified small-model comparison

Six fixed GPU fits: independent/joint variants, seeds 7/19/31, 10,857 parameters
each. Fit before July2024; early stopping on July–September2024; calibration
October–December2024; validation January–June2025. Labels must mature strictly
before every split cutoff. No tuning or final-holdout scores. Six fits took
19.55 seconds combined; peak allocated <=35,405,312 bytes, reserved 44,040,192.

The integrated CPU suite passed 50 tests in 4.29 seconds. Independent QA and
the overseer's rerun verified six actual checkpoints, source/input hashes,
train-only preprocessing/RMS, development-only epoch choice, strict maturation,
future-input invariance, finite gradients, and CPU/GPU prediction parity at
absolute tolerance 1e-6. All saved raw/calibrated metrics and the paired UTC
bootstrap were independently reproduced.

Common comparison: 4,176 hourly origins / 25,056 asset-horizon events, with 618
tail events excluded per group. Primary normalized uncalibrated joint-minus-
independent loss is -0.0004615758; paired336h 95% interval
[-0.001503418, +0.001099167]. All seeds favor joint attention, but the uncertainty
criterion fails: measurable added value has not been established. No promotion.
Only about 12.43 two-week blocks limit inference, especially weekly targets.
The primary weighting clarification occurred after fits, before numerical
evaluation inspection, and is disclosed in the specification/results.

Raw/calibrated scores by asset/horizon and matched zero/volatility/ridge results
are in docs/LEARNED_RESULTS.md. Preserved ridge fits through September2024, while
learned models fit through June2024 to reserve development; this limits the ridge
architecture comparison. The learned variants have identical fit windows.
These are validation results, not final-test evidence or trading profits.

Artifacts: runs/learned-attention/<variant>-seed<seed> contains manifest.json,
predictions.jsonl and checkpoint.pt (optimizer/RNG/preprocessing/scales/
calibration included). Reviewed evaluation: runs/learned-evaluation-normalized/
evaluation.json; overseer reproduced it in runs/learned-evaluation-overseer/.
Original data and baseline forecasts in runs/coinbase-pilot-final are unchanged.

### Selected Phi-4: outcome A, independently reviewed

Backbone: microsoft/phi-4, revision
`2db69c1c3e91a05d2c64a3185acfbaf36f744e25`. Six BF16 safetensors shards total
29,319,042,992 bytes, plus config/index. Download requires one shared weights/phi4
directory; size and official LFS SHA checks precede loading. About 823 GB disk
was free and 26.17 GB RAM available before download. Full dense BF16/FP32
dequantization (29.32/58.64 GB before transients) was excluded.

Existing Ollama phi4:14b is preserved: 14,659,507,200 parameters, Q4_K_M,
9,053,114,464-byte GGUF, hidden5120, 40 layers, context16384. It was not resident,
so no unload was needed. Exact digest/provenance limitations and primary sources
are in docs/PHI4_COMPATIBILITY.md. GGUF/Ollama inference cannot replace the
required differentiable numerical-input training path. No smaller substitution.

Separate .venv-backbone imports torch2.7.1+cu128, Transformers4.51.3,
bitsandbytes0.50.2, accelerate1.6.0 and safetensors0.5.3 successfully. It references
unchanged .venv-gpu sitepackages using a local .pth, avoiding another CUDA runtime
download. New dependencies are locally installed with exact setup-script pins.
The task's redundant stalled runtime installer was stopped.

Direct HTTP resumes existing shards1–3; official HFHub/Xet fetches shards4–6
with four range GETs and disabled chunk cache. Partial filenames are disjoint;
no duplicate checkpoint cache. Both download workers completed successfully;
the eight-file manifest is complete (29,319,064,158 bytes including config/index).
Systems ran the actual approved host job through the shared lock, session92283,
exit0, output runs/phi4-nf4-feasibility. QA independently hashed all eight files.
Actual frozen NF4/BF16 Phi-4 passed four complete optimizer steps each at
16/32/64 context tokens plus two asset queries, batch 1. All 160 observed quantized
modules matched NF4/double quantization/BF16/CUDA storage. All twelve steps
recorded finite nonzero encoder/head gradients and weight updates. Full frozen
parameter fingerprints matched. The seven-tensor custom checkpoint (501,769
trainable parameters) includes optimizer/RNG, exact synthetic fixture, configuration
and provenance; reload prediction error 0.0 at tolerance 1e-4.

Load 83.82 s: peak allocated 8.20 GiB / reserved 8.65 GiB, process peak RSS 5.64 GiB.
Training-step allocated peaks16/32/64:8.028/8.142/8.367GiB; reserved
8.738/8.762/8.762GiB. Free before configs 2.414/2.304/2.281 GiB exceeded 1.5 GiB
escalation gate. Whole-device snapshot 9431 MiB used / 2336 MiB free. First full step
1.684 s, subsequent approximately0.22/0.24/0.32s at 16/32/64 contexts. Load and
step durations are measured separately; complete job wall time including
hashing/serialization was not recorded. No OOM, offload, LoRA, gradient
checkpointing or full training. All 15 CPU / all 26 GPU environment pins unchanged.

Independent QA confirmed actual weights/configuration/quantization, source hashes,
gradient path and attention/readout semantics, memory/headroom, frozen fingerprints,
checkpoint completeness and parity. Details: docs/PHI4_PROBE.md and
docs/QA_LEARNED_PHI4.md. Largest tested sequence is 66 tokens; do not extrapolate
to larger batches/context or infer forecasting skill from synthetic feasibility.
No live trading or portfolio decision model was implemented.

### Reproduce

Use fresh run output directories. GPU commands run only by systems in the
approved host context; every worktree resolves the same lock.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-gpu/bin/python scripts/gpu_job.py -- .venv-gpu/bin/python -m crypto_predictor.learned_train --cache data/coinbase-pilot --output runs/learned-attention-new --device cuda
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m crypto_predictor.learned_eval --runs runs/learned-attention --baselines runs/coinbase-pilot-final --output runs/learned-evaluation-reproduce
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python tests/verify_learned.py --runs runs/learned-attention --baseline runs/coinbase-pilot-final --cache data/coinbase-pilot --evaluation runs/learned-evaluation-reproduce/evaluation.json
bash scripts/backbone_setup.sh
.venv/bin/python scripts/phi4_download.py --directory weights/phi4
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-backbone/bin/python scripts/gpu_job.py -- .venv-backbone/bin/python scripts/phi4_probe.py --weights weights/phi4 --output runs/phi4-probe-new
```

### Remaining limits and next bounded milestone

No correctness or hardware-feasibility blocker remains for the measured probe.
The backbone environment depends on retained .venv-gpu/Python3.12 through its
local .pth. GGUF conversion provenance is not proven identical to the pinned
Microsoft checkpoint. Real forecasting value for Phi-4 remains untested;
cross-asset small-model value was not established. Two chosen assets and one
short validation window do not establish general skill or trading profitability.

Next bounded research milestone would prespecify a real-data frozen-Phi-4
comparison using the same causal feature information, training-only scaling,
development/calibration chronology and matched origins. Token construction and
asset-order handling need a fixed specification before training. Preserve
2025H2 for a future frozen selection. Defer portfolio modeling and broad tuning.
No further checkpoint identifier input is required. The exact next command to
reproduce the measured probe is (systems role, approved host, fresh output):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-backbone/bin/python scripts/gpu_job.py -- .venv-backbone/bin/python scripts/phi4_probe.py --weights weights/phi4 --output runs/phi4-probe-reproduce
```
