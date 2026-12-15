# Crypto forecasting research

> Entry points: [AGENTS.md](AGENTS.md) (rules) and [docs/STATUS.md](docs/STATUS.md)
> (current state). The text below is an older project overview: a verified 12-asset
> Coinbase dataset and an experimental asset-set model now exist alongside the LTC work.

Active forecasting proof of concept: **Coinbase Exchange LTC-USD only**, using
Litecoin-only features and targets. See docs/experiments/LTC_ONLY.md and
docs/STATUS.md for coverage gates, chronology and reproduction commands.
BTC/ETH results below are historical engineering artifacts, not Litecoin
evidence. Cross-asset attention and portfolio training are deferred. Microsoft
Phi-4 14B remains the selected frozen experimental backbone.

First milestone: a bounded synthetic CPU pipeline. Synthetic scores validate
plumbing and correctness; they provide no evidence of market predictability.
No live trading is implemented.

## Reproduce

From this repository root:

```bash
bash scripts/setup_env.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m crypto_predictor.smoke --output "runs/smoke-$(date -u +%Y%m%dT%H%M%S)" --steps 12
```

Use a fresh output directory for each run; existing run directories are rejected.

Setup uses a project-local environment with pinned CPU dependencies. It does
not modify drivers or install global packages. Run artifacts, environments,
worktrees, datasets, weights and credentials are excluded from Git.

The fixture has three synthetic assets and 1,200 hourly observations, missing
bars, and delayed information. Features use ordered disjoint 3/24/168 hour
buckets. Labels are exact 3/24/168 elapsed-hour log returns; missing endpoints
are masked. Origins remain grouped across assets and labels are purged before
chronological cutoffs. The final holdout is reserved; smoke metrics use the
validation block. This is an integration check, not a backtest.

The numerical encoder produces one token per asset. A small frozen local
linear backbone mixes each token with mean asset context; gradients flow
through it to the encoder. This is explicitly a bidirectional local model.
The head predicts a median and ordered 80% intervals. A proper interval score
penalizes width and misses, combined with absolute median error and training
only horizon normalization. Coverage must be read together with width.

`SmallForecaster(..., backbone_identifier="small-local")` keeps model identity
explicit. External identifiers are rejected until their numerical input API,
precision, provenance and complete-step memory footprint are measured. An
8 GB weight footprint does not mean eight billion parameters.

GPU execution must be launched only by the training/systems role through the
exclusive launcher. All worktrees resolve the same main-repository lock.
See docs/HARDWARE.md for machine evidence, docs/QA.md for independent checks,
and docs/STATUS.md for assignments, results, blockers and the next milestone.

Each smoke run writes `checkpoint.pt` plus `record/manifest.json` and
`record/predictions.jsonl`. Verify stored metrics independently with:

```bash
.venv/bin/python tests/verify_metrics.py runs/milestone-final/record
```

Resume training, pretrained integration, execution simulation, and market
performance evaluation are outside this first milestone.

## Bounded real-data pilot

Coinbase Exchange BTC-USD and ETH-USD hourly candle opens span 2023-01-01
through 2025-12-31 UTC. These deliberately selected assets form an engineering
pilot, not a survivorship-free universe or profitability study. Raw responses
and request provenance are immutable, shared, hashed, and excluded from Git.
Missing bars and target endpoints remain missing; no prices are forward-filled.

The pilot uses separate UTC-second contracts: candle opens become completed
closes at open+3600. Forecast/label availability assumes close+60 seconds;
historical publication latency is unknown. This is a recorded assumption,
not measured availability. Forecast prices are not executable fill prices.

Training covers 2023–2024: fixed ridge coefficients and preprocessing fit
before October 2024; residual intervals calibrate on October–December 2024.
All labels must mature before their respective cutoff. January–June 2025 is
validation, with equivalent purging before July 1. July–December 2025 remains
reserved and unscored. No early stopping, tuning, refit after calibration,
learned portfolio model, or trading evaluation is included.

From the main repository (network permission needed for an uncached fetch):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m crypto_predictor.pilot sample
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m crypto_predictor.pilot fetch
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m crypto_predictor.pilot evaluate --output runs/coinbase-pilot-reproduce
.venv/bin/python tests/verify_real_metrics.py runs/coinbase-pilot-reproduce --cache data/coinbase-pilot
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q
```

Each output directory must be fresh. Fetched pages are verified and resumed,
never overwritten. Validation artifacts include manifest.json,
predictions.jsonl and state.json with fitted preprocessing/coefficients and
training calibration. Compare coverage and interval width together; overlapping
hourly outcomes do not constitute independent evidence of forecasting skill.
See docs/DATA_PILOT.md, docs/BASELINES_PILOT.md and docs/QA_PILOT.md.

For exact sandbox/host GPU diagnosis, supported local CUDA runtime and the
exclusive readiness-probe command, see docs/GPU_DIAGNOSIS.md. The original CPU
`.venv` remains the default for data and baselines. Only training/systems may
launch GPU jobs, using the shared launcher and project lock.

The exact installed GPU probe environment is pinned in `requirements-gpu.txt`.
For the systems worker, using an existing separate Python 3.12 `.venv-gpu`:

```bash
UV_CACHE_DIR=/tmp/crypto-uv-cache uv pip install --python .venv-gpu/bin/python -r requirements-gpu.txt --index-url https://download.pytorch.org/whl/cu128
```

The pin is a known-supported historical CUDA 12.8 compatibility probe. Current
PyTorch guidance for new Blackwell deployments and model-specific environment
selection are documented in GPU_DIAGNOSIS.md. It does not change the CPU pins.

## Learned attention and Phi-4 milestones

The fixed six-run independent/joint numerical attention comparison is described
in [LEARNED_RESULTS.md](docs/LEARNED_RESULTS.md), with chronology and budgets in
[the experiment specification](docs/experiments/LEARNED_AND_PHI4.md). Cross-asset
attention has not met its paired uncertainty criterion for added value.

Microsoft Phi-4 14B is the selected frozen backbone. Its installed Ollama GGUF
is preserved. A separate official pinned safetensors checkpoint and local
NF4 runtime provide the required numerical-input gradient path; compatibility
and provenance are in [PHI4_COMPATIBILITY.md](docs/PHI4_COMPATIBILITY.md). Actual
probe status and reproduction commands are tracked in docs/STATUS.md.

The actual frozen Phi-4 NF4/BF16 probe passed independent QA at batch 1 and
16/32/64 context tokens plus two queries. Peak training allocation was 8.37 GiB;
all twelve steps updated the encoder/head with unchanged backbone fingerprints
and zero checkpoint reload error. See [PHI4_PROBE.md](docs/PHI4_PROBE.md) for
measured limits and commands. This establishes feasibility, not forecast value.

Development-task routing commands, enforcement limits and rollback are in
[docs/routing/USAGE.md](docs/routing/USAGE.md). Routing is separate from the
forecasting pipeline; live provider connectivity and cost savings are unverified.
