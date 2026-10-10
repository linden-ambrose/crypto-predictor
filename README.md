# Crypto forecasting research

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
