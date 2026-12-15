# Reproduce the 60-day history implementation

Run CPU commands from `/home/linde/Desktop/crypto-predictor` using the existing
project environment. Preserve all previous cache, checkpoint and result paths.

```bash
.venv/bin/python -m crypto_predictor.coinbase_highres --cache-dir data/coinbase-ltc-5m fetch
.venv/bin/python -m crypto_predictor.coinbase_highres --cache-dir data/coinbase-ltc-5m audit
.venv/bin/python -m pytest -q tests/test_coinbase_highres.py tests/test_highres_features.py tests/test_highres_model.py tests/test_highres_probe.py
```

Fetch resumes immutable pages and reuses a complete cache; public network
requires the existing approved host path when blocked in the sandbox. Audit
does not score targets. To rebuild features, use an **empty new destination**:

```bash
.venv/bin/python -m crypto_predictor.highres_features --cache data/coinbase-ltc-5m --output data/ltc-history-60d-v1-reproduction --chunk-size 64
```

The current versioned store is `data/ltc-history-60d-v1`. Its loader verifies all
payload hashes and schemas before exposing memory maps. No arrays are duplicated
into implementation worktrees. H2 rows contain inputs for availability auditing
but zero targets/false valid-label masks.

GPU execution is systems-owned and requires the existing guarded delegation,
specific host approval and canonical shared lock. The reviewed one-shot bridge
used for this milestone is:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-backbone/bin/python runs/ltc-highres/approved_probe_once.py --mode synthetic
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-backbone/bin/python runs/ltc-highres/approved_probe_once.py --mode real
```

These commands are **not repeatable overwrites**: completed output/log paths are
protected. A later reproduction needs a new bounded task/output registration
through the existing overseer helper and approval, not deletion of this evidence.
Each bridge applies current guards, confirms runtime model identity, checks
independent source approvals and artifact hashes, then uses `scripts/gpu_job.py`.
Hard limits: 300 seconds post-load, 600 seconds overall; no automatic retry.
Real mode requires synthetic exit zero, passing manifest and absent timeout marker.

For an active job, the overseer can stop its **exact recorded host launcher**:

```bash
.venv-backbone/bin/python runs/ltc-highres/host_control.py stop --receipt runs/ltc-highres/live-launcher.json
```

This uses supported host approval. PID start time and canonical launcher arguments
are checked before signaling. It is not a permission grant or a general process
killer. CPU-resistant-child STOP evidence is `runs/ltc-highres/stop-receipt.json`.

Definition: [experiment specification](experiments/LTC_HISTORY_60D.md).
Independent source/data reports: [data](QA_LTC_HIGHRES_DATA.md),
[features](QA_LTC_HIGHRES_FEATURES.md), [model](QA_LTC_HIGHRES_MODEL.md),
[systems](QA_LTC_HIGHRES_SYSTEMS.md). Initial failures remain in the `*_INITIAL`
reports and router history. GPU measurements belong in the separate feasibility
report; CPU checks alone establish no GPU feasibility or forecasting skill.
