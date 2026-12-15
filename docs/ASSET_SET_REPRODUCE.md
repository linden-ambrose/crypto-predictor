# Position-free asset-set reproduction

This is a synthetic implementation/feasibility milestone, not forecasting evidence.
Use the existing environments and pinned official Phi-4 files. Do not fit real data
or score the final holdout. Acquisition remains independent.

## Focused CPU correctness

From the repository root:

```bash
CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv-backbone/bin/python -c 'import runpy,sys; sys.path.append(".venv/lib/python3.12/site-packages"); sys.argv=["pytest","-q","tests/test_asset_set_model.py","tests/test_asset_set_checkpoint.py","tests/test_asset_set_probe.py","-p","no:cacheprovider"]; runpy.run_module("pytest",run_name="__main__")'
```

Use the existing backbone environment for the inspected Transformers4.51.3 and
Torch2.7.1+cu128; append the CPU environment's pytest dependency path without
replacing backbone libraries. The CPU environment itself lacks Transformers.
The empty CUDA visibility applies only to these CPU fixtures. No package install,
model-weight load or GPU probe is involved. These tests do not establish full-model
GPU feasibility. Existing independent evidence covers33model/checkpoint and30probe
checks; do not rerun unchanged suites merely to regenerate reports.

## Configurations and checkpoints

Select `configs/asset-set-position-free-frozen.json` or
`configs/asset-set-position-free-qk-lora8.json`. Construct the exact shared encoder
and frozen NF4/double-quant BF16 Phi-4 through `AssetSetPhi4Model`; do not pass this
configuration to the old causal runner. A real-data training runner is not included
in this milestone. The API and synchronized timestamp contract are specified in
`docs/experiments/ASSET_SET_POSITION_FREE.md` and
`docs/ASSET_SET_SYNCHRONIZED_CONTRACT.md`.

Use `save_set_checkpoint` / `load_set_checkpoint` in
`crypto_predictor/asset_set_checkpoint.py`. Registry order, all trainable tensors,
Q/K adapters when enabled, optimizer state, preprocessing/target scales, RNG and
progress/sampler metadata are mandatory. Frozen weights are verified externally
and fingerprint-bound; they are not duplicated into trainable checkpoints.
Unknown active registry identities and incomplete checkpoints fail explicitly.

## One approved actual-model profiling session

The fixed host entrypoint is `runs/asset-set-v1/approved_probe_once.py`. It requires
formal model/profiler approvals, exact source/report hashes, the existing GPU lock,
current invocation evidence, and the exact one-session authorization. It rejects
prior launch receipts and does not automatically retry. Systems executes it only
through supported host approval. Do not rerun it to replace failed evidence.

Equivalent profiler arguments (for reproduction under a separately authorized
fresh session and output directory) are:

```bash
.venv-backbone/bin/python scripts/gpu_job.py --nonblocking -- \
  .venv-backbone/bin/python scripts/probe_asset_set.py \
  --weights weights/phi4 \
  --output runs/asset-set-reproduction-FRESH \
  --qa-receipt runs/asset-set-v1/code-qa-receipt.json \
  --stop-receipt runs/ltc-highres/stop-receipt.json \
  --prior-verification runs/phi4-nf4-feasibility/manifest.json \
  --seconds 600
```

This command preserves whole-device 11,100 MiB and three-second telemetry guards.
It is not permission to acquire GPU access or repeat the authorized session.
Read terminal guard/timeout receipts alongside the committed manifest: a prior
running manifest cannot override a terminal failure. Actual measured results,
coverage limits and independent evidence review belong in the GPU results report.

The later matched experiment proposal is `docs/ASSET_SET_EXPERIMENT_PLAN.md`;
dataset approval and a measured training schedule remain prerequisites.

## Completed authorized session

Actual artifacts are under `.worktrees/systems/runs/asset-set-v1/actual-probe/`;
rank0.pt and rank8.pt are synthetic trainable-component/optimizer checkpoints, not
forecasting checkpoints. Both variants completed atN2. N4 was declined by the
conservative admission projection;N8/N12 were untested. This does not prove larger
sets cannot fit. The one-session authorization is consumed and the fixed wrapper
will refuse an automatic rerun. See `docs/ASSET_SET_GPU_RESULTS.md` and its separate
independent evidence review for final results/limits.
