# Status

## Completed: milestone A, synthetic CPU pipeline

Shared dataset/model/forecast interfaces were committed in ca9c3b7 before
parallel implementation. Data/features, baselines/model, training/systems,
and independent QA delivered actual work in isolated Git worktrees. No
large weights or market datasets, full training, live orders, or driver
changes. Synthetic metrics establish correctness only.

| Role | Worktree / branch | Exclusive ownership | Final state |
|---|---|---|---|
| Data/features | .worktrees/data / milestone-data | crypto_predictor/data.py | REVIEWED, INTEGRATED |
| Baselines/model | .worktrees/model / milestone-model | crypto_predictor/model.py | REVIEWED, INTEGRATED |
| Training/systems | .worktrees/systems / milestone-systems | scripts/, crypto_predictor/systems.py, requirements.txt, docs/HARDWARE.md | REVIEWED, INTEGRATED |
| Independent QA | .worktrees/qa / milestone-qa | tests/, docs/QA.md | independent review complete, INTEGRATED |
| Overseer | main / master | contracts, smoke integration, README, STATUS | complete |

Workers used assigned worktrees, one CPU thread, bounded efforts, no GPU
jobs. First implementation wave was overseer plus data/model/systems; QA
started after data/model completed. During follow-up checks, a worker was
briefly reactivated before systems finished, then immediately interrupted
and resumed after the slot became available. This scheduling slip briefly
exceeded the requested four-active-agent cap; subsequent work respected it.
The shared environment is main `.venv`. The shared GPU lock is main
`.gpu.lock`, resolved via the Git common directory in every worktree.
No jobs are running. Worktrees retained for audit; integration copied only
exclusively owned files. No worker owns shared interfaces.

## Hardware and environment

RTX 5070 identified from driver information; loaded driver 595.91.07.
`nvidia-smi` cannot communicate with driver: total/available VRAM unknown.
Ryzen 7 2700X: 8 cores / 16 threads; 31GiB RAM (~21GiB available);
~795GiB free disk. Python 3.12.3, Git 2.43.0, Codex 0.162.1.
No nvcc found. System Python had no PyTorch/NumPy. Local environment now
has CPU PyTorch 2.6.0+cpu, NumPy 2.2.6, pytest 8.3.5 and pinned transitive
dependencies. See HARDWARE.md for evidence and limitations.

## Checks that actually passed

- Idempotent `bash scripts/setup_env.sh`: 15 installed packages checked.
- `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q`:
  16 passed; latest integrated run 3.10 seconds.
- Twelve-step end-to-end CPU smoke passed, including finite outputs/loss,
  nonzero encoder gradients, unchanged frozen weights, interval ordering,
  and exact checkpoint prediction parity.
- Independent future append/change and delayed-information invariance,
  exact/missing endpoints, ordered buckets/missingness, and split purging.
- Independent interval-score arithmetic, width penalty, masked NaN loss,
  training-only horizon scales, peer context and asset permutation checks.
- Tiny controlled overfit: 350 steps, loss 1.49407 -> .01853, max median
  error .00271; unchanged 95% reduction/point-error criteria passed.
- Cross-process lock contention and parent SIGKILL/SIGTERM lifecycle checks
  passed with CPU fake children. No GPU workload was used.
- Stored MAE, zero-baseline MAE, coverage, width and counts independently
  reproduced for horizons 3/24/168 at rtol 1e-6.
- Bounded two-step integration test reserves final holdout and verifies
  checkpoint and persisted metrics. `git diff --check` passed.

Artifacts (ignored): `runs/smoke/`, `runs/smoke-reviewed/`; final reproducible
run uses `runs/milestone-final/`. Each has checkpoint.pt and record/ with
manifest.json and predictions.jsonl. Manifests include configuration,
seed, data version/hash, exact split cutoffs/counts, environment/Git identity,
losses and horizon metrics. Final checkpoint includes optimizer/RNG state.
Tests use temporary outputs. Final holdout was not evaluated.

## Failures and resolutions

- Sandbox `.git` was read-only: approved metadata writes enabled worktrees.
- Setup DNS initially blocked: approved retry installed local dependencies.
- Initial tiny-overfit schedule (.015, 200 steps) failed loss criterion:
  .08243 > .07470. Schedule .015 for 150 steps then .003 through 350 passed.
- QA found parent death could release GPU lock while child survived.
  Systems fixed inherited lock FD, close-only release, signal forwarding
  and process-group cleanup; independent lifecycle checks passed.
- Integration briefly copied tests into a nested tests/tests directory;
  removed only that generated duplicate. No implementation defect.
- Initial lifecycle test discarded returned status in its CPU helper;
  corrected helper to exit with return code. Gate passed unchanged.

## Reproduce

From repository root (use a fresh output directory each time):

```bash
bash scripts/setup_env.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m crypto_predictor.smoke --output "runs/smoke-$(date -u +%Y%m%dT%H%M%S)" --steps 12
.venv/bin/python tests/verify_metrics.py runs/milestone-final/record
```

## Blockers and next bounded milestone

No correctness blockers remain for this CPU milestone. GPU feasibility is
blocked by driver communication failure, unmeasured VRAM, and unspecified
external backbone. CPU-only PyTorch intentionally rejects GPU preflight.
GPU jobs must remain attached and preserve inherited lock FD; daemonized
jobs are unsupported. No execution simulator/accounting is implemented.

Next: a small immutable real hourly-bar pilot with provenance, point-in-time
eligibility, chronological simple-baseline comparison, then an exclusive
complete forward/backward/optimizer memory probe for the exact backbone.
Required input: backbone repository/checkpoint identifier, revision,
precision/format, and pilot exchange/quote/asset universe/date range or
small local dataset. GPU probe additionally requires functioning driver
and a measured VRAM report; no automatic driver repair is authorized.

## Milestone B started: bounded real pilot and read-only GPU diagnosis

From 60c7bbe. Shared interfaces in pilot_contracts.py, explicit seconds UTC.
Four completed worker threads will be reused, never more than four active
subagents excluding overseer. New worktrees pilot-data, pilot-baselines,
pilot-gpu, pilot-qa isolate this milestone. Exclusive ownership:
data coinbase.py/real_features.py/docs/DATA_PILOT.md; baselines
real_baselines.py/docs/BASELINES_PILOT.md; systems scripts/gpu_diagnose.py,
scripts/gpu_probe.py/docs/GPU_DIAGNOSIS.md; QA tests/test_real*.py,
tests/verify_real_metrics.py/docs/QA_PILOT.md. Overseer owns contracts,
pilot CLI/config, integration, README, STATUS. GPU lock remains main .gpu.lock.
Budget: ~250 public hourly requests across two selected assets, <=1 request/s;
CPU workers one thread and <2GiB; no large models, no full training/tuning.
Normal-terminal nvidia-smi comparison requested asynchronously. CPU pilot
proceeds independently. Historical information availability uses an explicit
60-second post-close assumption, not recovered publication history.
