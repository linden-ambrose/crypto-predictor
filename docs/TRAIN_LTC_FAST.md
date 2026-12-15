# Manual LTC training

From the repository root, in your own normal terminal:

```bash
python3 scripts/train_ltc_fast.py --train-dev-seconds 5960 --overall-seconds 8060
```

Without `--resume`, each explicit invocation starts one fresh 52-update pass.
Every invocation uses a new UTC timestamp and random suffix directory under
`runs/ltc-fast-manual/`. The terminal prints its output, log and
`training/progress.json` paths. Follow the log with `tail -f PATH`.
An optional `--output PATH` selects a new directory; existing paths are refused.
There is no automatic retry, continuation or loop.

To explicitly continue the completed production checkpoint for one more epoch,
from the repository root:

```bash
python3 scripts/train_ltc_fast.py --resume .worktrees/systems/runs/ltc-highres-process-continuation/training/latest.pt --additional-epochs 1 --train-dev-seconds 5960 --overall-seconds 8060
```

This command restores latest update 52 and requires its sibling `best.pt`
(selected update 39); it never substitutes latest weights for historical best.
Use `--best-checkpoint PATH` only when the matching selected companion lives
elsewhere. Keep both files when moving a run. A continuation copies the selected
companion into its new output even when no subsequent DEV evaluation improves.
Original checkpoints, results, source identities and budgets remain untouched.

`--resume` requires exactly one explicit bound: `--additional-updates N`
or `--additional-epochs N`. Both require a positive integer, with no arbitrary
maximum. Update bounds add complete optimizer
updates to the restored global count. Epoch bounds finish N epochs including the
current partial epoch: from update 52, one epoch ends at 104; from update 53,
one epoch also ends at 104. At an epoch boundary they request N new full epochs.
Time caps can stop the run before the requested bound; no automatic extension
or retry follows. Another explicit invocation can restore its last durable
`training/latest.pt` and matching `training/best.pt` into a new output directory.

Resume defaults to training and prespecified DEV selection only. It does not
load canonical validation populations, calibrate, score H1 or write forecast
metrics. Optional `--finalize` explicitly enables the existing Q4 calibration,
H1 validation and independent selected-prediction replay after an epoch-complete
bound; H2 remains unscored. A partial-epoch finalization target is rejected.
Fresh runs retain their original full-pass calibration and H1 behavior.
The current replay oracle accepts the legacy checkpoint format only. Resume
`--finalize` can therefore reject a newly selected manual-format checkpoint at
replay; that run must not be treated as a completed comparison. This existing
limitation leaves DEV-only resume and fresh-run finalization unaffected.

An overnight continuation can explicitly request sufficient work with separate
12-hour training/development and 24-hour overall limits:

```bash
python3 scripts/train_ltc_fast.py --resume .worktrees/systems/runs/ltc-highres-process-continuation/training/latest.pt --additional-epochs 1000 --train-dev-seconds 43200 --overall-seconds 86400
```

The run stops at the work bound or its deadline, whichever arrives first. A
fresh invocation still performs exactly one pass even with a longer time limit.
Both modes use the pinned offline bootstrap; fresh fitting calls the unchanged
reviewed one-pass update runner. Historical schedule metadata and agent-approved
windows retain their original limits; only the explicit manual invocation uses
these chosen duration values.

The new checkpoint format records epoch, within-epoch offset, global updates,
examples, microsteps, valid target cells, full update/DEV histories and parent
lineage. Epoch zero keeps the exact legacy `default_rng(7)` permutation; epoch
N uses `default_rng(7 + N)`. Batches never cross epoch boundaries, and each
partial tail uses its actual valid-cell denominator. DEV repeats at local
updates 13/26/39/52 of each epoch; the original update-0 evaluation is retained
once. Stopping mid-epoch adds no DEV evaluation. Pending DEV replays before the
next update. Selection remains strict improvement with earliest ties across
all recorded epochs.

Restoration requires the complete custom model, exact CPU AdamW moments and
step counters, Python/NumPy/PyTorch/CUDA RNG state, sampler, preprocessing,
scales and compatible immutable identity. Missing or changed state fails closed.
Only the matching reviewed backend is supported; no implicit CPU-to-GPU backend
migration occurs. The explicit command creates a new bounded invocation window
while preserving every parent budget snapshot and checkpoint hash in
`resume-lineage.json` and saved state. Prior agent windows stay closed; the
command does not revise their accounting.

Both cap flags are required. Train/development must be finite and positive;
overall must be finite and greater than the 10-second cleanup reserve. The
offline launcher imposes no duration ceiling. Overall includes wrapper preflight.
Each OS watchdog wait uses a safe chunk while retaining the requested deadline;
GNU timeout and platform representation limits still apply to extreme values. The launcher reserves 10 seconds
for cleanup, using GNU `timeout --foreground --signal=TERM --kill-after=8s`
around the canonical nonblocking GPU launcher. The canonical launcher forwards
Ctrl-C and terminates descendants while retaining the shared project GPU lock.
Timeout and training failures return nonzero; inspect the log and manifests.

For a plan without output creation or training, append `--dry-run`. Resume plans
hash the selected checkpoint files as bytes without deserializing tensors or
loading a model. The child verifies those hashes before restoring state. `--help`
works using Python's standard library alone. A busy shared GPU lock refuses
before source/input checks and run creation, including dry runs. The currently
running job will block this launcher. Final child admission also checks the
same lock to close races; no job is preempted.

The local `.venv-backbone`, GNU timeout, reviewed source receipt, prepared LTC
data, Phi-4 weights, target alignment and archived baseline predictions must
already exist in the main checkout. Worktrees resolve that shared checkout via
Git. There is no installation, weight download, API key, paid routing call,
sandbox alteration or automatic privilege request. This script grants no host
execution permission. Small reviewed source/configuration hashes are checked;
the existing locked trainer retains its mandatory full weight verification.

`configs/ltc_fast_adamw.json` selects the reviewed
`gpu_accumulated_cpu_adamw_fp32_v1` backend (the trainer's
`GPU_ACCUM_ADAMW_BACKEND`). Native FP32 GPU gradient buffers accumulate across
microsteps and transfer once per update to unchanged CPU AdamW. This is the only
change from the original constant AdamW schedule. The new preset SHA-256 is
`f149f3430ff6221a3c9db6d16a6f69eb4dcf1f394aa77e44c9cc06d68d6358cf`.
The archived `runs/ltc-highres/constant-adamw/schedule.json` remains untouched at
`0e27b354efcb96c22a30d2e37b75547418f3a515a32210ec26fe0f2bc7639626`.
Encoder and mean rates stay fixed at `3e-4`; variance stays fixed at `1e-4`.
Seed 7, 13,116 eligible fit origins, microbatch 1, effective batch 256, 52
updates and development evaluations at 0/13/26/39/52 are preserved. The initial
checkpoint remains eligible, using earliest tie breaking. The frozen backbone,
precision, 11,100 MiB total-device limit and dedicated telemetry process with
3-second freshness checks remain enforced by the reviewed trainer. Calibration
uses Q4 only; canonical H1 validation and archived baseline comparison follow
selection. H2 remains unscored. No validation-based tuning is performed here.

Source verification composes three pinned local receipts: the immutable constant
AdamW receipt retains all unchanged source, replay-oracle and alignment hashes;
the GPU accumulation code receipt replaces only `highres_full.py`; and the
monitoring code receipt replaces `highres_memory.py` and explicitly adds
`highres_telemetry.py`. Each receipt and linked independent PASS report is
hash-bound. Unrelated entries in newer receipts cannot replace base expectations.
The printed plan and `launch.json` identify the backend, schedule hashes and
source provenance. Both fresh and resume modes pin the offline
`crypto_predictor/highres_manual_resume.py` executable and records its hash in
the checkpoint identity. The prior independently reviewed manual module
`369c85af532cf2ba6e58f108438ed64d58bbf8cb5e66ae319559e4eaf106cf5b`
is explicitly compatible only with its existing manual checkpoint format and
strict state schema. Its original identity stays in parent lineage; other
unknown or failed module versions are refused. All other immutable identity
checks remain exact. Changed receipts, reports, modules or configuration refuse
before output creation or execution. Existing checkpoints and results remain
separate; restoration requires the explicit `--resume` command above.

The command above remains valid, but its 5960-second (99 minute 20 second)
train/development cap may expire before all 52 updates. A fresh full pass takes
longer than the recent 39-minute continuation, which processed only the remaining
25 updates and reused prior training. One scratch update measured about 4.49
origins/second for this backend versus 1.29 for the old CPU accumulation backend;
that bounded observation provides no speed guarantee for a fresh full run.
No full-pass or predictive-performance claim follows from this launcher or its
mocked tests. Every forecast result still requires independent QA before
promotion. This is research and paper trading only; it places no orders.
