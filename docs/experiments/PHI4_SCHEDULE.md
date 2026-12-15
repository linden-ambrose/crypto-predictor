# Phi4 progress/resume and five-minute throughput profile

Only the short profile is currently authorized. No longer revised fit may run
before measured schedule is reported and user approves. Preserve original
runs/ltc-first-real and all data/loss/QA; do not edit legacy ltc_mean_variance.py.

New phi4_schedule.py reuses approved data preparation, model loader, loss and
forward conventions. Immutable Plan declares effective_batch, microbatch, seed,
update_budget, dev_every_updates, checkpoint_every_updates, hard_seconds,
minimum_delta/patience, exact fit/dev row policy and provenance. No precision,
context, optimizer changes: NF4/BF16 frozen Phi4, float32 separated objective,
three ordered history tokens+query, Adam lr.001/wd.0001, seed7, no clipping,
no offload/checkpointing/backbone-output cache.

Resumable update engine: atomic latest.pt at cadence and timeout, best.pt selected
only at prespecified dev-update events. Preserve last completed optimizer update;
discard partial accumulation and roll back RNG/sampler to committed boundary.
Persist all custom params, optimizer, scheduler=None (no scheduler in preset),
Python/NumPy/Torch/CUDA RNG, permutation/epoch/next offset, microstep/update and
example counters, phase times, best/staleness/dev-event state, immutable plan,
data/target scales/features/model revision/source provenance. Reject changed
immutable config/provenance. Restore before next train microstep. No scores for
an unevaluated checkpoint; incomplete latest is resumable, not a selected model.
Development selection uses only dev partition; cal/validation/holdout excluded.
Checkpoint/resume tests include mid-accumulation abort, atomic write failure,
continuous vs resumed parameters/optimizer/RNG/permutation parity, pending dev,
config/data mismatch and no selection on calibration/validation.

Profile: same real matured fit features/targets/scales, model loaded ONCE; clock
cap300s starts after model load, including warmup/fingerprints/save/cleanup.
Stop compute early enough for finalization; hard parent watchdog if necessary.
Case1 microbatch1; case2 microbatch2 ONLY if observed total-device headroom plus
conservative transient bound and safety margin permit; don't assume all free
memory usable. At most these2 cases; no OOM retry/sweep. Hold effective batch
matched across cases; prefer256; if profiling-only smaller effective batch is
necessary for cap, predeclare64 and explain extrapolation to actual256 including
measured optimizer overhead. Starting trainables/optimizer/RNG identical across
cases, warmup separate. New profile weights are NOT an experiment checkpoint.
Record real training row/time IDs, warmup vs steady counts and phase durations,
steady examples/s, optimizer time, allocator peaks, sampled peak TOTAL device
memory including other processes/driver (sampling interval explicit), min free,
headroom decision and failures. JSONL progress per update/phase, no repeated
status agents. Measure forward-only eval throughput on representative TRAINING
rows for full-dev cost proxy; no validation outcomes or selection during profile.
Full epoch estimate uses13119 origins,52 effective256 updates, measured compute
and optimizer/checkpoint overhead; separate estimates from actual counters.

After profile: proposed (NOT executed) update budget, full or explicit fixed fit
subset/stream, dev cadence and row policy, checkpoint cadence, expected compute /
eval/load/IO wall costs and hard limit. All choices prespecified from throughput,
never validation metrics. Existing independently approved data gate uses explicit
runs/ltc-first-real/scoped-config.json, not the new implementation-review config.

Exclusive worker paths phi4_schedule.py and tests/test_phi4_schedule.py. Overseer
owns shared spec/status/integration/approval bridge. Independent reviewer report
reserved docs/QA_PHI4_SCHEDULE.md. Current user's NEW explicit standard review
and developer-admission exception applies only this progress/resume/selection/
profile scope; global floors unchanged, actual standard identities truthful.
