# Independent QA: exact-encoder bounded systems probe

Outcome: **FAIL** (2026-10-14). Two confirmed blocking findings prevent GPU
admission: an absent runtime dependency and an unenforced hard post-load deadline.
No GPU job or official weight load occurred in this review.

## Task, scope and identity

Task `ltc-highres-qa-systems` reviews `scripts/highres_probe.py` and its focused
CPU tests in `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`; this
report path was reserved before execution. Reviewer did not modify producer code.
Live GLiDE recommended standard; requested identity is `gpt-6.1-sol`, medium.
Actual STANDARD `gpt-6.1-sol`, medium identity and the formal invocation/current
user exception were communicated and recorded by the overseer. This is the exact
high-resolution representation STANDARD review/developer admission exception,
not advanced review; global floors remain unchanged. No independently available
runtime identity metadata was supplied to this worker. No agents, dependencies,
permissions or financial orders were added; shared status belongs to overseer.

Exact reviewed SHA-256:

| File | SHA-256 |
| --- | --- |
| `scripts/highres_probe.py` | `7360c24e72178b4fbbb647939b37857ee834dc0f7651c39271082f864e8cdfe3` |
| `tests/test_highres_probe.py` | `9eba7428c08ae351185b871afe22d88eb8ca2eed87ad5e107e79df85bd5c78a9` |
| unchanged `crypto_predictor/highres_model.py` | `900e60d9cc17c839ed59951faa75049c3addde3bae297c7205c31eff25525bed` |
| shared `crypto_predictor/highres_contracts.py` | `3491b88ba8897abb65557097410cf21d1f965fdb8685aa3865985d103c785113` |

Read the current root high-resolution interfaces, assigned-role architecture,
AGENTS/workflow instructions; inspected GPU lock/launcher and relevant Phi-4
helpers. Unchanged model/loss CPU QA is reused from QA_LTC_HIGHRES_MODEL.md.

## Blocking findings

**S1: runtime dependency missing in integration/review checkout.**
`scripts/ltc_gpu_step.py` is absent from this checkout and main, although it exists
as a prior systems-only file in the systems worktree. `run` hashes this pathname
before entering its exception/finally recording block, then later imports its
`verify_retained_weights`. A CPU-only independent reproduction mocked the lock
check and Git metadata calls, invoked `run`, and observed FileNotFoundError for
that pathname, with no `manifest.json` written. The job cannot reach preflight
or loading from the admitted checkout. Make the reviewed dependency explicit and
integrate it, or place the required helper in an owned, reviewed available module.
Preflight failures should also leave a reproducible failure record. No copying of
an unreviewed legacy helper is implied by this finding.

**S2: the <=300-second post-load bound is cooperative, not a hard cap.**
The clock starts after official backbone load and synchronization. `run` checks
before microbatch1 steps and uses a 45-second finalization reserve, but a blocking
forward/backward/Adam/CUDA synchronization can run indefinitely. Microbatch2,
checkpoint serialization/reload/resume and final frozen fingerprint likewise
have no interrupting timeout. The final elapsed-time assertion rejects a late
result only after all work returns. A reserve estimate does not enforce a deadline.
The existing launcher forwards externally delivered stop signals and cleans the
process group, but neither launcher nor this probe creates an independent
post-load deadline timer. Thus the required host stop capability and elapsed-time
assertion do not themselves guarantee the bound.

Independent CPU reproduction admitted a .01-second budget, then inserted .03
seconds in each `complete_step` synchronization. The step returned normally after
.077 seconds, without interruption. This deliberately scaled CPU demonstration
supports the source finding; it is not a 300-second GPU experiment. Add an
independent host watchdog/timer tied to the post-load event that stops blocked
work and confirms descendant cleanup/lock protection; review CPU blocking-step
and blocking-checkpoint deadline behavior before any GPU launch.

## Checks and nonblocking observations

Focused command in review worktree, exit 0:

```text
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_highres_probe.py
```

**15 passed in 2.05 s**, log `runs/ltc-highres/qa-systems/tests-default-venv.log`.
An initial attempt in `.venv-gpu` failed because pytest is absent; preserved in
`runs/ltc-highres/qa-systems/tests.log`. No dependency was installed.

Independent reproductions, exit 0:

```text
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv-gpu/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-highres/qa-systems/independent_check.py
```

Script/log: `runs/ltc-highres/qa-systems/independent_check.py` and `checks.log`.
The passing tests do not cover the missing integrated dependency or interruption
of blocking work and do not clear S1/S2.

Source/test inspection otherwise confirms full 100,629,504-parameter FP32 encoder
checks and no shrink/offload/precision substitution; exact official Phi-4 revision,
160 NF4/double-quantization BF16 CUDA module checks; full forward/backward/first
Adam state with finite trainable gradients and sampled updates; frozen gradients
absent and full parameter fingerprint comparison. It records load/first/steady
step time, allocator peaks, sampled whole-device memory, host RSS/I/O and actual
Adam/gradient/weight byte counts. Batch2 is contingent on measured memory with
1.5 GiB projected headroom, and real mode only uses admitted fit rows. Target RMS
scales exclude invalid labels and non-fit partitions; no holdout scoring occurs.
These are planned measurement mechanisms, not observed hardware feasibility.

Checkpoint path saves all custom trainable state, optimizer, completed steps,
CPU/CUDA RNG and metadata including source hashes, official revision, scaler
means/stds, data metadata and target scales. CPU mocks demonstrate reload
prediction parity and incremented Adam state; unchanged full-size model QA also
checks identical resumed next step. Frozen backbone is excluded intentionally
and must be reloaded with the pinned verified identity. No production-sized
checkpoint I/O or real-device resume has been observed in this task.

The inherited shared lock is checked, and stop receipt validation requires
observed child absence, lock reacquisition, process IDs and ordered timezone-aware
timestamps. Receipt validation is evidence-shape validation, not permission or
proof independently reproduced here. Exact current receipt hashes/source binding,
real host stop observation and external authorization remain overseer gates.
Real mode additionally requires passing synthetic/data evidence and matching
synthetic source hashes. This report does not attest any supplied host receipt.

Next bounded milestone: admitted producer corrections for S1/S2, exact updated
hashes and renewed affected independent QA. Keep GPU execution blocked until
these findings and all prerequisite independent gates/permissions are cleared.
