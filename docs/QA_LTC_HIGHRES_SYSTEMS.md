# Independent QA: exact-encoder bounded systems probe

Outcome: **PASS for bounded probe implementation and explicitly reviewed host
integration after affected retry** (2026-10-14). Prior FAIL/attempt count is
preserved by overseer; S1/S2 are closed. No GPU job or official weight load
occurred in this review. This is readiness review, not observed hardware feasibility
or permission to launch.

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
| `scripts/highres_probe.py` | `792901258e4e5e5fa279b5cd39791576a980db9fe071f5195695d2a7575c113c` |
| `tests/test_highres_probe.py` | `17058d22ace59f9fe17fc6a14c9b1c46d813e244e7b0fdc64be2e356c62ba668` |
| unchanged `crypto_predictor/highres_model.py` | `900e60d9cc17c839ed59951faa75049c3addde3bae297c7205c31eff25525bed` |
| shared `crypto_predictor/highres_contracts.py` | `3491b88ba8897abb65557097410cf21d1f965fdb8685aa3865985d103c785113` |

Read the current root high-resolution interfaces, assigned-role architecture,
AGENTS/workflow instructions; inspected GPU lock/launcher and relevant Phi-4
helpers. Unchanged model/loss CPU QA is reused from QA_LTC_HIGHRES_MODEL.md.

## Closed findings and bounded affected retry

Initial S1 found the absent `scripts/ltc_gpu_step.py` dependency and failure before
manifest recording. Final source uses local full SHA-256 official-weight
verification, with no legacy import/hash dependency. Preflight is now inside the
failure-recording block. Focused tests reject altered weight content and show
isolated missing-weight preflight creates a failure manifest with the current
eight available source dependencies.

Initial S2 found only cooperative deadline checks. Final source starts an
independent DeadlineWatchdog immediately after backbone load/synchronization,
before encoder creation. It remains active through native steps, checkpoint/reload,
resume, fingerprints and finalization. On expiry it durably writes timeout/progress
failure evidence and calls `os._exit(124)`; the existing inherited-lock launcher
kills remaining process-group descendants and protects admission until cleanup.
Focused subprocess tests separately block microbatch1 and checkpoint phases,
observe bounded exit124 and durable evidence, and exercise resistant-descendant
cleanup plus lock reacquisition through the existing launcher. Success cancellation
is also tested. These scaled CPU tests are not a 300-second GPU measurement.

The timeout file is authoritative even if a concurrent final manifest write races
with timeout finalization. The root host bridge now forces an execution exit124
whenever timeout.json exists and rejects any real-mode synthetic prerequisite
with nonzero execution exit, non-passed manifest or a timeout file. This closes the
additional narrow integration finding raised during this retry; the producer
source did not change during integration guard correction.

## Separately reviewed root integration dependencies

These root-authored ignored helper files are explicit review dependencies; they
are not claimed to be inside the producer-owned formal source snapshot:

| Main-root helper | SHA-256 |
| --- | --- |
| `runs/ltc-highres/approved_probe_once.py` | `414d0128c401bc52d2f6f1dacef503b4fa81ea40dc070e8b4b1285b4605e8da9` |
| `runs/ltc-highres/host_control.py` | `81e0e1eaf8a21bf3e91645a32e26a38f5a7d1a8a26802a3cf17ab5460b43a3ee` |

The bridge accepts only synthetic/real mode and builds a fixed existing-launcher
command, official fixed weights path, full approved producer, 300-second post-load
budget and 4/12 step limits. It requires current signed router independent
approvals for model/features/systems/data; `Router.status` checks current owned
revision and QA-report hash, not just a historical PASS flag. It byte-compares
execution dependencies to approved producer/root sources, binds the probe source,
both integration helper hashes and this report hash in its QA receipt, and binds
reviewed store metadata. Changed integration helpers invalidate this review.

Standing signed live-route consent is checked separately; prepare and invocation
reapply local guards, and runtime identity is read from the existing systems
worker's runtime evidence. The fixed trusted host context is not general permission:
execution still needs the external approval for this exact command. Only the
systems worker may invoke it. No live route/provider call was made in review.

The host wait uses 590 seconds plus at most eight seconds SIGTERM cleanup, within
the declared 600-second GPU-job overall cap. A cleanup timeout raises and does
not assert child absence or lock release. The separate STOP helper verifies
recorded launcher PID start ticks and canonical launcher argv before signaling,
preventing PID-reuse or wrong-command signals. Review's independent narrow tests
executed these actual guard AST blocks without running wrapper main: rejected
synthetic nonzero/failed/timeout prerequisites before routing, accepted a successful
timeout-free prerequisite, forced post-run exit124 for timeout evidence, and
rejected reused PID/wrong command without sending any signal. Current-process
start-tick parsing was also checked. All exited0; bodies/results are retained in
task execution evidence, with no provider or GPU action.

Actual prior CPU host STOP receipt was read and validated as evidence:
`runs/ltc-highres/stop-receipt.json` SHA-256
`e93ce677914eb76e05510efe927a9134508843fe1f027f3ede3b2caf85b23e7b`;
PASS, child absent, shared lock reacquired, cleanup5.509853863972239 seconds,
launcher exit143. This actual host observation is distinct from the review's CPU
mock/subprocess tests. The drill was not repeated. Receipt validation grants no
permission. Root's future live-launcher receipt records exact PID/start ticks.

The fixed official download manifest also independently equals the prior passing
reviewed full-verification manifest, with 29,319,042,992 safetensor bytes. Manifest
SHA-256 `2176fe259427e75d11ee89ae3df0c9b2beff4ca211de47632273c8487bef3e09`;
prior-verification SHA-256
`a38e12eeffc64097d9248061551e3441dd510ca65a0e5538a8c2b8f6e3fcfac3`.
Current full shard verification is performed by the probe before GPU load; review
did not reread 29GB of shards. The local helper relies on this reviewed immutable
download manifest; standalone user-selected paths are outside the fixed host scope.

## Checks and nonblocking observations

Focused command in review worktree, exit 0:

```text
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_highres_probe.py
```

**21 passed in 2.80 s** on the corrected exact source, log
`runs/ltc-highres/qa-systems/tests-retry.log`. The original 15-pass log
`tests-default-venv.log` is retained as initial evidence.
An initial attempt in `.venv-gpu` failed because pytest is absent; preserved in
`runs/ltc-highres/qa-systems/tests.log`. No dependency was installed.

Independent reproductions, exit 0:

```text
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv-gpu/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-highres/qa-systems/independent_check.py
```

Script/log: `runs/ltc-highres/qa-systems/independent_check.py` and `checks.log`.
The initial independent reproduction log preserves S1/S2 at their old source
hash; final affected tests above close both findings. That old behavior was not
rerun against the intentionally corrected implementation.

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
synthetic source hashes. The actual CPU host receipt inspected in this affected retry is documented above;
future GPU receipt correctness remains unobserved.

No remaining blocking implementation/integration finding in these exact hashes.
Next bounded milestone: externally approved systems-only synthetic feasibility
probe, followed by independent actual-result assessment before any real-mode
probe. GPU admission still requires current prerequisite approvals, exact receipt
binding, independent STOP capability and command permission. No full fitting is
authorized by this review. Relevant source/integration changes need renewed review.
