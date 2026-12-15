# Independent QA: 11100 MiB memory backend

Outcome: **PASS after bounded affected terminal correction** (2026-10-14).
Initial FAIL/report/attempt history is preserved in main QA_LTC_MEMORY11100_INITIAL.md
and formal task evidence. M1 is closed; native CPU Adam/gradient and cap evidence
is reused unchanged. No GPU job, network request or refetch occurred; PASS alone
does not grant execution permission or measured GPU memory feasibility.

## Assignment and exact scope

Task `ltc-highres-memory11100-qa`, reviewing producer
`ltc-highres-memory11100-adapter`. Owned report reserved before execution;
commands ran in isolated `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`.
Reviewer did not modify implementation, bridge, schedule, environment or policy.
Applicable AGENTS/workflow/architecture and new interfaces/spec were read.

Live GLiDE standard/qa/single/none; requested and overseer-observed actual reviewer
identity STANDARD `gpt-6.1-sol`, medium under the current exact full-runner user
review/developer exception. Global/logical advanced floors remain unchanged;
this is not advanced review or permission. Independent runtime identity telemetry
was not supplied to this worker. Unchanged data, target, model/loss, GPU probe,
full-runner numerical/selection and oracle evidence is reused where applicable.
The new adapter review must supersede old runner approval for changed source.

| Frozen reviewed file | SHA-256 |
| --- | --- |
| `crypto_predictor/highres_memory.py` | `d974c096b0bd1edd848eadb1a58bb142b3f3ea5738e1e75c906f2769e2403c68` |
| `crypto_predictor/highres_full.py` | `74a60f9cb5a3696184e80ff5845d9a8ae8ae2fe62e720216da48678912c71b9a` |
| `tests/test_highres_memory.py` | `8438a15e1c77912e7979a66bfa936d907c0ff0832d2918719f606355472260d4` |
| unchanged `tests/test_highres_full.py` | `c5b17b91f50ac4cfd409bedcb3babc4dbdc851e1183c34d74a36feb658b57202` |
| unchanged independent oracle | `081238dc0d941fa83c0d5ad3ea30ec62a4c78a8852833cd6675fda2d531fa3b2` |
| main memory11100 `approved_training_once.py` | `fcb63224548551cf8adf01e13f4d43310faf7568ebce190324d68a18b977a4d5` |
| main memory11100 `schedule.json` | `d5b91030a7db508767f132979f3c4a4578197070fc577af0c8a2c37840f963a1` |
| main memory11100 `interfaces.md` | `5856be4038697cd32605856a70e35a7ad88555be1d937e80629033f67759a69b` |
| main `docs/experiments/LTC_HISTORY_60D_MEMORY11100.md` | `d5f0546d0410e4eea161acff1f52e13477662666e936de0f202ded4b64126f92` |

Memory11100 paths are under main `runs/ltc-highres/memory11100/`. Root bridge/
config/spec are explicit integration dependencies, not producer-owned files.

## Closed M1 and affected terminal review

Initial source serialized a live sampler summary and then stopped sampling while
Caps still watched it. Independent CPU cases demonstrated inconsistent count/peak
and a spurious exit 125 during a 2-second cleanup after GPU work completed. This was
recorded as FAIL, not waived for an expected short shutdown.

Corrected full_run synchronizes started CUDA work before terminal transition. A
successful transition requires a fresh final valid observation. Caps captures and
checks the guard under a shared RLock; cooperative and watchdog checks use the
same lock/local guard capture, preventing dereference/late-check races during
detachment. Memory polling ends only at this explicit no-further-GPU-work boundary.
The independent deadline thread remains live through sampler join, stable snapshot,
manifest write and final finish. If GPU completion cannot be established, the code
preserves the real failure and exits under the launcher without detaching a live
guard or claiming success.

Stopped-sampler snapshot rejects an alive thread, copies each scalar sample/error
and computes count/peak from that stable owned copy. Whole-device conservative
summary uses the same copied samples. Late telemetry mutations cannot change the
serialized list/count/peak. Original OOM/memory errors retain their primary report
error; terminal observation/shutdown problems are auxiliary for failed runs. Invalid
final telemetry on an otherwise successful run still fails, with full-comparison
false. No actual GPU operation follows the terminal transition in reviewed source.

Producer affected log:
`.worktrees/systems/runs/ltc-highres/memory11100/terminal-correction/tests.log`,
**7 passed, 15 deselected in 1.99s**. Focused cases cover active-GPU refusal, immutable
snapshot, original OOM preservation, invalid final telemetry, slow shutdown success,
genuine deadline exit 124 and captured-guard concurrent clear. Prior twenty native
Adam/gradient/cap checks are reused and were not rerun.

Independent final CPU reproduction verifies deep-enough owned sample/error copies
remain consistent after source-list/sample mutations. Two subprocesses use the
actual corrected Caps, default 1-second stale threshold and 2-second terminal wait:
with 5-second overall cap exit 0/valid final telemetry/no memory-cap receipt; with
.3-second cap exit 124/hard-cap receipt/no stale memory failure. Thus the original
shutdown failure is closed while real deadline enforcement remains active.
Both outer audit cases exit 0. Command bodies/results remain in task execution
records. No GPU launch or unchanged full suite was used.

No remaining blocking finding in this corrected memory-backend/terminal scope.
Root bridge/config/spec/oracle hashes above are unchanged. Relevant edits require
renewed affected review; the original source/report history is not relabeled as
newly executed evidence.

## Passing optimizer, accumulation and checkpoint evidence

CPUAdam creates separate FP32 CPU shadow parameters and native torch.optim.Adam
moments. Preset is unchanged lr.001, coupled weight_decay.0001, betas(.9,.999),
eps1e-8, foreachFalse, disjoint mean/variance groups and clippingNone. Frozen Phi-4
and FP32 encoder/heads retain their devices/precision. Every weighted microstep
backpropagates through the frozen backbone, synchronously copies detached gradients
to CPU, accumulates in fixed FP32 order and clears model.grad. No persistent GPU
accumulator/Adam state, async copy race, training no_grad or detached mean path is
introduced. Native CPU step then synchronously copies updated weights into the
same model parameters and explicitly synchronizes CUDA. Chunked finite checks
avoid full-size GPU boolean temporaries; transfer/optimizer/host byte evidence is
recorded. CPU versus CUDA FP32 rounding is explicitly disclosed.

Independent CPU check used a 60-row/178-valid-cell tail with horizon counts 60/60/58
and invalid NaN targets. A separate full masked-batch objective/native Adam
reference agrees with CPU microstep accumulation gradients and resulting weights
(rtol 2e-5, atol 2e-7); all model grad fields are cleared. This tests actual valid-cell
weighting independently of comparing two copies of the accumulation helper.
Producer multi-update CPU/native trajectory and resumed next-step tests also pass.
These are CPU parity, not full CUDA trajectory equivalence or GPU transfer evidence.

Checkpoint serialization refuses partial/uncleared accumulators. Saved custom model
weights reconstruct CPU masters because copyback preserves FP32; resume loads model
first, synchronizes masters from that loaded model, then restores native moments/
step counters. Backend/version/names/shapes/preset metadata rejects incompatible
states. Existing atomic commit, CPU/CUDA RNG, seed7 sampler/offset/valid counts,
pending full-dev event and immutable deadline behavior remain. OOM/partial updates
preserve prior durable checkpoints, with no automatic retry, extension or reset.
Selection/full 13,116-row/52-update schedule and H2 protections remain unchanged.

## Passing memory cap and bridge review

DeviceGuard uses total minus **actual free**, including vendor-reserved/background
memory; reported memory.used remains separate, not additive. Maximum 11100MiB is
independent from preload minimum free 11100MiB and actual free 512MiB safety floor.
All samples since the last check are considered, so an earlier over-cap observation
cannot be hidden by a later safe one. Independent boundary check accepts exactly
11100MiB conservative use and rejects a prior 11101MiB sample even with a safe latest
sample. Missing/invalid/error/stale telemetry fails closed after bounded bootstrap.
PhysicalSampler remains nominal 100ms; Caps checks independently during blocked GPU
phases. This cannot bound unobserved spikes or unrelated external allocations.

Supported installed torch 2.7.1+cu128 allocator-fraction API was inspected without
CUDA initialization. Before model load the quota reserves measured nonallocator/
reserved usage plus 128MiB; after loading it can only tighten. Independent safe
quota calculation verifies this, and a cap-saturated sample correctly rejects a
quota with no remaining 128MiB allowance. An initial audit invocation at that unsafe
boundary returned the expected MemoryLimit rather than a quota; the independent
safe-quota check then passed. Allocator scope is this process, not global device
control. Guard remains active for load/train/dev/cal/val/replay; only the validated terminal
no-further-GPU-work boundary ends memory polling while deadline checks continue.

Fixed memory bridge checks current formal approvals for the changed adapter and
unchanged prerequisites, source/evidence hashes and main/worktree equality, signed
routing consent, nested standard-only admission and actual runtime observation.
It pins memory schedule/output and unchanged oracle source, uses the canonical
shared-lock launcher and precise PID/start ticks, and preserves 6300s train/dev,
8390s process/8400s overall+cleanup bounds. No new permission, launcher, driver,
environment, model architecture or precision change was authorized by this review.

## Focused execution evidence and limits

Producer log
`.worktrees/systems/runs/ltc-highres/memory11100/implementation/tests.log`:
**20 passed, 17 deselected in 3.27s**, covering CPU trajectory/masked tails/detach/
resume, backend rejection, accounting/quota/telemetry and blocked-phase watchdog.
No unchanged broad suite was repeated by reviewer.

Independent read-only CPU stdin checks used:

```text
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python -
CUDA_VISIBLE_DEVICES='' /home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python -
```

Full bodies/results are retained in task execution records. Native masked-tail and
cap-history checks pass; safe allocator/expected no-margin rejection and installed
API checks pass. Lifecycle reproduction exits0 at its outer CPU harness because
it confirms the child unexpectedly exits 125 and live summary inconsistency; this
does not mean QA PASS. It launches no GPU/model-weight/probe job.

Actual CPU-to-GPU transfer throughput, host RAM peak, full accumulated GPU step,
measured memory compliance and six-origin official-backbone oracle remain unknown
until a separately approved fit. Approximately 5TB gradient traffic is an estimate;
prior 4.67 examples/sec GPU-native probe is not a measurement of this backend.

Next bounded milestone: register final exact-source/evidence approvals and, only
under existing explicit host authorization and fresh resource admission, perform
the single systems-owned fixed full schedule. Actual transfer throughput/memory,
first-update safety, six-origin replay and complete resulting artifacts require
subsequent actual-run QA. This PASS does not authorize another run, an extension,
policy/environment change or a predictive-performance claim.
