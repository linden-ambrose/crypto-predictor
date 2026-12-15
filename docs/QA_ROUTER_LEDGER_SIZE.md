# Independent QA: bounded mutable router ledger reader

**Code PASS for the exact frozen repair below.** This is a user-authorized
bootstrap review, not a formally registered router PASS. Apply only the reviewed
patch, then reconcile normal invocation/exception/review registration before any
GPU benchmark admission. No provider call, GPU work, model/weight load, canonical
ledger write, MAIN edit or STATUS edit occurred in this review.

## Assignment and identity

- `task_id`: `ltc-highres-ledger-size-reader-repair-qa`
- `review_of`: `ltc-highres-ledger-size-reader-repair`
- Actual reviewer `/root/gpu_accumulation_qa`, distinct from author
  `/root/ledger_reader_impl`; actual model `gpt-6.1-sol`, effort `medium`, client
  `0.163.0`. This is STANDARD review under the explicit scoped user bootstrap and
  developer-admission exception, not advanced review or a global policy change.
- Runtime session `01a141ab-6ad3-7bf1-a05a-f3d0493e37bd`, observed
  `2026-10-15T22:34:47.434Z`; overseer-observed real runtime path
  `/home/linde/.codex/sessions/2026/10/15/rollout-2026-10-15T18-25-15-01a141ab-6ad3-7bf1-a05a-f3d0493e37bd.jsonl`.
  Retained observation read at MAIN
  `runs/ltc-highres/ledger-size-repair/bootstrap-reviewer.identity.json`, recording
  runtime-file SHA256 `511896315b20069906425517eaa8008521e1631882e95045b0dc577a20332cde`.
- Registered bounded task brief read at MAIN
  `runs/ltc-highres/ledger-size-repair/qa.task.json`. Requested authorization and
  actual runtime observation are distinct from unavailable formal admission.
- Commands ran only in `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`.
  Sole owned output is this report. Candidate source was read directly in the
  router-model worktree; no candidate or shared file was edited.

## Exact frozen scope

Source root: `/home/linde/Desktop/crypto-predictor/.worktrees/router-model`.
Independent `sha256sum` matched all three producer-frozen hashes:

| Source | SHA256 |
| --- | --- |
| `crypto_predictor/task_router.py` | `a6a268f3f49dd9f0017a0e90ad37200d36de6489cad26378b9033e02366d9356` |
| `tests/test_router_ledger_size.py` | `b512a480aad681ac77c26b57375bb8f8aac9b95c4cc3eb2bc4d69788c6e8fda7` |
| `docs/routing/LEDGER_SIZE.md` | `53ae3db677af158ee6c70276a3d140eb4c3da4fbf1c2e0b591e17e72aba9d245` |

Narrow fixed MAIN integration callsite, read without execution:
`runs/ltc-highres/gpu-accumulation/approved_benchmark_once.py`, SHA256
`b2f97dd264a91180ac715d079f1ad6d24a339778b98f63be7c2f4a7e540d0d1b`.

## Checks and evidence

Read the complete MAIN-to-candidate router diff, complete new tests and design,
transaction/signing/locking context, retained current-fixture test log, actual
runtime observation and fixed benchmark host callsite. Existing project AGENTS,
architecture QA role and WORKFLOW instructions remain applicable. The diff command
returned expected exit1 for changed files; source reads and hash checks exited0.

Independently ran the bounded-read/JSON/writer subset against the explicitly
printed router-model candidate module. Exit0: **12 passed, 4 deselected in 0.20s**.

```sh
/home/linde/Desktop/crypto-predictor/.venv/bin/python -c 'import sys; sys.path.insert(0,"/home/linde/Desktop/crypto-predictor/.worktrees/router-model"); sys.path.insert(0,"/home/linde/Desktop/crypto-predictor/tests"); import crypto_predictor.task_router as m; print("reviewed_module="+m.__file__); import pytest; raise SystemExit(pytest.main(["-q","--import-mode=importlib","/home/linde/Desktop/crypto-predictor/.worktrees/router-model/tests/test_router_ledger_size.py","-k","not large and not signed_many","-p","no:cacheprovider"]))'
```

An earlier invocation initiated the complete new test file with the same explicit
candidate/current-MAIN fixture imports but its asynchronous completion output was
not retained by this reviewer; no result is claimed for that invocation. The
independent subset above and retained producer evidence below are the reported
test results. No broad suite was rerun or dependency installed.

Inspected and reused producer exit0 evidence:
`/home/linde/Desktop/crypto-predictor/.worktrees/router-model/runs/ledger-size-repair/current-fixture-regression.log`,
**62 passed in 31.89s**. Its documented command uses candidate implementation,
current MAIN `test_task_router`/fixture helpers and importlib mode. Large fixtures
build disposable signed history through actual prepare/finish lifecycle calls;
they do not manufacture canonical signed state. Coverage includes large-state
subsequent lifecycle operations, unchanged failure-attempt bounds and revision
approval invalidation, HMAC tampering and all narrow boundary tests. The prior
59-pass/3-fail run used stale worktree `upgrade_model` fixture defaults; current
MAIN defaults to `none`. No unrelated fixture was changed to make the test pass.

## Findings

No blocking code finding in the frozen scope. Diagnosis supplied by the overseer:
canonical signed mutable state is 1,072,782 bytes with 55 legitimate tasks and
valid HMAC. Separate events are 470,333 bytes across 231 lines, largest 5,618 bytes,
all valid HMAC; the whole event log was not the failing reader. This review does
not independently re-sign, mutate or repeat the canonical ledger audit.

Only `_transaction`'s mutable-state load receives `STATE_MAX_BYTES=16*1024*1024`.
Generic `_load` retains 1 MiB and existing task/inventory/event parsing limits.
Path stat rejects oversized regular input before open, fstat rechecks the opened
descriptor, and `read(maximum+1)` bounds growth after fstat. Result length is
checked before parsing. Caller-provided raw bytes retain their preparse check.
Tests exercise each boundary, including a mocked growing stream that asserts the
exact bounded read request. This bounds raw input, not JSON object/HMAC/RSS cost.

Duplicate-key, malformed/nonfinite JSON, envelope shape and HMAC gates remain.
The patch changes no task schema, route/approval policy, attempt budgets, runtime
identity handling, reservation lock, key handling or retained task history.
Private temporary file creation, fsync, atomic replacement and cleanup remain.
Streaming writer counts encoded bytes plus the trailing newline against the same
state cap and rejects before replace; tests confirm exact boundaries, previous
state preservation and temporary cleanup. Generic writes remain uncapped as
before. The existing event-before-state-commit ordering can leave an event for a
failed oversized transaction; the document correctly acknowledges this existing
cross-file atomicity limit rather than claiming rollback of event history.

The reviewed fixed benchmark host callsite checks formal repair, accumulation
implementation and shard-repair approval; verifies current receipt source hashes
and signed standing consent; then uses the existing `ApprovedHostRouter`, live
route preparation, effective STANDARD guard and real runtime invocation recording.
Only after those gates does it launch one fixed scratch benchmark through existing
`gpu_job.py --nonblocking` and its shared project lock. No arbitrary command
override is accepted. Provider attempts retain the existing locked accounting;
exclusive job-log creation, fixed scratch output and no retry loop bound execution.
It records launcher identity, a 1200s wait/termination path and execution result.
The inner reviewed benchmark still enforces its 600s post-load cap, official
weight verification and 11100 MiB total-device guard. This integration reuses the
existing approved host boundary and does not itself grant permission.

The existing accumulation five-file review and
`docs/QA_LTC_GPU_ACCUMULATION.md` remain unchanged and are reused. This callsite
assessment is static; no host launch or provider path was executed by QA.

## Bootstrap limitation and required reconciliation

The old reader currently prevents normal admission/registration. This assignment
uses the explicit user bootstrap authorization, not manual signed records or a
false claim that routing succeeded. No truncation, compaction, counter reset,
manual HMAC creation or global guard relaxation is approved. Code PASS precedes
MAIN application and binds only the hashes above. After applying exact reviewed
bytes, the overseer must verify ordinary signed-state reads and preserved history,
reconcile genuine author/reviewer invocation and exception evidence through normal
router operations, formally record the linked review, and recheck current
accumulation approval before separately admitting the systems benchmark. Relevant
source changes require renewed review; bootstrap PASS alone authorizes no GPU job.
