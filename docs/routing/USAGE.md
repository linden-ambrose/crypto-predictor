# Task-boundary routing

Claude Code overseers: see [CLAUDE_ADAPTER.md](CLAUDE_ADAPTER.md) for `--client`,
`rebind-client`, `prepare --live` and Claude runtime evidence. Commands below are the
Codex forms; from a plain host terminal add `--client codex`.

The overseer calls the helper only at a new task, material change or failed-task
escalation. It returns four advisory decisions; deterministic policy admits or
blocks the route. Independent QA is a separately linked task, with its own
recommendation and minimum floor. Critical control-plane work requires advanced
execution/review. Reasoning effort remains separate from model identity.

The existing collaboration tool executes the returned `handoff` arguments.
No installed interception hook was found: this helper does not capture arbitrary
spawns. Its signed local reservations enforce admission among helper users;
Codex still enforces its actual concurrency, sandbox and approvals. Operators
must register every active assignment and reconcile out-of-band work before
routing. A recommendation never grants permission or authorizes paid calls.
CPU tasks work offline. CLI GPU tasks conservatively block because this helper
cannot attest host approval; the policy API accepts a trusted external approval
context, but GPU launch still belongs exclusively to systems via gpu_job.py and
the existing shared lock/host approval. No GPU launch path was added.

## Commands

Run from the main repository with the working CPU environment:

```bash
.venv/bin/python -m crypto_predictor.task_router diagnostic
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q
.venv/bin/python -m crypto_predictor.task_router prepare --task runs/task.json
```

`runs/task.json` follows Task.parse in routing_contracts.py: task_id, task_type,
objective, acceptance (bounded strings), components (exclusive relative paths),
owner (existing specialist ID), absolute registered isolated worktree, risk,
hazards, complexity and testability. Optional dependencies/subtasks/gpu/review_of/
failure are strictly validated. Never include credentials, datasets or raw logs.
Use `git worktree add .worktrees/<name> <revision>` through normal permissions
before assigning ownership. Prepare reserves ownership; consume its handoff
through the existing collaboration tool, then record the actual canonical agent
and runtime evidence. Every meaningful assignment follows this sequence; record
direct-spawn deviations with justification. Unchanged scope continuations retain
the existing assignment without another recommendation:

```bash
.venv/bin/python -m crypto_predictor.task_router invocation --task-id TASK --agent-id /root/WORKER --runtime-path /home/linde/.codex/sessions/DATE/rollout-FILE.jsonl
.venv/bin/python -m crypto_predictor.task_router finish --task-id TASK --evidence 'bounded checks passed'
```

Runtime paths are genuine local session metadata, never prompt assertions.
Omitting observation leaves actual usage unknown. A QA Task has owner qa,
review_of TASK and exclusive report ownership in its own worktree. Its brief
includes producer paths and frozen file hashes. Record its distinct invocation,
then after independent review:

```bash
.venv/bin/python -m crypto_predictor.task_router review --qa-id QA_TASK --report docs/routing/QA.md
.venv/bin/python -m crypto_predictor.task_router status --task-id TASK
```

PASS requires observed reviewer model/effort, current guards, unchanged producer
files, scoped QA writes and a report. Later relevant file, configuration or
report edits invalidate approval; assign another review boundary. Failed tasks
retain evidence/counts; at most two attempts. Same-tier retries require new evidence; an upgrade must
exceed the prior signed execution tier and use a different supported model.
At the highest tier, clarify or supply new evidence rather than repeating a
fictitious upgrade. Unknown prior tier cannot establish a claimed upgrade.
Manual/cached routes cannot weaken review floors. Missing required model blocks.

## Task-local inventory and review notes

The first admission captures a signed inventory snapshot for that task beneath
its existing ignored state directory, using the ledger key and atomic writes.
It pins fresh source timestamps, capture time, client version, supported
model/effort pairs and source hash across request subprocesses and shared cache
replacement. Every reuse checks signature, task, schema, current client and
freshness; invalid or expired snapshots block. Refresh evidence at a new task
boundary instead of silently replacing a pinned artifact.

Source selection reads the current client first and then the model catalog.
A foreign catalog may fall back to independently verified runtime turns, selected
by exact proof timestamp so later continuations do not erase earlier evidence.
This source proves partial observed pairs, not a complete catalog. Neither source
proves remaining account quota; absent evidence stays unknown, not exhaustion.
A client-version-only request-process diagnostic is never an inventory.
Host version capture remains an explicit host-terminal action; it preserves
stderr, atomically writes the existing artifact and refuses session execution.
Do not launch a nested Codex client to refresh evidence.

An explicit task-scoped review exception can be recorded as signed bookkeeping
once the linked QA task exists and the producer is completed and unchanged:

```bash
.venv/bin/python -m crypto_predictor.task_router review-exception --qa-id QA_TASK --justification 'Explicit overseer exception and bounded scope'
```

The note binds QA/producer IDs, frozen producer hashes, requested review route
and currently recorded requested/observed identities (unknown remains unknown).
It records an already stated exception; it grants no authorization and changes
no permission, risk, execution or review floor. Existing admission and final
review enforcement still apply. If those guards block the exception, report the
blocker and use an existing supported mechanism; do not alter global mappings.

## Provider and cache

Current official Fastino schema/source links are in FASTINO_API.md. Normal
prepare is offline, even with a configured key: it uses cache or deterministic
fallback. Signed private TTL caches/ledger are under ignored runs/task-router;
changed failures or policy/map versions alter the cache key. Malformed/tampered
or expired entries miss and every cache hit is guarded again. HMAC protects
against accidental/out-of-process record tampering, not a malicious owner who
can read the key. Never publish state directories or private keys.

Use FASTINO_API_KEY only through existing secret management. Diagnostic exposes
presence only. No live request has been run. After explicit authorization for
one paid request only, the operator can run:

```bash
.venv/bin/python -m crypto_predictor.task_router live-smoke --task runs/approved-live-task.json --authorize-paid-request
```

The flag asserts already obtained permission; it cannot supply it. Smoke caps
actual attempts at one. Auth/schema errors are not blindly retried. Do not use
this command without explicit authorization. Cached recommendations retain
original provenance and provider confidence is uncalibrated/provider-reported.

## Rollback

Stop issuing new routes and finish/reconcile active assignments first. Resume
ordinary overseer delegation with the existing stronger ownership, sandbox,
GPU and independent-review rules. This helper changed no environment, daemon,
GPU launcher or system configuration. Keep ignored ledgers for audit. Revert
only routing files and the routing additions to AGENTS/README/architecture/status
through normal Git review; preserve research/data/weights and the user's nested
empty clone. Do not delete run directories to conceal failed attempts.

## Fixed diagnostic operations

Optional strict inspect_dns metadata selects only a reviewed fixed resolver,
not a general agent. See [STRUCTURED_OPERATIONS.md](STRUCTURED_OPERATIONS.md)
for scope, execute-operation, guards, provenance and rollback. Legacy text-only
records retain conservative policy; no operation label grants permissions.
