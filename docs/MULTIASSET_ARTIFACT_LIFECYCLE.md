# Multiasset artifact producer lifecycle

Investigation only, 2026-10-20 UTC. No router changes, network requests, dataset
writes, training, GPU work, task reopening or approval changes were performed.
The source evidence below is from the main repository, not stale worker imports.

## Decision and boundaries

Register a genuinely new acquisition/store artifact producer and a separately
linked QA task. The producer owns an ordinary documentation index. Its operational
outputs remain under the existing protected cache/store roots. This fits the
existing router; no protected-path exception or source correction is needed.

The router pins the index bytes, not its external targets. Independent QA must
verify the complete transitive artifact graph and identify exactly what was
checked. A verified index is an attestation to those exact artifacts, not a
router guarantee that external files remain unchanged. Consumers must reverify
current transitive hashes before use; relevant artifact changes invalidate the
artifact attestation operationally even if router status still says verified.

Do not register `data/`, `runs/`, aliases, symlinks or renamed artifact directories
as components. Do not put raw data, store arrays or run logs into Git. Ordinary
docs may contain paths, scope, hashes and concise results only.

## Minimal interface for the supervisor

The reliability implementation should publish one immutable terminal receipt
under `runs/multiasset-expansion/invocations/<UUID>/receipt.json`. A killed process
may leave no terminal receipt; that invocation remains incomplete. Status and
logs use the same fresh UUID directory, preserving all previous failures.

Receipt schema `multiasset-acquisition-receipt-v1` has these fields:

| Field | Meaning |
| --- | --- |
| `invocation_id`, `producer_task_id` | UUID and the new artifact task ID |
| `plan_sha256`, `registry_sha256` | Approved plan content hash and exact registry file hash |
| `cache_root`, `store_root`, `lock_path` | Canonical absolute operational paths |
| `started_at_utc`, `finished_at_utc` | Actual supervisor start and terminal receipt times |
| `outcome` | `complete`, `partial` or `failed` |
| `requested_products` | Explicit ordered products; no implicit changing defaults |
| `products` | One record per requested product, including failures/unattempted states |
| `budget` | `{before, after, limit:35000}`; existing ledger, never reset |
| `source_sha256` | Relative executed source/config paths mapped to exact file SHA256 |
| `evidence_paths` | Exact fresh invocation status/log/exit evidence paths |

Each product record has `product_id`, `status`, nullable `source_manifest` and
`store_metadata` references `{path,sha256}`, and nullable `failure` containing
`type`, `message`, and `evidence_paths`. Statuses must distinguish complete,
failed, unattempted, unsupported and insufficient history. The latter statuses
are not silently accepted as a complete twelve-product dataset. Any reduced
completion scope requires an explicit revised contract and review boundary.

Declare these exact operational roots in the producer brief and index:

- Cache: `/home/linde/Desktop/crypto-predictor/data/coinbase-expanded-5m-v1`.
- Store: `/home/linde/Desktop/crypto-predictor/data/multiasset-history-60d-v1`.
- Proposed shared supervisor lock: cache-root `/acquisition-supervisor.lock`.
- Existing plan and approval: root `runs/multiasset-expansion/acquisition-manifest-v2.json`
  and `acquisition-approval-v2.json`.

One supervisor owns the entire cache/plan/store lifecycle through a canonical,
project-shared exclusive flock, acquired before dispatch/store validation and
held through terminal receipt publication. The lock must never be unlinked or
recreated while owned. Fail a second supervisor explicitly; PID/status text is
evidence, not a lock. Existing HTTP-budget and cache-write locks remain in force:
they protect narrower operations and cannot establish whole-supervisor ownership.
Operational permission and network authorization remain separate from routing.

The index is `docs/MULTIASSET_ARTIFACT_INDEX.json`, schema
`multiasset-artifact-index-v1`, with `producer_task_id`, `dataset_version`,
`scope` (products, source interval, partitions, untouched final holdout),
`cache_root`, `store_root`, `receipt:{path,sha256}`, `plan:{path,sha256,plan_sha256}`,
`approval:{path,sha256}`, `registry:{path,sha256}`, `source_sha256`,
`products:[{product_id,status,source_manifest:{path,sha256},store_metadata:{path,sha256}}]`,
and `verification:{verified_at_utc,commands,evidence_paths}`. The index pins file
SHA256 separately from internal canonical-content digests. It contains no mutable
status promises, raw responses, credential values or unsupported performance claims.
Only publish the final index after successful full verification. Keep partial
receipts in ignored evidence; do not finish a partial producer successfully.

QA traverses index to receipt/plan/approval/registry/source manifest, then every
page reference including reused legacy pages, HTTP sidecars and raw payloads;
it also traverses store metadata to every array payload and fitted preprocessing.
Reconcile store data/source identity and data version with the independently
verified source, rather than trusting embedded `verified:true`. Validate causal
splits, matured labels, exclusions, counts, fit-only scales, canonical layout,
populated sampler behavior and the untouched final holdout. Merely rehashing the
index or calling the producer's loader does not independently establish these.

## Exact task templates

These are registration templates, not admitted tasks. The proposed producer uses
the existing systems worktree only after this report assignment is finished.
QA uses its own registered isolated worktree after its current assignment ends.
The main repository must contain the task JSON files below before prepare.
Current guards, configured floors and capacity remain authoritative. Do not run
paid live-smoke to register these templates.

Producer JSON (`runs/multiasset-expansion/artifacts-v1.task.json`):

```json
{
  "task_id": "multiasset-artifacts-v1",
  "task_type": "multiasset_completed_dataset_artifacts",
  "owner": "systems",
  "worktree": "/home/linde/Desktop/crypto-predictor/.worktrees/router-systems",
  "components": ["docs/MULTIASSET_ARTIFACT_INDEX.json"],
  "dependencies": ["multiasset-store-v1", "multiasset-reliability-v1"],
  "risk": "high",
  "hazards": ["temporal_leakage", "label_availability", "data_integrity", "missingness", "provenance", "final_holdout"],
  "complexity": "complex",
  "testability": "mixed",
  "gpu": false,
  "objective": "Produce the completed approved twelve-product raw/source and own-history stores using independently approved reliability code. Operational roots and receipt/index contract: docs/MULTIASSET_ARTIFACT_LIFECYCLE.md. Own only the ordinary docs hash index; protected artifacts stay outside Git and components. Preserve all previous failures, budget, caches and checkpoints.",
  "acceptance": [
    "Use exact approved plan, approval, existing cache/store roots and shared35000 attempt ledger. Supervisor holds the one canonical cache/plan lock through terminal receipt; no duplicate job or budget reset.",
    "Complete all required products and stores; independently verifiable immutable receipts and transitive hashes pin raw pages, sidecars, manifests, arrays, registry, source/config and scope. Partial output is not successful completion.",
    "Index records counts/exclusions/scales evidence and exact causal partitions. Preserve missingness and strict label maturity; final holdout materialization/scoring remains disabled. No GPU, training, live orders or credential output.",
    "Keep task invoked until outputs and index genuinely complete; then finish once and request separately linked artifact QA. Existing code PASS does not establish actual dataset PASS."
  ]
}
```

QA JSON (`runs/multiasset-expansion/artifacts-v1.qa.task.json`):

```json
{
  "task_id": "multiasset-artifacts-v1-qa",
  "task_type": "independent_multiasset_completed_dataset_review",
  "owner": "qa",
  "worktree": "/home/linde/Desktop/crypto-predictor/.worktrees/router-qa",
  "components": ["docs/QA_MULTIASSET_ARTIFACTS.md"],
  "review_of": "multiasset-artifacts-v1",
  "risk": "high",
  "hazards": ["temporal_leakage", "label_availability", "data_integrity", "missingness", "provenance", "final_holdout"],
  "complexity": "complex",
  "testability": "mixed",
  "gpu": false,
  "objective": "Independently audit completed raw/source/store artifacts through the producer frozen docs index. Rehash the full external transitive graph and verify dataset semantics, chronology, fitted preprocessing and populated sampling. Own only the QA report; no network, artifact writes, GPU, training, final-holdout use or old-task mutation.",
  "acceptance": [
    "Verify every indexed artifact and referenced payload independently; reconcile plan, product identities, registry, HTTP budget/failures, raw page/sidecar scope and immutable source/store completion. Report exact hashes and checked scope.",
    "Independently check causal partitions, missingness/exclusions, matured labels, fit-only preprocessing/scales, source-data identity, layout and populated balanced sampling. Any leakage or invalid completion blocks PASS.",
    "Confirm sole-supervisor ownership and preserved old failures. Report limitations, requested/observed identity, commands/results and exact producer/index revision. No predictive-performance or dataset-PASS claim from synthetic tests."
  ]
}
```

## Commands and real lifecycle

Use the main repository cwd and its current CPU environment. Every command below
uses the existing scoped config and shared state. Run prepare only after all
dependencies are independently approved/current and a worktree/worker slot is free.

```bash
cd /home/linde/Desktop/crypto-predictor
ROOT=/home/linde/Desktop/crypto-predictor
ROUTER_PYTHON="$ROOT/.venv/bin/python"
"$ROUTER_PYTHON" -m crypto_predictor.task_router --config "$ROOT/runs/ltc-highres/scoped-config.json" --state-dir "$ROOT/runs/task-router" prepare --task "$ROOT/runs/multiasset-expansion/artifacts-v1.task.json"
```

Consume the returned effective handoff through Codex delegation. Then use the
actual new canonical agent ID and genuine runtime JSONL path (never the template
tokens literally):

```bash
"$ROUTER_PYTHON" -m crypto_predictor.task_router --config "$ROOT/runs/ltc-highres/scoped-config.json" --state-dir "$ROOT/runs/task-router" invocation --task-id multiasset-artifacts-v1 --agent-id ACTUAL_PRODUCER_AGENT_ID --runtime-path ACTUAL_PRODUCER_JSONL
```

The producer may launch the separately authorized background supervisor and
return a pending handoff while its router task remains invoked. No keepalive or
ten-hour agent turn is needed. The overseer can later execute existing root CLI
finish after verifying terminal success and the final index. The reservation
continues to consume its worktree and router worker slot while invoked. Do not
reuse its agent/worktree for another task or prematurely mark it implemented.
After a crash, preserve the pending/failure evidence and take a genuine failure
or continuation boundary; do not fabricate a successful terminal receipt.

Only after complete artifacts and final index:

```bash
"$ROUTER_PYTHON" -m crypto_predictor.task_router --config "$ROOT/runs/ltc-highres/scoped-config.json" --state-dir "$ROOT/runs/task-router" finish --task-id multiasset-artifacts-v1 --evidence 'Complete twelve-product raw/source/store graph and final index verified; terminal receipt and exact evidence linked in index; independent QA pending'
"$ROUTER_PYTHON" -m crypto_predictor.task_router --config "$ROOT/runs/ltc-highres/scoped-config.json" --state-dir "$ROOT/runs/task-router" prepare --task "$ROOT/runs/multiasset-expansion/artifacts-v1.qa.task.json"
```

Consume the distinct QA handoff, record actual runtime, then review only the
reserved report. Do not edit that report after PASS without renewed review.

```bash
"$ROUTER_PYTHON" -m crypto_predictor.task_router --config "$ROOT/runs/ltc-highres/scoped-config.json" --state-dir "$ROOT/runs/task-router" invocation --task-id multiasset-artifacts-v1-qa --agent-id ACTUAL_QA_AGENT_ID --runtime-path ACTUAL_QA_JSONL
"$ROUTER_PYTHON" -m crypto_predictor.task_router --config "$ROOT/runs/ltc-highres/scoped-config.json" --state-dir "$ROOT/runs/task-router" review --qa-id multiasset-artifacts-v1-qa --report docs/QA_MULTIASSET_ARTIFACTS.md
"$ROUTER_PYTHON" -m crypto_predictor.task_router --config "$ROOT/runs/ltc-highres/scoped-config.json" --state-dir "$ROOT/runs/task-router" status --task-id multiasset-artifacts-v1
```

## Evidence, current blockers and verification

Source evidence in the main repository:

- `routing_contracts.py:61-75`: protected artifact components are deliberately rejected.
- `routing_policy.py:238-260`: owned paths reject aliases, escapes and protected internals.
- `task_router.py:152-178`: exact owned snapshot; Git-visible change checks exclude ignored artifacts.
- `task_router.py:328-367`: dependencies require current approval; linked QA requires implemented producer; approval does not traverse external index targets.
- `task_router.py:540-550`: finish accepts an active prepared/invoked task; no live agent keepalive requirement.
- `task_router.py:570-605`: distinct observed QA, owned report, unchanged producer snapshot and fresh guards; approval freezes only the declared snapshot/report.
- `multiasset_ingestion.py:53-108,130-166`: narrow immutable-manifest, HTTP-budget and cache-write locks.
- `multiasset_ingestion.py:290-307`: complete contiguous page coverage, identity/registry/version validation and `_read_entry` raw verification.
- `multiasset_store.py:107-154,197-243`: immutable destination, explicit insufficient status and hash/schema-checked store loader.
- Existing `approved_pipeline_v2.py`: fixed colliding phase logs and no whole-supervisor lock; do not reuse unchanged.

Read-only status commands succeeded during this investigation:
`multiasset-store-v1` is verified/currently independently approved.
`multiasset-acquisition-v1` is verified but `approval_invalidated:true` and
`independently_approved:false`. The overseer confirms this is expected relevant-edit
invalidation: the active reliability worker changes the same data-worktree source
paths. The old approval remains historical evidence for its frozen reviewed
version, not current approval for the changed code. Do not restore files under
that worker, reopen the old task, or rewrite its ledger. The new artifact task
therefore depends on `multiasset-reliability-v1`, which supersedes the relevant
ingestion code after its own independent code PASS, and unchanged
`multiasset-store-v1`. Do not declare the invalidated old acquisition task as a
current dependency. Reliability must complete independent QA before artifact-task
admission or data dispatch. No lifecycle defect is established.

Prior registration failures remain unchanged: the first saved failed-job audit
route says `QA must be a separate linked task`; the corrected linkage says
`QA requires a completed implementation to review`. They are distinct from the
saved TLS acquisition failure and do not establish any dataset approval.

Runtime registration for this investigation succeeded: requested and observed
`gpt-6.1-sol`, medium reasoning, distinct canonical agent ID recorded in shared
router state. No provider call was made by this investigation. The two embedded
task templates were parsed with the current `Task.parse`; this validates schema,
not future policy admission, account capacity, output completeness or QA PASS.
The initial QA-template parse rejected one 241-character acceptance string;
shortening it within the existing 240-character limit resolved the failure.
QA has no redundant normal dependency on its producer: `review_of` supplies the
implemented-producer gate. A policy dry run checked both templates with explicit
hypothetical future completed dependencies and a free worker slot, plus negative
checks for a missing dependency and a current overlapping assignment. This is
policy-shape verification only, not actual admission or a claim that future
dependencies are already approved. Exact templates were saved as ignored task
metadata at the paths above at the overseer's request.
No tests were rerun for this report-only change. Shared STATUS remains overseer-owned.
