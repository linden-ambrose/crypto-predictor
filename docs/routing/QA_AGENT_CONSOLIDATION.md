# Independent agent-system consolidation review

Outcome: **PASS for the frozen narrow scope below**. No blocking candidate defect or expanded permission/risk/provider scope found. This is **STANDARD review under the user's explicit one-milestone exception**, not advanced review. Existing research/GPU work remains outside this review.

Producer `agent-system-consolidation`, author `/root/agent_system_consolidation_eb40ccf9`, owns the seven changed files in `.worktrees/router-systems`. Separately routed QA `agent-system-consolidation-review`, distinct reviewer `/root/agent_system_consolidation_review_7a6d62a8`, owns only this report in `.worktrees/router-qa`. The unchanged existing task-router test file is included as a frozen dependency.

| Frozen path | SHA256 |
| --- | --- |
| `crypto_predictor/task_router.py` | `12da353eeae68c12f1b19c185f7787782035a936bb73b78b98bca4d27f560c3a` |
| `scripts/capture_codex_capabilities.py` | `a2d8343640606c9b7961abfb9d2c99956b040c9a09f977e9897819beaa3c1508` |
| `tests/test_runtime_capabilities.py` | `f0f0c8a0ae6bd45aa9d63e5bfad951b5488b218e2bd727fe361cd4b53faa7040` |
| `tests/test_routing_inventory_snapshot.py` | `4cf9b8a41dcdc3d5b148213040022a70bd8b8792df2cfa09096ccf7a13f0ede7` |
| `AGENTS.md` | `b2e00646356e24119ba24cd74126a939633928d1e38931732e2f33b995e852af` |
| `docs/WORKFLOW.md` | `1cab5b09e669bca33e32755d9feadb68209ce990bcbc792156b38ba350813f44` |
| `docs/routing/USAGE.md` | `d7dd0b53f4b5ed7ec722b417764023346a427c0bc910561e61785c40cc4a6d7e` |
| `tests/test_task_router.py` | `1853b75503b0c31b23a7eae9f408b43fc68c58c12305cf700bae85cd4e78ef2d` |

All hashes independently match the producer and QA candidate copies. Exact source diffs against main were inspected. `routing_policy.py`, `routing_provider.py`, `routing_contracts.py`, global `config/task_router.json` and `runtime_capabilities.py` independently match main byte-for-byte. Their policy/provider/contracts/config hashes also match the frozen reviewed revision in [QA_GLIDE_ESCALATION.md](QA_GLIDE_ESCALATION.md); runtime dependency matches [QA_INVENTORY_INTEGRATION.md](QA_INVENTORY_INTEGRATION.md). No guard weakening was found.

## Findings and evidence

Task-local inventory captures source bytes once, derives matching-client catalog or independently checked partial runtime pairs, records source/capture timestamps and hashes, and atomically signs the snapshot with the existing private ledger key. Reuse verifies signature, task, schema, current client, freshness and model/effort pairs while tolerating global cache replacement and request-process reopen. Invalid/expired snapshots block instead of silently refreshing. UTC stale/future evidence, wrong client, host-version-only artifacts, invalid provenance/pairs, unsigned tampering and symlinks block; quota stays unknown. Initial runtime proof capture selects its exact turn timestamp, rejects ambiguity and preserves historical evidence after continuations. Signed reuse deliberately validates the captured evidence rather than rereading a mutable session/cache; HMAC is not protection from an owner possessing its key.

Host capture remains one explicit host-terminal `codex --version` call, refuses runtime selectors, inherits stderr, emits version-only fields and atomically replaces its artifact; injected replacement failure preserves old bytes and removes temporary output. Invocation/observation synchronize requested/observed identity into the signed route record. Compact briefs retain role, objective, ownership, worktree, acceptance, dependencies, route, status, QA links, applicable instructions, financial/GPU/permission constraints and result format. Documentation consistently requires router admission, effective handoff and runtime observation at meaningful boundaries, with explicit deviations and unchanged-scope continuation reuse. No automatic spawn interception is claimed.

The review-exception method binds linked task IDs, unchanged producer snapshot and current requested/observed identities. It records bookkeeping; admission/final-review checks remain unchanged. Independent adversarial testing confirms it cannot permit unapproved actual reviewer identity.

Independently verified main `runs/agent-consolidation/state/state.json` HMAC, both signed route records' synchronized invocation fields, the review task's signed matching-client seven-model catalog snapshot (`0.162.1`, quota unknown), and signed exception equality with `signed-review-exception.json`. The producer began before this new snapshot mechanism; its historical assignment has no task-local inventory file. An initial inspection assumption that both assignments had new snapshots produced FileNotFoundError; corrected inspection verifies the actual review snapshot without inventing historical evidence.

## Checks, failures and reuse

Own focused command, QA worktree:
`PYTHONDONTWRITEBYTECODE=1 /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_task_router.py tests/test_runtime_capabilities.py tests/test_routing_inventory_snapshot.py`
Result **97 passed, exit 0**, `runs/agent-consolidation/qa-focused.log`.

Own extra command:
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests:. /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q -p no:cacheprovider runs/agent-consolidation/test_qa_adversarial.py`
Final **6 passed, exit 0**, `qa-adversarial-corrected.log`: future/old capture, source newer than capture, catalog with runtime proofs, complete valid brief and exception identity rejection. Initial **5 passed/1 failed**, preserved `qa-adversarial.log`, was a QA fixture mistake: `qa.md` instead of owned `review.md`, and a replacement model accidentally equal to the approved cheap model. Only the ignored QA fixture was corrected; production was untouched.

Inspected and reused producer **97 PASS**, plus **91 PASS/1 FAIL** guard/inventory/brief run and unchanged-main baseline reproduction in producer `systems-tests.log`, `systems-guards.log`, `systems-baseline-brief.log`. Failure remains `test_brief_retains_scope_evidence_constraints_and_fresh_execution`: unresolved failure evidence requires clarify before starting. The identical baseline rejects it; this invalid fixture is not a consolidation regression and was not fixed by weakening policy. Valid-input mandatory brief checks pass independently above. This report does not claim a fully green broader suite.

Reuse unchanged provider/final-live evidence in [QA_GLIDE_ESCALATION.md](QA_GLIDE_ESCALATION.md) and [QA_GLIDE_LIVE_NONE.md](QA_GLIDE_LIVE_NONE.md); no provider suite or HTTP repeated. Stored current `live-budget.json` records two HTTP-200 requests under limit three, no retry, implementation `standard/systems/single/none` and review `standard/qa/single/none`, source glide. Accounting warnings remain inconsistent usage and unverified cost, not savings. Current provider artifacts were read without accessing credentials or exposing private response bodies.

## Identity, exception and limits

Requested and independently metadata-confirmed actual reviewer: `gpt-6.1-sol` / `medium`, client `0.162.1`, session `01a13640-ee75-79c3-99e9-c69619bbb395`, observed turn `2026-10-13T17:13:09.154Z`. Producer is distinct, requested/recorded actual `gpt-6.1-sol` / `medium`, session `01a13631-b5ea-7ec2-bf5f-589bbea435ba`. Main `review.identity.json`, `implementation.confirmed.json`, signed state and refreshed exception provide evidence; saved pre-invocation route nulls are not current identity.

Current guards infer critical provenance/authorization risk and logical advanced execution/QA floors. User explicitly authorized this narrow STANDARD review because advanced account access was limited; the task-local mapping names `1-consolidation-standard-review-exception`. The global model-map/floors are unchanged. Signed exception records this authorized actual-tier discrepancy and never grants permissions or bypasses enforcement.

No HTTP request, nested Codex client, broad suite, GPU job, forecast or live order was performed by QA. No predictive result, complete entitlement or quota/cost claim is made. The pre-existing invalid brief fixture remains a known limitation outside candidate correctness. Later relevant bytes/config/report edits require renewed affected review; overseer owns status, integration and formal gate recording.
