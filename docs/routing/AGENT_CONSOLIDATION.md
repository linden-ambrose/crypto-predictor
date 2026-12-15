# Final agent-system consolidation

Outcome: complete for the bounded seven-file scope; independent QA PASS and formal gate registered. Research/GPU remain paused.

Changes: signed task-local inventory envelopes preserve matching-client catalog or explicitly partial runtime pairs; source/capture times, integrity and client checks fail closed. Shared account cache is not treated as stable. Timestamped runtime observations survive later continuation turns. Version-only files establish version, never model availability or quota. Host version capture uses atomic writes. Route records synchronize requested and observed identity. Compact briefs and persistent instructions require routing at assignment boundaries, fresh contexts, report registration and completion-driven coordination. No automatic spawn interception.

The cache overwrite is a shared single-file/client-version race; exact external writer/process is not established. Partial fallback previously re-read the latest runtime turn, so its timestamp equality check could discard valid earlier proofs. Current snapshots freeze validated evidence, but never imply remaining account quota. No custom agent definition was configured in this project; concurrency remains four workers.

| Task | Source / recommendation | Actual requested and confirmed | Start / end UTC | Outcome |
|---|---|---|---|---|
| worker | glide: standard/systems/single/none | gpt-6.1-sol / gpt-6.1-sol, medium | 2026-10-13T16:56:31.234Z / 2026-10-13T17:01:42.865Z | 97 focused PASS |
| reviewer | glide: standard/qa/single/none | gpt-6.1-sol / gpt-6.1-sol, medium | 2026-10-13T17:13:09.154Z / 2026-10-13T17:16:42.705Z | 97 focused + 6 adversarial PASS |

Developer tier stayed standard. Critical QA floor remains logically advanced; the user authorized one STANDARD reviewer for this exact milestone. The task-local signed exception binds producer hashes and identities and records the actual standard reviewer; it is bookkeeping, not a permission/floor override. Global mapping/configuration was not changed. The scoped review configuration is retained for audit, not future permission. No advanced developer recommendation was downgraded.

Two genuine HTTP200 decisions were necessary implementation/review routes, not smoke tests. No HTTP retries; 2/3 attempts used, authorization now closed. Raw provider counts: input1691+1303, output0+0, reported total2060+1666. Derived totals remain1691 and1303. Both accounting warnings retained; cost unknown. Prior live end-to-end/schema/credential evidence reused.

| Measured scope | Total input | Cached subset | Uncached | Output |
|---|---:|---:|---:|---:|
| overseer (partial) | 3448350 | 3418624 | 29726 | 17101 |
| worker | 906030 | 857344 | 48686 | 9240 |
| reviewer | 1079791 | 1016576 | 63215 | 6470 |

Overseer counters are a partial post-inspection delta ending before final integration/reporting; full milestone usage remains unknown. Fresh child counters are per-thread cumulative totals, not summed with per-turn values. Reasoning is included in output. Each child has one logical turn-context record; model-request turns are not reliably established by repeated counter events. No aggregate full-task cost or savings claim. Worker then dependent QA: parallel overlap not applicable; no extra independent task invented.

Failures retained: one preflight task-field length correction and one inventory/QA-tier preflight block (zero HTTP); two orchestration script syntax failures before tool execution; one QA ignored-fixture correction and one corrected historical-snapshot inspection assumption. No product correction. An optional guard sample had91PASS/1FAIL, reproduced on unchanged baseline: test_task_brief gives new failure evidence with attempts0, correctly triggering clarify. The current focused scope is green; the broader suite is not claimed fully green.

Verification: worker97 targeted checks; independent97 targeted and6 adversarial checks. Counts overlap, not a unique aggregate. Provider/risk/permission code and global model map unchanged. Exact integrated hashes match the formally approved scope in integrated-hashes.json and docs/routing/QA_AGENT_CONSOLIDATION.md.

Reproduce focused offline checks: `.venv/bin/python -m pytest -q tests/test_task_router.py tests/test_runtime_capabilities.py tests/test_routing_inventory_snapshot.py`. Do not run another live smoke. Normal prepare remains live_disabled without new explicit authorization.

Remaining limitations: known advanced quota constraint and unknown remaining quota; foreign-client or stale full catalog can establish only partial observed pairs or block a required tier; no universal spawn interception; inconsistent provider billing; pre-existing invalid brief test fixture. Inventory unknown, supported pairs and quota exhaustion are distinct. No new optimization cycle is proposed. Resume only the research task explicitly requested by the user.

Evidence: `runs/agent-consolidation/{state,scope.json,implementation.route.json,review.route.json,implementation.confirmed.json,review.identity.json,signed-review-exception.json,live-budget.json,integrated-hashes.json,usage.json}` and producer/reviewer focused logs.
