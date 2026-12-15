# Pending routing candidate independent review

Outcome: **PASS** for the exact production candidate and bounded test updates
below. No blocking production finding. Integrated focused-suite execution of
the corrected tests remains a separate required verification step; this report
does not claim those suites have run.

Reviewer `/root/inventory_patch_qa` is distinct from production/test author
`/root`. Review task `pending-routing-standard-exception-review` reserved this
report before writing; task, signed state and exception evidence are in the main
workspace's ignored `runs/execution-milestone/routing-completion/` directory.

## Exact scope

The reviewed patch is `runs/execution-milestone/pending-routing.patch`, SHA256
`479211c7e0ed0a2c26951f358a1c565bcfc3ca497502da11ef833c72378590f6`.
`cmp` confirmed each worktree production file exactly matches the corresponding
frozen candidate under `runs/execution-milestone/pending-routing/`.

| Production file | SHA256 |
| --- | --- |
| `crypto_predictor/routing_policy.py` | `df9790b44063558b539ff5b480f63e43099d0c561d889d2da4fd36185462a50c` |
| `crypto_predictor/routing_contracts.py` | `d49a6c18781b660bee794c175e7b12f764db0648611b41d52ca43151b35fde47` |
| `crypto_predictor/task_router.py` | `b241e290e21ba397cec8e9599c198d6bb8dd2f9f2eae270324396985742fce37` |
| `config/task_router.json` | `47b7a02c5cfc32970f813c2462750875ca3e0d9ad54379156d2389249823e30e` |

Read-only review also covered the final test files in `.worktrees/router-systems`:

| Test file | SHA256 |
| --- | --- |
| `tests/test_routing_policy.py` | `922e817acdac98cf23d0767e5d5b9c462cdbe10a6acc761853fa1814d83eb1cf` |
| `tests/test_task_router.py` | `f69d3a40067b6b7dbd24ecf7d89f9c54fa11584a81a8fb3967f74ce9a99f98fd` |

Baseline `diff -u` comparisons against the main workspace originals show only
five bounded expectation/fixture changes: critical developer floor becomes
standard while QA remains advanced; cached critical work has the same floors;
unauthorized live selection expects `fallback:live_disabled`; and the two
advanced retry fixtures now explicitly declare complex work. The last changes
preserve the advanced retry/no-blind-upgrade assertions by establishing advanced
execution from complexity rather than consequence risk. No test assertions about
independent QA, new evidence, retry bounds or provider attempts were removed.
The uncorrected worktree expectations are stale under the intended candidate.

## Findings

`_risk` still computes risk from the caller label plus explicit and inferred
semantic/component hazards, and its consequence-derived QA floor is unchanged.
Developer execution now starts at economical only for computed low risk;
ordinary complexity, nonmechanical testability or previous attempts raise it to
standard. Complex/ambiguous tasks and ambiguous failure evidence require
advanced capability; ambiguous deterministic fallback requires clarification.
Unknown enum values fail contract parsing. A caller's low-risk label cannot hide
router-authority or authorization hazards: those raise computed risk to critical
and retain an advanced QA floor while permitting standard bounded development.

`enforce` raises QA execution to the independent consequence floor and still
checks availability of that floor for development assignments. `_select` permits
explicit upgrades and rejects unavailable required tiers; it does not downgrade.
The candidate does not waive missing advanced QA availability in ordinary policy.

`Router.prepare` performs admission before provider selection and again for every
selected decision, including manual, cache, provider and all fallback sources.
The emitted fresh-context handoff uses the effective route's model and effort,
not the raw recommendation. Preparing a handoff does not prove actual execution;
actual identity remains unset until separately recorded runtime evidence.

With a key present and live authorization absent, selection now records
`fallback:live_disabled`, `live_not_authorized` and zero provider attempts.
Provider exceptions remain `fallback:api_error` with their actual attempt count
and failure reason. No-key fallback remains distinct. `SOURCES` includes the new
label. `normalized_task` includes policy version, and version 6 produces a
different cache fingerprint from version 5 for identical task material, so old
policy decisions are not silently reused in the new namespace.

## Checks and evidence

Ran in `.worktrees/router-qa` on 2026-10-13:

- Read the exact patch and relevant `_risk`, `_select`, `enforce`,
  `Router.prepare`/handoff, task parsing and normalization code.
- Ran four `cmp` candidate comparisons, `sha256sum`, and the two bounded
  `diff -u` test comparisons. Candidate comparisons exited 0; test diffs showed
  only the changes described above.
- Ran `PYTHONDONTWRITEBYTECODE=1 python - <<'PY'` with an independent inline
  assertion harness using actual policy and preparation functions, temporary
  state, mocked context/snapshot/project-root lookup and mocked provider calls.
  **24 assertion groups passed; exit 0**. These covered developer and QA floors
  at all four risks; ordinary/judgment/complex/ambiguous capability; ambiguous
  clarification and unknown-enum rejection; semantic and component hazard
  inference; unavailable advanced QA rejection; policy 5/6 fingerprints; and all
  six decision sources plus effective handoff model/effort. Successful execution
  made zero actual provider calls and zero Git commands.

The first harness attempt completed its policy assertions but failed at temporary
Router construction because `project_root` attempted a read-only Git lookup in
a directory without a repository (`CalledProcessError`, exit 1). The corrected
harness mocked this environmental lookup and passed. No production correction
was required; no Git write occurred in either attempt.

The prior `pending-routing-checks.json` and its `check_pending_routing.py`
harness were inspected and reused as supplementary evidence: 14 prior assertion
groups, zero actual provider requests and one mocked error attempt. They were
not rerun or misrepresented as current independent checks. Their historical
`candidate_applied:false` and ordinary advanced-review requirement reflect the
earlier candidate staging and remain historical fields.

The approved runtime helper is unchanged at SHA256
`00338ad1a7016ed285df7b6156f7957c492613b517bed1ff9cf86ab8eb691c3b`.
The previous 41 inventory checks and approved helper evidence remain applicable
to the unchanged inventory integration; this candidate's task-router change is
the separate source-label hunk. No inventory or broad audit rerun was performed.

## Exception and limits

The user explicitly authorized one-time **standard** independent review of this
exact pending candidate while Astra review was account-limited. Requested and
observed reviewer identity is `gpt-6.1-sol/medium`; current runtime metadata
confirmed session `01a13358-d33d-7e20-bb96-08a3bfbc100f`, agent
`/root/inventory_patch_qa`. This is a standard review, not advanced review.
The exception's per-ledger advanced logical slot resolves to that standard
reviewer only for this authorization. The ordinary advanced floor and global
model configuration are unchanged.

Registration used active policy 5, whose raw unauthorized recommendation labels
zero attempts as `fallback:api_error`. The recorded reason/attempt count is
`live_not_authorized`/0; no provider error or request is inferred from that old
label. The candidate corrects subsequent routing to `fallback:live_disabled`.

No paid provider calls, real Codex child, CLI operation, network, GPU, prediction,
live order, Git write or full suite was run. Temporary router state and mocked
trusted context establish bounded routing behavior, not account entitlement,
real spawn execution, predictive performance or cost savings. Only this report
was edited in the reviewer worktree. Integration must retain these exact source
bytes and reviewed test changes and complete the separately assigned focused
verification before promotion. Relevant edits require renewed review.
