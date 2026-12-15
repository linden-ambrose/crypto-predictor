# Independent QA: live routing verification artifacts

**Outcome: PASS for the two producer reports' scoped claims.** The artifacts accurately distinguish router fallback/mock behavior from a real hosted recommendation and do not establish that live Fastino transport works. This review covers only the two named producer reports and their linked focused-test evidence; it does not approve a live provider call or provider compatibility.

## Reviewed artifacts

- `router-model/docs/routing/LIVE_BRIEF_CHECK.md` — SHA-256 `6cbc911007801c8e601261c6be9cc0a6eca18ca1a01a183c5be2fe9543d4f96d`
- `router-model/docs/routing/LIVE_SOURCE_CHECK.md` — SHA-256 `78da42e8c2a678135d69777538125fbf5c88b7983fd9492e43da43240f1b8cfd`

Both hashes were computed from the reviewed files. The identity record reports both producer agents' requested and observed model as `gpt-6-luna`, reasoning effort `medium`; it is consistent with the handoff metadata supplied for this QA task. It records separate runtime session IDs and evidence hashes for the two producers.

## Evidence assessed

Reused the producer runs rather than rerunning unchanged focused tests. Their ignored logs show:

- `pytest -q tests/test_task_brief.py`: **3 passed**. Reviewed test bodies cover retention of objective, ownership, worktree, acceptance, prior evidence, dependencies, hazards, required instructions, temporal/holdout/no-order/permission safeguards and result format; they also cover excluding provider text and freezing QA scope.
- Three named `tests/test_task_router.py` cases: **3 passed**. Reviewed test bodies and report cover `fallback:no_key` with zero attempts and no observed invocation; `fallback:live_disabled` with a provider method replaced by a fail-if-called stub; and a mocked provider success followed by a cache hit, with exactly one mock call.

Input hashes in both reports match the producer worktrees for the relevant tests and implementation files. The compact-brief source hashes also match this QA worktree. The source-fixture test and router implementation hashes match the `router-statistics` worktree. No focused test was rerun because this review found no discrepancy requiring fresh execution.

## Findings and limits

The claims are correctly bounded: the apparent `glide` result and cache hit are synthetic fixture results, and none of these tests proves a real HTTP request succeeded, validates provider identity or schema compatibility, or measures forecasting performance. The source report expressly says no genuine provider request was made. Its no-key and no-consent outcomes are supported by the tests; the mocked-success case is not a live-selection result.

The reviewed implementation expects `model: fastino/GLiDE` in its response parser. The verified official SystemOne contract documents `response.model: glide`, so this response-value mismatch is the established adapter blocker. The official contract permits both `X-API-Key` and Bearer authentication; the implementation's Bearer header is not itself an established incompatibility. Live adapter compatibility remains unverified and hosted selection must not be claimed. This does not contradict either report, which limits its conclusion to fixture-controlled behavior. Genuine HTTP attempts remain **0**; the test's mocked `recommend` call is not an HTTP attempt.

No source or test changes were made. No network/provider call, credential or environment-file read, GPU job, or live order was performed. Financial-data safeguards, final holdout, and Phi-4 choice are outside this routing verification and remain unchanged.
