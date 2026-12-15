# Retry fixture correction review

Outcome: **PASS**, limited to the retry helper signature/propagation and its two
advanced retry call sites in the final producer file. The required focused rerun
of those two tests remains outstanding; this report does not claim they passed.

Independent reviewer: `/root/inventory_patch_qa`; correction author: `/root`.
Review task `retry-fixture-review` is linked to `retry-fixture-correction`.
Report ownership was reserved before writing; signed records are in the main
workspace's ignored `runs/execution-milestone/routing-completion/fixture-correction/`.

Reviewed final file:
`.worktrees/router-systems/tests/test_task_router.py`, SHA256
`13f9627eecde4c5d946eb21d2d42ffe5ccf8304cc02a981e6c309359f8fca5a6`.
The older file in the reviewer worktree was not treated as the final producer.

The integrated run reported by the overseer was 106 passing checks and two
failures: the advanced retry call sites supplied `complexity='complex'`, but
`failed_once` had not accepted that argument. The correction adds
`complexity='simple'` to the helper signature and passes the value to `record`.
Existing callers retain simple complexity. Both advanced retry tests explicitly
pass complex complexity and retain their original assertions: advanced first
execution rejects blind upgrade/retry, while new evidence permits a bounded
advanced retry. The correction establishes capability independently from
critical consequence risk without weakening retry assertions.

Read-only checks, run from `.worktrees/router-qa` on 2026-10-13:

```sh
rg -n -A 30 -B 3 'def failed_once|def test_failed_advanced' /home/linde/Desktop/crypto-predictor/.worktrees/router-systems/tests/test_task_router.py
sha256sum /home/linde/Desktop/crypto-predictor/.worktrees/router-systems/tests/test_task_router.py
```

Both commands exited 0. The inspection confirmed signature, propagation and
both complex call sites; the hash matched the announced final producer hash.
No test suite or broader audit was rerun. The original exact production review
in [QA_ROUTING_COMPLETION.md](QA_ROUTING_COMPLETION.md) is retained; its four
production hashes are unchanged according to the overseer's correction brief.
The reported 106 passing integrated checks were reused without independently
rerunning or claiming a complete passing suite.

This linked correction task routes at standard execution and standard QA under
ordinary policy 6 (`fallback:live_disabled`); it needs no tier exception.
Requested/observed reviewer identity remains `gpt-6.1-sol/medium`, standard.
Only this report was written. No source edits, paid calls, network, GPU,
prediction, live orders or Git writes occurred. Relevant edits to the reviewed
fixture bytes require renewed review. Promotion still requires the separately
assigned rerun of the two previously failing tests.
