# QA: pair preflight revision v2, attempt 2 (multiasset-pair-preflight-revision-v2-qa3)

Reviewer: independent `qa` agent `ae61f15f6c16bb557`. This agent is distinct from producer `a03c353af7fc5b0f9` and from reviewers `a893a80c493ef6903` and `abc61efcd2cf46ef0`. No GPU work, routing writes (only `status`), producer edits or commits were made.

## Outcome: PASS_WITH_CONDITIONS
QA2 findings 1 and 3 are fixed. The conditions are overseer steps; none needs a producer edit.

## Frozen bytes (verified; identical in `.worktrees/multiasset-preflight-rev`)
- crypto_predictor/pair_preflight.py `ee312e28bf0ef465349035400ec6a7512c3fdef9a6b1848372afd39e7a98136b`
- scripts/pair_preflight.py `b7cb759410e97808fc6283a76c48986f0e08509be3f76aa6f8e93724d7a05f22`
- tests/test_pair_preflight.py `229b3be643d8787b62a1b84cb3f6280a11a73b4c81d00a71ca5396f23c2b6ac1`
- docs/ASSET_SET_PAIR_PILOT_PROPOSAL.md `d476ec218af668778c44c987fc9918cf28e42b1e2813ddda68de4ede490d4cb5`
- runs/ltc-highres/scoped-config.json `d5f77ccc2803fa8486accdc7e3cddbcf45133770e649b9db39b3c28ad7eac0b9` (equals the bound constant)

`diff -r` against `-rev-qa2` shows changes in these three files only:
- the qa3 id;
- `SCOPED_APPROVALS` folded into `STATUS_APPROVALS`;
- `used_for`;
- `scoped_config()`;
- a single scoped `status_router()`;
- `verify_approvals` with two arguments;
- the tests.

The earlier PASSes still cover all other parts.

## Required approvals (`BYTE_BOUND_APPROVALS ∪ STATUS_APPROVALS`, plus the QA and GPU checks)
Checked with the CLI `status` (scoped, `claude_code`) and in-process against the real ledger. The in-process check used the exact `status_router()` and `host_router()` (ApprovedHostRouter) that the runner builds, plus a default Router for comparison.

| task | runner routers | default |
|---|---|---|
| -code-v1, multiasset-sync-adapter-v1, asset-set-{model,probe-code,checkpointed,memory-probe-code,allocation-code}-v1 | approved | invalidated |
| **-revision-v2** | implemented, not approved | same |
| **-revision-v2-qa3** (must be `verified`) | invoked (this agent) | same |
| **-gpu-v1** (must be `invoked` by the operator) | absent | absent |

The last three are expected to close via C1 and C3.

## Findings
1. **Info (QA2 finding 1 fixed).** A single scoped router now judges every approval, reviewer and invocation:
   - scripts/pair_preflight.py:256-259, :274-296, :448-450, :721;
   - crypto_predictor/pair_preflight.py:89-94.
2. **Info (QA2 finding 3 fixed).** `scoped_config()` (scripts:236-253) hashes and parses one `read_bytes`. Its semantics match `load_config`. A symlink, a changed byte or a default-config substitute is rejected.
3. **Info (tests are meaningful).** The config-faithful fake (tests:432-471) matches the real-ledger attribution I probed. The regression test (tests:617-637) rejects the default router in two places: `verify_approvals` and prepare. `launch()` stops before route, lock or process. Of 9 scratch mutations, 7 were caught:
   - default status router;
   - multiasset re-split;
   - re-read after hashing;
   - no sha check;
   - no producer distinctness;
   - pre-lock approvals skipped;
   - unscoped host router.
4. **Low (test gap that predates this revision).** Two mutations survived: removing the child under-lock `verify_approvals` (:449) and dropping the v2 requirement from `validate_gpu_task` (:302). Both lines are present and correct by reading. This does not block.
5. **Medium (launch condition).** Host `prepare` requires every listed dependency to be approved (routing_policy.py:351-353). `gpu.task.json` lists `-revision-v1`, which is invalidated under scoped, so prepare would fail with "Dependency incomplete". This happens before the lock, so it fails safe. `validate_gpu_task` requires only `{-revision-v2, -code-v1} ⊆ dependencies`.
6. **Medium (receipt-rule conflict).** The fixed paths `code-qa-receipt-v2.json`, `gpu-authorization-v2.json` and `dry-run-v2.json` (scripts:42-44, unchanged) already hold stale v1 artefacts:
   - the receipt has task `-revision-v1` / `-v1-qa`;
   - the authorization has no scoped sha and config `14b0448b…`.

   `verify_qa` and `verify_authorization` reject them, so this fails safe. AGENTS.md forbids editing receipts, so they must not be overwritten in place.
7. **Info.**
   - The v2 and qa3 ids are wired in `verify_qa` (:148) and `verify_approvals`.
   - The v2 router record's worktree and components equal `BYTE_BOUND_APPROVALS`.
   - Reviewer and producer are distinct.
   - `verify_invoked` is scoped.
   - The root checkout still has the old bytes (`0e41be70…`).

## Checks
- CPU suite (5 files): **94 passed**, 0 skipped.
- CPU dry-run `--with-double`: passed, `cuda_initialized` false, 3 arms. config `0fa7cb6615fd2e684fbea6b89a3e6e3b01a948638c2c45a0548c794e57607947`, plan `0dcdddfc07fe0405e85e19a76e66a874f5b2e2fc209eb11f55e61bc72c2ed38b`.
  - Report `/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa3-dry-run.json`, sha `b8a76c24a3e2349c38a93df7e833f1a2df595d33c2da53f6c3b0a5aff8738aae`.
  - Compared with qa2, only `used_for`, the derived shas, the sources and the paths differ. The double numerics are identical.

## Conditions (all before launch)
- C1: record this review with `review` under `--config runs/ltc-highres/scoped-config.json --client claude_code`. `status` must then show `-revision-v2` approved and `-v2-qa3` verified.
- C2: integrate the frozen bytes into the root checkout, so that the byte-bound check passes.
- C3: set `gpu.task.json` `dependencies` to exactly `-revision-v2` and `-code-v1`. Launch then prepares and invokes the GPU task.
- C4: resolve Finding 6 without overwriting. Either preserve the stale artefacts byte-for-byte under a recorded decision, or route a path bump.
- C5: write a new receipt, authorization and dry-run bound to the current config and sources, with reviewer `claude-code:7fb51195-ef91-41d0-9f45-25f60874ebc5/agent-ae61f15f6c16bb557`.
