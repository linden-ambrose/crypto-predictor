# QA: pair preflight revision v2 (multiasset-pair-preflight-revision-v1-qa2)

Reviewer: independent `qa` agent, a different agent from producer `a03c353af7fc5b0f9` and from the earlier reviewer `a893a80c493ef6903`. The reviewed task is `multiasset-pair-preflight-revision-v2`. No GPU, routing writes, producer edits or commits were made.

## Outcome: FAIL

The routing change does not weaken any check, but it still fails at launch. Two required Claude-recorded approvals are routed to the default config. In the real router ledger those approvals are valid only under the scoped config. Launch would stop before the lock with the same class of error as before. The fix requires a producer edit.

## Frozen bytes (verified; identical in `.worktrees/multiasset-preflight-rev`)
- crypto_predictor/pair_preflight.py `beab73b93b8aa28806e1cac7770a625f08c6d62285e535f5a98fed0891deb4aa`
- scripts/pair_preflight.py `f2cb9034347588d1e6560a17148e16ed36147c10834ae4033d3cd7212acc484f`
- tests/test_pair_preflight.py `c4e0584c54f7f46acb25ebb41071fc9a2fa078a83223811b86b0bbacfcbf578d`
- docs/ASSET_SET_PAIR_PILOT_PROPOSAL.md `d476ec218af668778c44c987fc9918cf28e42b1e2813ddda68de4ede490d4cb5` (unchanged from the previous review)
- runs/ltc-highres/scoped-config.json `d5f77ccc2803fa8486accdc7e3cddbcf45133770e649b9db39b3c28ad7eac0b9` (equals the bound constant)

I compared these bytes with `.worktrees/multiasset-preflight-rev-qa`, the bytes from the previous review. The delta is limited to:
- the task-id retarget;
- `SCOPED_APPROVALS` and `SCOPED_ROUTER_CONFIG`;
- `scoped_config_path`, `scoped_status_router` and the host router built on the scoped config;
- a third argument to `verify_approvals`;
- the scoped-config sha in the authorization, bindings and config;
- tests.

The earlier PASS still covers every other part.

## Router status (read-only CLI `status`, `--client claude_code`; repeated with an in-process `client=None` Router, which is how `status_router()` builds it)

| task | default | scoped | recorded under |
|---|---|---|---|
| multiasset-sync-adapter-v1 | **invalidated** | approved | scoped + Claude overlay |
| asset-set-model / probe-code / checkpointed / memory-probe-code / allocation-code -v1 | invalidated | approved | scoped |
| multiasset-pair-preflight-code-v1 | **invalidated** | approved | scoped + Claude overlay |
| multiasset-pair-preflight-revision-v2 | implemented | implemented | not yet reviewed |
| ...-revision-v1-qa2 | invoked (agent abc61efcd2cf46ef0) | same | qa: does not depend on config |
| multiasset-pair-preflight-gpu-v1 | absent | absent | not prepared |

I identified the "recorded under" config by matching each approval's `policy_config_digest` against the fingerprints of default, scoped, default+overlay and scoped+overlay.

## Findings
1. **High (blocking): wrong config for the Claude-recorded approvals.** See crypto_predictor/pair_preflight.py:90-95, scripts/pair_preflight.py:249-252 and :277, and tests/test_pair_preflight.py:587 and :620. The premise in the code comment that these approvals bind to the default config is false. `multiasset-sync-adapter-v1` and `multiasset-pair-preflight-code-v1` verify only under scoped+overlay. So `verify_approvals` raises "required formal approval missing or invalidated" both before the lock (:720) and under it (:448). The tests encode the same false premise with FakeRouter, so they pass anyway. The real behaviour is checked by the status table above.
   - Fail-safe: nothing launches.
   - Fix: judge every required approval (STATUS_APPROVALS, the byte-bound approvals and the producer agent lookup) with the sha-bound scoped router. The reviewed launcher `approved_probe_once.py` does the same. Keep the config-independent qa/GPU `status` checks wherever convenient. Update `used_for` and the tests. Add a regression test that loads the real fingerprint mapping, or document a manual status check like the one above.
2. **Medium (launch condition): config for the future v2 approval.** The `review` that records the v2 approval must run under `--config runs/ltc-highres/scoped-config.json --client claude_code`. Otherwise:
   - the host `prepare` dependency check fails, because ApprovedHostRouter on scoped+overlay computes `completed` via `_approved`;
   - after Finding 1 is fixed, `verify_approvals` fails too.

   The host dependency check passes only if:
   - `multiasset-pair-preflight-code-v1` is verified under scoped (it is today);
   - `multiasset-pair-preflight-revision-v2` is verified under scoped;
   - both are listed in the GPU task's `dependencies` (already enforced by `validate_gpu_task`).
3. **Low: hash check and config load read the file separately.** `scoped_config_path()` hashes the file and `load_config` then reads it again (scripts/pair_preflight.py:236-246). The file lives in runs/, which only the operator controls, so the risk is negligible. Optional fix: parse the same bytes that were hashed.
4. **Info: reviewer distinctness is checked only against the producer.** The code (:287-293) compares the reviewer with the producer, not with the earlier reviewer. In fact qa2's agent `abc61efcd2cf46ef0` differs from both `a03c353af7fc5b0f9` and `a893a80c493ef6903`. The qa2 and v2 ids are wired correctly in `verify_qa` (:148) and `verify_approvals`. The byte-bound worktree path and components match the router task record for v2.
5. **Info: the scoped-config sha binding works.** The sha is bound into the authorization (:132), the bindings (:228) and the config (`used_for`). Tampering is rejected:
   - a substituted, wrong-sha or symlinked config raises "scoped router config changed";
   - a forged authorization sha raises "authorization differs".

   Nothing else was loosened: all prior checks, limits and pre-lock/under-lock re-verification are unchanged.

## Checks run
- CPU suite (5 files, as specified): **93 passed**.
- CPU dry-run `--with-double`: passed, `cuda_initialized` false, all 3 arms complete. config `2775e0867edf35250509149f7adfb79c4c13a8d5b261b6fa17c7a94bb79cb221`, plan `f3e4ebeb216f940b1c0bbe07ea294fe2d3b79bd940634b1edc9735f8b1475ec9`. Report `/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa2-dry-run.json`, sha `bb62938e2af5f4e207164ae85d63811a5e1401829151c9cfb9cac07153c81db5`.
- Read-only router `status` for 12 tasks under both configs, plus a digest-to-fingerprint attribution.

## Conditions to close (for a new review)
- C1: fix Finding 1, then re-verify that every required approval shows `independently_approved=true` under the router the code actually uses.
- C2: record the v2 review under the scoped config (Finding 2).
- C3: renewed independent QA of the new bytes.
