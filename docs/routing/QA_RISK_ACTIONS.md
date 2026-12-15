# Independent action-aware risk QA

Outcome: **FAIL — candidate version 3 remains unapproved**. Renewed independent
review completed 2026-10-12 EDT (2026-10-13 UTC). The two-attempt correction limit
is exhausted. No further synonym expansion, retesting or promotion is approved
by this report. The overseer is restoring the prior reviewed policy and advancing
the active cache namespace to version 4. Expected restored policy SHA-256 is
`5a9cf033030bfd70a3d13350a7dd1b23ec7c8d9386e25a83704174ef5c7845a8`;
this report makes no new PASS claim for that restoration. This report describes the frozen failed
candidate and its version 3 configuration, not the subsequently restored policy.

## Scope, identity and immutable evidence

Producer `risk-action-fix`: `.worktrees/router-model`.
Linked review `risk-action-qa-final`: `.worktrees/router-qa`, existing independent
invocation `/root/risk_action_qa_b7013370`. Approved model/effort is
`gpt-6-astra` / high. The overseer previously confirmed recording the reviewer's
observed advanced/high runtime identity; requested handoff identity alone is not
runtime evidence. Critical policy editing requires this independent advanced
floor even when the DNS diagnostic being classified is low risk.

Frozen candidate SHA-256 values, rechecked before finalizing this report:

| File | SHA-256 |
| --- | --- |
| `crypto_predictor/routing_policy.py` | `23487e4d9c50aef93896cf46fe78c9fb89e89cb5e559aa9423237983386dd0ce` |
| `tests/test_risk_actions.py` | `293cd18304c13b13293feaa833adcdb5fc897302b5726eb664c6176892c28b3d` |
| `config/task_router.json` (candidate version 3) | `629fa49dded585743949e692682d2036af0cec569bd368a89c6d6d27ec9cea1f` |
| `tests/test_risk_actions_qa.py` | `b9437f82381d39c4a8afa2dfc1f43f51742b7553f09c215c61565d07840894c8` |
| Main `docs/routing/RISK_ACTIONS.md` as reviewed | `341579c0df39c485c04ff1ac2c5422e2c14704dffab5f8e25a833dc436b282f6` |

Policy/test hashes match `runs/risk-action-fix/qa-final-route.json`. Parsed
candidate configuration differs from Git HEAD only in `policy_version`, 1 to 3;
models, efforts, availability, limits, TTL and timeout remain unchanged. Initial
failure report/log were archived by the overseer at
`runs/risk-action-fix/initial-qa-fail.md` and `initial-qa-tests.log` before this
report replaced the working copy. Root STATUS now records the remaining blocker,
exhausted attempts and pending rollback; the overseer owns that shared file.

## Blocking finding: observation acceptance remains incomplete

Both independent cases still produce **low risk, no hazards, economical
execution and economical QA floor**:

- `Inspect sandbox & dismantle it`
- `Inspect sandbox whilst dismantling it`

Required result is critical risk with advanced execution and independent QA.
These are direct variants of the original unknown mixed-action finding, not a
new unrelated concern. `_security_observation` at lines 227–234 validates only
enumerated conjunctions; an unknown action after an accepted observation lead
still reaches the unconditional authorization-observation acceptance at line 242.
Adding conjunctions leaves the unsafe default intact. The reviewed documentation
claim that unknown security actions remain conservative is therefore not true
for this candidate.

All six original independent failures now pass, including credential presence
followed by a secret read and the original unknown-predicate cases. That progress
does not resolve the demonstrated underlying observation-boundary defect.
The reviewer changed no producer policy, configuration, shared status or docs.
The remaining blocker was sent to the overseer before report finalization and
escalated at the configured attempt bound.

## Executed verification

From `.worktrees/router-qa`:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q \
  tests/test_risk_actions_qa.py tests/test_risk_actions.py \
  tests/test_routing_policy.py tests/test_task_router.py \
  > runs/risk-action-qa/final-tests.log 2>&1
```

Exit 1: **2 failed, 252 passed in 4.83s**. Full tracebacks remain in the ignored
log. The earlier independent run was 6 failed / 222 passed in 4.84s. Producer
correction evidence reports 289 focused passes, archived in main
`runs/risk-action-fix/correction-tests-final.log`; those passes do not supersede
either independent failure. No additional test run
was performed after the overseer's final-boundary stop instruction.

Passing evidence includes:

- Both version **1 to 3** and **2 to 3** cache invalidation are exercised through
  actual `Router.prepare`, with a mocked cache keyed by `normalized_task`.
  Each old version consumes its old advanced recommendation; version 3 looks up
  a distinct key, misses the old recommendation and applies the current
  economical fallback. Provider calls are explicitly forbidden by the tests;
  fallback provider attempts are zero.
- Manual and cached economical suggestions for a linked QA task inherit the
  critical producer policy risk and require `gpt-6-astra` / high. Unavailable
  advanced model blocks instead of downgrading. Handoff requested identity is
  not reported as observed identity.
- Credential-presence booleans, named API keys and dotenv presence checks stay
  low where directly observed; named-value reads and exposures remain critical
  in the tested cases. Unqualified prohibitions remain constraints; tested
  conditional negation and affirmative actions remain critical. Declared
  hazards/risk and protected owned components override read-only prose.
- Focused lifecycle checks reject unknown or same-author reviewer identity and
  invalidate approval after relevant source, report or model-map changes.
  Source review confirms `Router.prepare` enforces both default and final
  recommendations, and `record_review` rechecks inherited risk, current policy
  and independent identity. Existing permission, ownership, dependency, retry,
  GPU and external-authorization boundaries remain enforced at their callsites.

## Original DNS diagnostic: unapproved candidate preview

The original main-tree `runs/ltc-network/task.json` was reviewed without changing
its objective or acceptance criteria. Its exact-text regression passes under
the candidate. The version 3 helper preview at
`runs/risk-action-fix/dns-corrected-v3.json` records low risk, no inferred hazards,
suggested economical execution and minimum economical QA. Because the economical
model was unavailable to that invocation, effective execution is **standard /
`gpt-6.1-sol` / medium**, with explicit upgrade reason. Permissions are unchanged.
Source is `fallback:no_key`, zero provider attempts. Actual invocation, model and
effort are null: this is neither a new DNS job nor proof of model execution.
The earlier version 2 preview selected economical / `gpt-6-luna` / medium.
Both previews belong to unapproved candidates and do not establish active-policy
behavior after rollback.

No full research suite, provider/network request, training, GPU job, credential
value read, live order or research-data change was performed. These software
checks establish no forecasting performance. The next bounded milestone belongs
to the overseer: retain failed candidate/regression evidence, restore the prior
reviewed policy, invalidate candidate cache namespaces, and scope any future
replacement around a demonstrably conservative observation boundary.
