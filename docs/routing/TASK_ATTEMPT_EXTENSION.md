# Signed task attempt extension

The default `max_task_attempts=2` remains unchanged. An operator can record
explicit existing consent for exactly one additional attempt for an existing
failed task with exactly its base failure budget exhausted. This mechanism
neither authorizes provider requests, permissions or GPU access nor weakens
model, ownership, concurrency or independent QA requirements.

Use the same task ID and ownership. Preserve all failure records. The operator
must already have explicit approval for this bounded retry; creating an artifact
or invoking this command cannot establish that approval by itself.

## Authorization artifact

Create a canonical, nonsymlink JSON artifact under ignored project `runs/`.
Keep it unchanged and available for the grant's lifetime. Its exact fields are:

| Field | Value |
| --- | --- |
| `version` | Integer `1` |
| `task_id` | Existing failed task ID |
| `additional_attempts` | Integer `1` |
| `explicit_consent` | Boolean `true` |
| `justification` | Bounded nonempty record of actual explicit approval |
| `task_binding` | `Router._attempt_binding(Task.parse(entry['task']))` |
| `config_digest` | `fingerprint(router.config)` |
| `failure_count` | Current base budget, normally integer `2` |
| `failures_digest` | `fingerprint(entry['failures'])` |
| `prior_invocation_digest` | `fingerprint(entry['invocation'])` |

Here `entry` is the existing task's authenticated ledger entry, read through
`router._transaction()` under the shared state lock. `fingerprint` is the existing
canonical hash from `routing_contracts`. The task binding includes the complete
validated task except its evolving failure input; it binds the task ID, owner,
worktree, components, scope, hazards and review linkage. Prior invocation must
have matching requested and observed model/effort and an agent identity.
Unknown actual identity blocks the grant. Do not hand-edit signed state.

After reviewing the artifact against the actual approval, invoke the ordinary
Router with its existing configuration and shared state directory:

```bash
.venv/bin/python -m crypto_predictor.task_router \
  --config runs/ltc-highres/scoped-config.json \
  grant-attempt-extension --task-id EXISTING_ID \
  --authorization /absolute/project/runs/bounded-consent.json
```

The API is `Router.grant_attempt_extension(task_id, authorization_path)`. It
validates the exact schema, records the full consent and its byte hash, prior
identity, configuration digest and failure prefix in the HMAC-protected ledger,
and emits the existing signed event. The transaction uses the same shared lock
and atomic state replacement as normal routing. A second grant is rejected,
including after the extra attempt fails; grants cannot stack or reset failures.
No separate signature/key mechanism or global policy change is introduced.

## Normal retry and validation

Re-admit the same task through `prepare`, consume its effective handoff, record
the actual invocation, complete it and request distinct independent QA normally.
At failure count two, fallback can recommend `retry_new_evidence` with explicitly
new evidence instead of unconditional stop. An upgrade still requires a higher
effective tier and a different supported model. Stop/clarify recommendations
retain their normal blocking behavior. Without a grant the base limit applies.

Router derives the additional allowance from authenticated state; there is no
task label or caller task field for it. Grant validation rereads the immutable
consent artifact, checks its exact bytes and content, identity, ownership, full
configuration, and unchanged original failure prefix. Live, manual and cached
recommendations share these checks before admission, as do invocation and final
review. Producer grants are checked again when QA is accepted. Observation and
successful completion also revalidate. Failed completion still records the
failure even if external consent was subsequently changed.

Extended task cache material includes a versioned `attempt_allowance_v1` entry
binding its effective limit and full grant hash. Ordinary task cache keys retain
their existing semantics. A third recorded failure exhausts the extra allowance;
all three records persist. Changes to consent, configuration or task identity
block reuse rather than silently refreshing or replacing the grant.

## Trust and verification

This is the existing same-user local-state trust boundary. HMAC detects accidental
or out-of-process state changes; a malicious account owner who can read the
private key can forge both state and consent. The artifact records an operator's
assertion of actual approval, not independent proof of user identity. Keep state,
keys, consent and run evidence out of Git. Existing event append and state replace
semantics are retained; this adds no cross-file crash-atomicity guarantee.

`tests/test_task_attempt_extension.py` exercises default exhaustion, the legitimate
third cycle, preserved failures, duplicate grants, malformed consent/grants,
changed configuration/ownership/history, artifact changes, unsigned tampering,
cross-task replay and route-source guards. CPU fixtures assert routing behavior;
they provide no predictive-performance evidence. Existing router, policy and
escalation regressions cover unchanged QA and resource restrictions.
