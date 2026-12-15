# Independent structured DNS capability review

Outcome: **PASS** for the six exact candidate files below, before promotion.
Review date: 2026-10-12. Producer: `structured-dns-design`; reviewer task:
`structured-dns-qa`; reviewer agent: `/root/structured_dns_independent_qa`.
Requested identity is `gpt-6-astra` / `high`. Actual identity must be recorded
from runtime metadata by the overseer; the requested route is not observation.

The candidate in `.worktrees/router-model` was compared byte for byte with the
six copies in `.worktrees/router-qa` both before and after verification. This
review includes the overseer-owned contract and policy-5 configuration, not
only the four worker-owned files. No candidate implementation was edited by QA.

## Findings

No blocking findings in this bounded implementation. The low-risk exception is
bound to a parsed `inspect_dns` operation with one hostname, a systems owner,
no writable components, no subtasks, no GPU, and no QA impersonation. Extra
operation actions, arbitrary code/tools/commands, paths/addresses substituted
for hostnames, and unimplemented security operations fail closed. Direct
dataclass construction is reparsed at admission. Missing optional registry
entries block operations while retaining compatibility with ordinary tasks.

The helper produces no agent handoff for operations. General invocation and
freeform finish are rejected. Execution accepts a task ID, loads its signed
reservation, reapplies current guards/configuration digest/version/model
availability, and only then executes the source whose exact bytes passed the
configured SHA-256 check. Tests exercise changed source/configuration,
tampered task state, resource mixing, unavailable models, stale reservations,
and a file change after hashing. The child receives only the fixed interpreter
arguments `-I -S -c <audited source> <hostname>`, an empty environment, `/` as its
working directory, no shell, and a five-second timeout. The audited source
imports only `json`, `socket`, and `sys`; its sole diagnostic is
`socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)` with bounded public
output. Freeform prose is not executed, including adversarial prose appended
to an otherwise valid structured DNS request.

Manual, cache, mocked provider, no-key fallback, and unauthorized-provider
fallback recommendations all pass the same final guards. An independent test
revokes the capability after initial preflight and confirms all five paths are
blocked by final admission. Linked independent QA retains the inherited
critical floor and Astra/high selection, and blocks when the required model
is unavailable. Runtime identity remains distinct from requested identity.

Ordinary prose keeps the previous conservative keyword policy. AST comparisons
against active main confirmed `_SEMANTIC_HAZARDS`, `_COMPONENT_HAZARDS`, and
`_HAZARD_RISK` are identical. All six earlier mixed-prose examples remain
critical without an operation. Explicit risk/hazards and complexity are
retained. No new prose parser was introduced. Omitting `operation` when it is
None preserves legacy serialized task bytes and policy-4 normalized cache keys;
the policy-5 namespace intentionally produces different keys. Two failed
operation attempts remain recorded and prevent an attempt-count reset.

## Verification and limits

From `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`:

```sh
/home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_structured_dns_qa.py tests/test_structured_dns.py tests/test_routing_contracts.py tests/test_routing_policy.py tests/test_task_router.py tests/test_routing_provider.py tests/test_task_brief.py
```

Exit 0: **279 passed in 8.03s**, including 32 newly authored independent checks.
Full log: `runs/structured-dns-qa/tests.log`. Exact candidate manifest:
`runs/structured-dns-qa/manifest.json` in the QA worktree. The focused suite
uses temporary fixture repositories, mocked DNS and mocked provider paths.
There were no live DNS lookups, paid calls, inventory edits, GPU jobs, real
orders, or research-suite runs. No predictive-performance claim is made.

Subprocess construction, timeout handling and exact-source binding were tested
with a mocked child; actual resolver/network operation was deliberately not
tested. System Python and the host resolver remain trusted runtime components.
Operation success is reported as `operation_completed`, with
`independently_approved: false`; it does not promote a research experiment.
Prior failed production task records were not reset or modified by this review.

The overseer must record this independent result through the existing review
lifecycle before integration. Promotion may then change the active policy
namespace from 4 to the reviewed 5. A current-policy attestation is separate
from this candidate code review. Any subsequent relevant source/configuration
changes invalidate this exact-byte PASS and require renewed affected review.

## Frozen candidate hashes

| Path | SHA-256 |
| --- | --- |
| `crypto_predictor/routing_contracts.py` | `bca99bfd83273b3ed15b994b940953a4531a8d9bc761ff7c018b8132b8495d8c` |
| `config/task_router.json` | `fefa7712a8e10d24de42ddb3b55d8b6b7cb47202cfc1a28518ddcc670ce1ee48` |
| `crypto_predictor/diagnostic_operations.py` | `90c733d981385e7ca5b37758d60b0f0690f6ead65a5cdc860a1cfb89d13f0470` |
| `crypto_predictor/routing_policy.py` | `bc0082ed484cc111d3cd5f058c1301c312d913312b01399b02084cb93ba5eac8` |
| `crypto_predictor/task_router.py` | `ef37e13ff0855e4e5fe032dffa611e77cdd11f01861d6cfe4109436060a78b4b` |
| `tests/test_structured_dns.py` | `517de9869e9adef612cbdbfa880071a59847a204e288cf7c4c7eae041a379390` |
