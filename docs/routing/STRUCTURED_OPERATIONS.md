# Validated DNS operation

Independent code/configuration review passed: QA_STRUCTURED_DNS.md. Policy
version5 publishes the exact reviewed six-file candidate; text-only task records
retain the prior conservative rule. Previous wording-parser failures and the
exhausted risk-action-fix task remain historical evidence, not reset attempts.

Only one operation is implemented:
```json
{"type":"inspect_dns","hostname":"api.exchange.coinbase.com"}
```
Attach this as optional Task.operation. Hostname is validated and canonicalized;
commands, code, paths, IP addresses, resource/tool overrides and extra fields are
rejected. The operation requires systems ownership, empty component ownership,
no subtasks/GPU/review task, and a registered audited resolver digest. Other
operation types (including security changes or secret reads) are unsupported
and blocked; ordinary source/security work remains a conservative text-only task.
The caller's label alone cannot enable the exception.

The fixed capability permits hostname resolution only. It cannot modify project
files, configuration, secrets or external application state. DNS queries can
have ordinary resolver/cache/logging effects. Existing sandbox/network checks
remain authoritative. Routing ledger bookkeeping is outside the resolver child.

Descriptions are non-executable context for typed operations: they may mention
sandbox errors/prohibited ingestion without scheduling either as an action.
Mixed structured work, file ownership or additional actions cannot use this
capability. Such work requires a separately classified ordinary task.

Every routing source validates the contract and current implementation digest.
Execution reparses the signed stored task and rechecks current guards, policy,
model-map and config digest. It takes task ID only and executes exactly the
source bytes checked against the registered SHA256, avoiding pathname races.
The child receives a fixed argument vector, isolated Python -I/-S, empty env,
no shell, and a five-second timeout. No caller code or startup hooks are executed.

Operation routes expose operation_execution, no agent handoff. Freeform agent
invocation and generic finish are rejected. Recommended/effective model and
reasoning settings remain routing metadata; DNS itself invokes no language model.
Declared risk/hazards, complexity/failure floors, independent QA minima, ownership,
concurrency, GPU controls and model availability checks remain in force.

For a newly admitted operation task from repository root:
```bash
.venv/bin/python -m crypto_predictor.task_router prepare --task runs/your-operation-task.json
.venv/bin/python -m crypto_predictor.task_router execute-operation --task-id YOUR_TASK_ID
```
Use the same state-dir for prepare/execution if specified. Do not repeat a failed
lookup without new discriminating evidence or reset its attempt history.

Actual one-shot evidence: runs/structured-dns/dns-route.json and dns-outcome.json.
The LTC hostname operation routed low/economical, effective gpt-6-luna/medium,
no availability override. Source fallback:api_error/live_not_authorized, zero
provider attempts. No agent model ran. Resolver returned errno-2; network access
remains blocked, with no retry or host/system change.

Focused mocked reproduction:
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_structured_dns.py tests/test_structured_dns_qa.py tests/test_routing_contracts.py tests/test_routing_policy.py tests/test_task_router.py tests/test_routing_provider.py tests/test_task_brief.py
```
Reviewers ran279 focused checks; no unrelated research suite or live provider.
Future resolver changes require renewed affected QA and a new digest/policy
namespace. To disable the capability, remove operation_capabilities through the
existing reviewed configuration workflow; old text-only behavior is retained.
