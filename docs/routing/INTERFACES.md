# Task-boundary router implementation scope

The existing overseer remains the only orchestrator. Six specialist IDs map to
architecture roles: data, baselines, model, systems, qa, decision. Four workers
maximum, isolated registered .worktrees, exclusive write ownership. Systems alone
launches GPU work through existing scripts/gpu_job.py and canonical .gpu.lock.
No research data, model weights, forecast pipeline or existing environment edits.
No new dependencies. No paid Fastino requests: live consent is absent.

Shared contracts: crypto_predictor/routing_contracts.py. Task/Decision.parse
strictly validate compact records. Four decisions only: model tier, specialist,
execution mode, escalation. QA is another Task with owner qa and review_of ID.
Failure evidence and attempts are part of every cache key. Risk cannot decrease.

Implementation contracts (all stdlib, dictionaries for persisted records):

- routing_provider.py: FastinoProvider(timeout=10,max_attempts=2,transport=None),
  recommend(task,authorized=False) -> (Decision, provider_metadata dict).
  Missing authorization never sends requests; use ProviderError with reason,
  attempts and rejection fields. Provider attempts are actual transport calls.
  DecisionCache(path,ttl_seconds=86400): get(key,now=None), put(key,decision,
  provenance,now=None). HMAC signed records/private local key, atomic files,
  expiry/schema/version/context key validation; no secrets in cached payloads.
- routing_policy.py: load_config(path)->dict, fallback(task)->Decision,
  enforce(task,decision,config,context)->dict approved route or RouteBlocked.
  Context is overseer-trusted: project_root, registered_worktrees, active
  assignments [{task_id,owner,worktree,components,gpu}], completed_tasks,
  available_models [model IDs], available_model_efforts {model: [efforts]}, max_workers, gpu_busy, gpu_launcher_approved.
  Output includes task/risk, suggested/effective execution and QA tiers, minimum
  QA tier, model/effort, execution, specialist, escalation, override_reasons,
  unchanged permissions marker; no shell or autonomous permission upgrades.
- routing_benchmark.py: validate telemetry/outcomes, total cost accounting with
  unknowns preserved, benchmark fixture/procedure including identical starting
  revisions and independent QA requirements. No invented prices or savings.
- task_router.py (overseer): obtain/cache/fallback, guards, append-only ledger and
  locked active reservations, compact handoff to existing collaboration tool,
  invocation/observed evidence and independent scoped revision approvals.
  No automatic spawn interception or a second agent hierarchy.

Workers must run in assigned worktrees. They own only their listed files.
Overseer owns shared contracts/config, CLI integration, AGENTS/architecture/status.
QA owns independent tests and final scoped revision audit. Model override support
is provisional until actual tool invocation/runtime evidence confirms identity.
