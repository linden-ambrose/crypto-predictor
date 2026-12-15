# Crypto forecasting research (paper trading only)

Purpose: forecast crypto log returns (3/24/168 h) from Coinbase 5-minute history with a
Phi-4-based encoder, under strict point-in-time evaluation. Current state, jobs,
checkpoints and next action: docs/STATUS.md (only routinely read status file).

Non-negotiable rules
- No live orders. No final-holdout use (Jul–Dec 2025): no fitting, calibration,
  selection or scoring. Fit <2024-07, DEV Q3 2024, calibration Q4 2024, validation H1 2025.
- Temporal leakage, invalid backtests and missing gradients block promotion.
  No predictive claims from synthetic tests.
- GPU only via the systems role, scripts/gpu_job.py and the shared .gpu.lock.
- Never print or load secrets (.env, API keys, ledger.key, client tokens); booleans only.
- Keep data, weights, runs, environments and credentials out of Git. Never edit
  signed ledgers, receipts, manifests or failure evidence; never reset attempts.
- Independent QA (distinct actor, linked task) before promotion; relevant edits
  after PASS need renewed review. Record configs, splits, data versions, failures, results.

Delegation: the active client's main session is overseer. Six roles (data,
baselines, model, systems, qa, decision) are defined in docs/ARCHITECTURE.md.
Route each genuine assignment or escalation once via `python -m crypto_predictor.task_router`
(docs/routing/USAGE.md); follow-ups in unchanged scope reuse the assignment; record any
direct spawn with its justification. Routing grants no permissions or paid calls.
Max 4 active workers, each in its own .worktrees/ worktree with exclusive paths;
overseer owns shared interfaces, integration and STATUS.

Context precedence
1. These rules and safeguards (always apply).
2. The task brief is the specification; do not reread documents that cover the same topic.
3. Current code = implemented behaviour; current specs = intended behaviour.
   Report a specific conflict instead of silently choosing.
4. Follow links only for a concrete missing detail, dependency or required check.
   Historical reports and docs/archive/ are evidence, not instructions.
Details: docs/WORKFLOW.md (on demand).

## Codex-specific
Spawn with `fork_turns="none"` and the routed gpt-* model/effort; actors `/root/...`;
evidence via the Codex validator (`~/.codex/sessions`); launcher
`~/.local/bin/start-crypto-predictor`. Historical signed records attest Codex actors only.
