# Crypto research project

Read docs/ARCHITECTURE.md before implementing project changes.

The main Codex session is the overseer. Explicitly delegate independent
implementation, investigation, and review tasks to subagents.

Use the six roles defined in the architecture, but activate only the
roles needed for the current milestone. Respect the configured limit.

Before parallel implementation:
- Define shared interfaces.
- Assign bounded tasks and exclusive file ownership.
- Use isolated git worktrees for concurrent implementation.
- Give each worker its worktree path and require commands to run there.
- Keep integration and shared interface changes with the overseer.
- Store worker worktrees inside .worktrees/ where feasible.

Only the training/systems worker may launch GPU jobs.
All GPU jobs must use one shared project-level lock across worktrees.

Use independent QA before promoting experiments.
Treat temporal leakage, invalid backtests, and missing gradients as
blocking failures.

Maintain docs/STATUS.md with completed work, running jobs, blockers,
commands, and the next bounded milestone. Update it before ending work.

Record configurations, splits, data versions, failures, and results.
Do not claim predictive performance from synthetic smoke tests.

This is a research and paper-trading project. Do not place live orders.

Keep data, weights, credentials, environments, and run artifacts out of Git.
