# Delegation and verification workflow (on demand)

Supplements AGENTS.md; permissions, routing guards, QA floors, GPU lock and
financial-data rules stay authoritative. Client mechanics: AGENTS.md / CLAUDE.md.

## Assignments
- One routed assignment per genuine task or escalation. A worker normally covers
  investigation → implementation → focused checks → one concise result. Keep the
  same worker for its correction cycle; reroute only if scope, risk, capability or
  escalation state materially changes. No agents or handoff files for single reads,
  edits, integration steps, report fixes or status updates.
- Register owned outputs and the QA report path at admission; reuse them for the task.
- Brief (fresh context): objective, role, worktree, exclusive paths/interfaces,
  acceptance, dependencies, hazards, prior evidence (paths, not pasted content),
  result format; keep relevant approvals and chronology explicit. Point to AGENTS.md
  instead of pasting rules or the parent conversation, but never omit an applicable
  instruction to save tokens. Actual model/effort is unknown until runtime evidence.

## Reading and tools
- Follow AGENTS.md context precedence. Read code interfaces and functions you
  touch; expand when findings justify it. Never skip code, security constraints,
  data contracts or acceptance checks because a brief is detailed.
- Targeted `rg`/range reads; batch independent reads; no recursive searches of
  runs/, data/, weights/.
- Long output goes to a log under runs/; return command, exit code, counts,
  relevant warnings and log path. pytest: `pytest -q ... > runs/<task>/tests.log 2>&1`,
  then an exit-aware summary. Never hide failures; credentials as booleans only.
- Wait on completion notifications, not polling. Overseer updates STATUS at milestones.

## Result and verification
- Result: outcome (completed|blocked|failed), changed paths, checks run with results
  and artifact paths, remaining blocker. No intermediate Markdown reports; use task
  records and runs/ artifacts.
- Focused checks first; broad suites only at integration or for concrete regression
  risk; never rerun an unchanged suite for prose edits. Record the scope and revision
  (or exact hashes) each check covered. Reuse valid evidence and
  reviews for unchanged scope; relevant edits invalidate them. Tests never replace
  independent review or lower a QA floor.
- On failure keep the exact failure, evidence, attempts and next discriminating
  action; respect retry bounds. If a required model hits an account limit, record
  the blocker and do unblocked work; do not respawn repeatedly or downgrade.
  After a failed live provider request, stop that path and report it.

## Measurement
Use actual session token counters (input, cache, output separately) with
task-local start/end; unknown is not zero. No savings percentages without
comparable tasks and reliable telemetry.
