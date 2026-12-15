@AGENTS.md

## Claude Code-specific
- Delegate with the Agent tool, fresh context, routed model as alias
  (`opus`/`sonnet`/`haiku`) plus `effort`; record the actor
  `claude-code:<session>/agent-<agentId>` with `task_router --client claude_code invocation`.
- Evidence, tier map and limits: docs/routing/CLAUDE_ADAPTER.md (on demand).
- Subagents receive this file as captured at session start; after editing it, restart
  the session before relying on it. Router briefs always list AGENTS.md as a backstop.
