# Claude Code client adapter — interface contract

Status: implemented and independently reviewed (PASS_WITH_CONDITIONS), integrated 2026-10-25.
Original status: overseer-defined contract, 2026-10-25. Authorized by the user as the
smallest adapter letting the existing router support Claude Code alongside Codex.
It adds no router, agent hierarchy, permission, GPU path or provider.

## Verified client facts (installed client 2.1.310 + official docs)

- Subagent transcripts: `~/.claude/projects/<encoded project>/<sessionId>/subagents/agent-<agentId>.jsonl`;
  main session transcript `~/.claude/projects/<encoded project>/<sessionId>.jsonl`.
  Encoded project for this repository: `-home-linde-Desktop-crypto-predictor`
  (every non-alphanumeric character of the absolute root becomes `-`).
- Subprocesses of a Claude Code session see `CLAUDECODE=1` and
  `CLAUDE_CODE_SESSION_ID=<uuid>` (overseer session). Codex sets `CODEX_THREAD_ID`.
  Other `CLAUDE_CODE_*` variables include secrets: never read or record them.
- Identity fields per transcript record (metadata only):
  `api-request.params.model` and `api-request.params.output_config.effort`
  (what the client sent); assistant `message.model` (what the API answered);
  `requestedModel`, `version`, `sessionId`, `timestamp`, `isSidechain`, `agentId`.
  The API does not echo effort: observed effort is the client wire request,
  provenance `client_request_params`, never "server attested".
- Per-invocation `model` (alias or full ID) and `effort` (low..max, model
  dependent) are supported (v2.1.292+). `CLAUDE_CODE_EFFORT_LEVEL` and
  `CLAUDE_CODE_SUBAGENT_MODEL(_FORCE)` override them; both are unset here.
- Client concurrency cap is 20; project limit 4 stays enforced by router
  reservations and `max_workers`.

## Interfaces

1. **Client selection.** `Router(..., client=None)`; `None` keeps legacy Codex
   behaviour exactly (existing tests/Python callers unchanged). CLI gains
   `--client {codex,claude_code,auto}`, default `auto`: Claude iff `CLAUDECODE=1`
   with a valid `CLAUDE_CODE_SESSION_ID`; Codex iff `CODEX_THREAD_ID`/`CODEX_SESSION_ID`;
   both or neither under `auto` blocks.
2. **Actor IDs.** Codex `/root/...` unchanged. Claude canonical actor:
   `claude-code:<sessionUUID>/agent-<agentId>`; agentId pattern pinned from real
   transcripts. Each client accepts only its own form.
3. **Evidence validators, separate modules.** Codex: existing
   `runtime_observation` path, byte-for-byte behaviour unchanged.
   Claude: new `crypto_predictor/claude_runtime.py`, validator computes the one
   exact expected path from (router root, session, agentId, home) — no prefix
   widening, no caller-supplied directory. Requires: path equality after
   resolution, no symlink components below `~/.claude/projects`, regular file,
   owner = current uid, not group/other writable, bounded size, mtime fresh
   (<=24h, not future), sibling main session transcript present; every record's
   `sessionId`/`agentId` (where present) match; exactly one observed
   `message.model`, one wire `params.model`, one wire effort (else ambiguous →
   block; absent effort → `None`/unobserved, never filled from the request).
   Reads only the listed metadata fields; returns no prompt, tool or message
   content, no environment values.
4. **Observation record** (both clients carry `client`): existing keys
   `actual_model`, `actual_reasoning_effort`, `runtime_client_version`,
   `runtime_session_id`, `runtime_observed_at`, `runtime_evidence_path`,
   `runtime_evidence_sha256`, plus Claude-only `actor_id`, `requested_model_wire`,
   `model_provenance='api_response_message_model'`,
   `effort_provenance in {'client_request_params','unobserved'}`.
   `record_invocation`/`observe`/`record_review` compare approved concrete model/
   effort with observed values; unknown never satisfies a floor.
5. **Model map.** Base `config/task_router.json` is NOT edited (historical
   approval/extension digests bind to it). New `config/task_router_claude.json`
   holds only `client`, `model_map_version` (`claude-1`), `tiers`, `models`.
   Merged config = base with those fields replaced; base policy fields cannot be
   overridden. Initial bindings (user decision): economical `haiku`/low,
   standard `sonnet`/medium, advanced `opus`/high, pinned to concrete IDs only
   after observing `message.model` for each. No Fable entry. Tiers stay separate
   from effort.
6. **Digest separation.** New approvals, attempt-extension grants and route
   records store `client` and the digest of the config actually used. Legacy
   records without `client` are evaluated against the base Codex config, so
   running under Claude does not invalidate or rewrite historical approvals.
   Cache key material includes client and `model_map_version`.
7. **Inventory.** Claude has no catalog: source `partial_observed_pairs` only,
   proofs in `runs/task-routing-bootstrap/claude-model-inventory.json`, each
   re-verified through the Claude validator; signed per-task snapshot uses a
   distinct filename/schema carrying `client`. Codex snapshot schema unchanged.
   `quota` stays `unknown`.
8. **Live GLiDE.** `prepare --live` calls the existing provider only when the
   signed `runs/task-router/glide-consent.json` verifies (HMAC with ledger key,
   authorized, not revoked) and `FASTINO_API_KEY` is present; otherwise the
   source stays `fallback:no_key` / `fallback:live_disabled`. Existing retry
   bounds, cache-first, accounting warnings and local enforcement unchanged.
   Diagnostics report presence booleans only.

## Bootstrap record

Router admission cannot attest Claude workers until this adapter passes review.
User-authorized exception for this adapter only: one direct-spawn
Sonnet/medium systems worker and one distinct Opus/high reviewer, recorded in
`runs/claude-adapter/bootstrap-assignments.json` with observed identity.
Afterwards every assignment uses the normal lifecycle.

## Implementation, review and operation (2026-10-25)

Files (root, byte-identical to reviewed worktree `.worktrees/claude-adapter`):
`crypto_predictor/claude_runtime.py` 4a0f54d4…, `crypto_predictor/task_router.py` d7c2719b…,
`config/task_router_claude.json` 0aad0f5d…, `tests/test_claude_runtime.py` 4edd4843…,
`tests/test_task_router_claude.py` e02c7875…. Review: attempt 1 FAIL (B1: explicit
`claude_code` client without a session skipped actor-session binding;
`runs/claude-adapter/QA_CLAUDE_ADAPTER.md`), attempt 2 PASS_WITH_CONDITIONS
(`runs/claude-adapter/QA_CLAUDE_ADAPTER_2.md`, sha256 fb007c76…). Root integration: 559
passed / 7 failed; the 7 are pre-existing `tests/test_structured_dns_qa.py` failures that
reproduce on untouched root. Bootstrap actors: `runs/claude-adapter/bootstrap-assignments.json`.

Observed pairs (client 2.1.310, validator-attested): `claude-haiku-5-5`/low,
`claude-sonnet-5-5`/medium, `claude-opus-5-5`/high. Haiku remains `available=false` in
the reviewed map until a reviewed config edit; economical therefore upgrades to standard.

Usage (from the main repository, inside the overseer Claude session):

```bash
ROOT=/home/linde/Desktop/crypto-predictor; PY=$ROOT/.venv/bin/python
CFG="--client claude_code --config $ROOT/runs/ltc-highres/scoped-config.json --state-dir $ROOT/runs/task-router"
$PY -m crypto_predictor.task_router $CFG prepare --task TASK.json      # add --live for GLiDE
$PY -m crypto_predictor.task_router $CFG rebind-client --task-id T     # only prepared, un-invoked, other-client
$PY -m crypto_predictor.task_router $CFG invocation --task-id T --agent-id claude-code:<session>/agent-<agentId>
```

Pass the handoff `model` as the Agent-tool alias (`claude-opus-5-5`→`opus`,
`claude-sonnet-5-5`→`sonnet`, `claude-haiku-5-5`→`haiku`); this client build rejects
concrete IDs in the tool call. The validator then attests the concrete model.

Known limitations / conditions:
- `--client` defaults to `auto`; from a plain host terminal (no client env) it blocks —
  use `--client codex` there for Codex records. A Claude router always binds to
  `CLAUDE_CODE_SESSION_ID`; after an overseer restart, workers from the old session
  can no longer be observed (fails closed) — finish or re-boundary them.
- Effort is client wire evidence (`client_request_params`); a missing wire effort is
  recorded `None`/`unobserved` and cannot satisfy a review floor (M1).
- With `client='codex'` (explicit or auto) records and handoff carry a `client` key;
  Python `client=None` is byte-identical legacy (M2). Codex consumers should ignore it.
- Evidence is not bound to prepare time and actors are not single-use (M3; same as
  Codex path) — follow-up.
- C1/N1: transcript is opened before its regular-file check; a FIFO at the exact path
  would hang the router while holding the state lock. Fix at the next maintenance
  boundary with renewed review (producer attempts for v1 are exhausted).
- Inventory proofs (`runs/task-routing-bootstrap/claude-model-inventory.json`) expire
  after 24 h; refresh by observing real assignments, not synthetic activity.
