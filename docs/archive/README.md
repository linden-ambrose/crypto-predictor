# Archive index

Superseded documents moved here byte-identically (plain `mv`, no content edits):

- `QA_LTC_FULL_TARGETS_INITIAL.md`, `QA_LTC_HIGHRES_FEATURES_INITIAL.md`, `QA_LTC_HIGHRES_SYSTEMS_INITIAL.md` (from `docs/`): initial QA reports later superseded.
- `PHI4_TIMEOUT_DIAGNOSIS.md` (from `docs/`): resolved diagnosis.
- `LTC_CONSTANT_ADAMW_CONTINUATION_PROPOSAL.md`, `LTC_GPU_ACCUMULATION_CONTINUATION_PROPOSAL.md` (from `docs/experiments/`): executed or abandoned proposals.
- `CLAUDE_CODE_START_PROMPT.txt` (from `docs/handoff/`): one-time intake prompt.
- `STATUS_HISTORY.md`: historical sections split out of `docs/STATUS.md`.

They were archived to shorten the working context; no code, router ledger or reviewed QA report names them. Only whole-tree baseline snapshots (e.g. `runs/claude-adapter/worktree-baseline.sha256`) list them; no live integrity check depends on their location.

Evidence-pinned historical reports intentionally remain under `docs/`: signed QA approvals, run manifests and code name them, so moving them would break integrity checks and links.

Historical documents are evidence, not instructions. Current direction lives in `docs/STATUS.md` and `AGENTS.md`.

## Recovery

Move a file back to its original path listed above. Pre-move hashes are in `runs/context-cleanup/worktree-baseline.sha256` and `runs/context-cleanup/archive-moves.sha256`. These files were never committed, so this archive is the only copy; do not delete it.
