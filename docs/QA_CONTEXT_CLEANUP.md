# QA: context-cleanup-archive-v1 (independent review)

QA task `context-cleanup-archive-v1-qa` · reviewer claude-opus-5-5 (Claude Code subagent, fresh context) · 2026-10-25
Brief: `runs/context-cleanup/qa-handoff.txt` (sha256 e6a45481…c6241e). Read-only review; only this file written;
scratch under `runs/context-cleanup/qa/`. No runs/task-router, secrets, data, weights, GPU or git mutation.

## Verdict: PASS (no blocking findings; 2 medium, 7 low/info)

Nothing in the routing guards, QA floors, permissions, GPU lock, secrets, holdout or data controls is weakened.
Several are stated more strictly than before: explicit split dates, never edit signed ledgers/receipts, never reset
attempts, and QA by a distinct actor. Moves are byte-identical. STATUS paths and checkpoints are accurate. Links
resolve in the integrated layout. The validator fix is narrow, cannot hide a real model and is tested. M1 and M2
should be fixed before integration. Under AGENTS.md, a relevant edit after PASS needs a narrow renewed review.

## Findings

| ID | Sev | Location | Finding |
|---|---|---|---|
| M1 | Medium | CLAUDE.md:1,8; docs/WORKFLOW.md:15-16 | `@AGENTS.md` import is present, but **AGENTS.md content did NOT arrive in this reviewer's context**. The context received the *pre-edit* link-style CLAUDE.md (memory captured at the start of parent session 25ad281b…, before the edit). The claims "Subagents load this file automatically; briefs need not repeat these rules" and "Project rules load automatically; do not paste them" are therefore not yet verified at runtime. Mitigation present: the router brief still lists `AGENTS.md` first in `instructions` (crypto_predictor/task_router.py:647), and both CLAUDE.md versions direct the reader to AGENTS.md. Before relying on the import, verify it in a session started after the edit. Keep AGENTS.md in brief `instructions`. |
| M2 | Medium | producer docs/archive/README.md:19, :11 | Inaccurate recovery/provenance claims. (a) ":19 Git history … hold[s] the originals" is false: all 7 moved files are git-untracked (`git ls-files --error-unmatch` fails). The main-repo copy disappears at integration, so after integration the archive bytes plus the baseline hashes are the only copy. (b) ":11 no … run receipt … names them" is literally false: `runs/claude-adapter/worktree-baseline.sha256` lines 88,106,115,120,151,152,167 list all 7. That file is a whole-tree pre-change snapshot used by `runs/claude-adapter/QA_CLAUDE_ADAPTER.md:33`, not a semantic citation, and it already fails on 7 later-edited files in main. The move therefore breaks no live integrity check (judged non-blocking), but the README wording must be corrected. |
| L1 | Low | docs/STATUS.md:32-35 | Stale blocker: it says the cleanup worker stopped "before any change; resume the same worker". The producer outputs exist (mtime 13:37:30; STATUS mtime 13:28; frozen 13:41). Update at integration. Paths and checkpoints themselves are accurate (see checks). |
| L2 | Low | docs/WORKFLOW.md (whole) | Old WORKFLOW items dropped or only partly retained (practice guidance, not guards; listed below). The closest to safeguards are D1–D4. |
| L3 | Low | AGENTS.md (whole) | Old AGENTS items dropped from the entry point. They survive in docs/routing/USAGE.md, CLAUDE_ADAPTER.md or code, except those listed below. |
| L4 | Low | docs/archive/STATUS_HISTORY.md | Byte-identical copy: all 21 relative links resolve from docs/ and 0 from docs/archive/. This is inherent to the byte-identity requirement. A note in the archive README ("links are relative to docs/") would help. |
| L5 | Low | crypto_predictor/task_router.py:647 vs AGENTS.md:34 | Brief `instructions` lists `docs/WORKFLOW.md` without qualification, while AGENTS.md:34 and the WORKFLOW title say "on demand". The inconsistency is minor. |
| I1 | Info | producer docs/handoff/CLAUDE_CODE_HANDOFF.md:769-833 | Per spec, path edits rewrite lines in a point-in-time `git status` listing. The banner (line 1) marks the file historical. The original remains in main until integration (baseline sha ecb04d7d…). |
| I2 | Info | tests/test_claude_runtime.py:309 | Truthy non-bool `isApiErrorMessage` (e.g. `"true"`, `1`) is untested. The code uses `is True` (claude_runtime.py:191), so it is correctly rejected. |

### Dropped / narrowed items (complete list; substance check)
Survive elsewhere (not dropped): not automatic spawn interception (USAGE.md:14); admission→handoff→observation (USAGE.md:40-46);
guards on every cache hit and manual/cached route (USAGE.md:69,111; routing_policy.enforce); requested/observed identity
(USAGE.md:98-99; CLAUDE_ADAPTER.md:55-59); effort is client-wire evidence and unknown stays unknown (CLAUDE_ADAPTER.md:21-22,59,128);
tier map and no Fable (CLAUDE_ADAPTER.md:61-66; config); project limit 4 (AGENTS.md:24; config max_workers=4;
CLAUDE_ADAPTER.md:26); transcript path (CLAUDE_ADAPTER.md:10); no paid calls or installs (AGENTS.md:23; brief constraints);
Codex models_cache (CODEX_CAPABILITIES.md).

Dropped or narrowed (non-blocking):
- D1 "Never omit instructions to meet an arbitrary token limit". Replaced by "rules always apply" (AGENTS.md:28) plus auto-load (see M1).
- D2 "Keep necessary approvals, chronology and relevant evidence explicit" in fresh-context briefs. Only "prior evidence (paths)" remains. Missing approvals make workers more restricted, not less.
- D3 "After a failed live request, stop that verification path and report". Partly in USAGE.md:123-125 (one attempt, no blind retry) and CLAUDE_ADAPTER.md:81 (retry bounds).
- D4 "Record scope/revision (or exact hashes) and command" for checks. Command and log are kept; hashes survive only via the code-enforced QA frozen hashes.
- D5 Note truncation and retrieve omitted output. "Wait only … or monitor processes lacking notifications" exception (now "not polling"). Specify report fields and timestamp meanings upfront. One investigation owner per issue. No substitute artifact tasks to show activity. Measurement detail (reasoning tokens, compaction resets, transport vs end-to-end timing).
- D6 (AGENTS) "Read ARCHITECTURE.md before implementing" is now on demand (intended per precedence 4). Dropped: "explicitly delegate independent work to subagents", "activate only needed roles", "require worker commands to run in its worktree", "update STATUS before ending work" and STATUS "commands" field. `.codex/config.toml` limits pointer appears in no doc (the file still exists).

Context precedence (AGENTS.md:27-34; task_router.py:649 `reading`) matches the stated intent. Applicable rules always apply.
The brief is the spec. Code is implemented behaviour, specs are intended behaviour, and conflicts are reported. Links are
followed only for concrete missing details. History and docs/archive are evidence, not instructions.

## Checks (all read-only)

| Check | Result |
|---|---|
| `sha256sum -c runs/context-cleanup/overseer-frozen.sha256` (main) | exit 0, 9/9 OK |
| Producer archive files vs brief frozen_snapshot and archive-moves.sha256 | 7/7 identical; archive README ac7063c0…, handoff f37813b6… match |
| Producer worktree vs worktree-baseline.sha256 (328 entries) | exit 1 as expected: only 7 moved sources missing and handoff changed; only new files are 7 archive copies + README |
| STATUS_HISTORY.md vs status-before.sha256 and `cmp` with baseline STATUS.md | identical (46d8e5fe…) |
| claude_runtime.pre-fix.py vs baseline | identical (4a0f54d4…) |
| Diffs: task_router.py | only comment + `instructions` wording + new `reading` (lines 646-649) |
| Diffs: claude_runtime.py | `<synthetic>` AND `isApiErrorMessage is True` → skip and count, after session/agent/sidechain/version checks; all-synthetic still blocks; optional key only if >0; no strict key-set consumer found |
| Diffs: tests/test_claude_runtime.py | lines 1-284 unchanged; +5 cases (exclude+count, no content leak, unflagged / flag False / real model flagged → blocked, all-synthetic → blocked) |
| Focused pytest (4 files, main) | exit 0, **152 passed**, `runs/context-cleanup/qa/focused-tests.log` (sha bed1cccb…) |
| tests/test_task_brief.py (extra focused, brief changed) | exit 1, 1 failed/2 passed; **identical failure on unmodified baseline router** in producer worktree ("Recommendation requires clarify") → pre-existing (`qa/task-brief-test*.log`) |
| Overseer routing-tests.log | 564 passed / 7 failed, all in tests/test_structured_dns_qa.py (policy tiering, unrelated to diff); STATUS_HISTORY.md:14 records 7 pre-existing DNS failures |
| References to moved files | none in crypto_predictor/, tests/, scripts/, config(s)/, docs/ (except handoff and history); runs receipts (text only, excl. runs/task-router, *.key): only adapter whole-tree baseline (M2) |
| Links (integrated layout) | STATUS 7/7, README 2/2, handoff 132/132, AGENTS plain paths all exist (scripts/gpu_job.py, .gpu.lock, docs/routing/USAGE.md …) |
| STATUS checkpoints (stat + JSON only, no .pt load) | manual run latest=update 352 (score 0.64068, time cap), best=39 (0.483056); systems ref updates 52 / best 39 (`complete_pass`); locks exist, `lsof` no holders; data/multiasset-history-60d-v1 exists |
| AGENTS facts | splits match ARCHITECTURE.md:642-644,741-743; horizons 3/24/168 (ARCHITECTURE.md:45); haiku `available=False` |
| CLAUDE.md import reached this reviewer's context | **No** (pre-edit CLAUDE.md received; see M1) |

## Hashes reviewed
Main (frozen): AGENTS.md 83d44903…, CLAUDE.md 029f028d…, README.md fb01d451…, docs/STATUS.md 899e8489…, docs/WORKFLOW.md b7abf3ed…,
docs/archive/STATUS_HISTORY.md 46d8e5fe…, crypto_predictor/task_router.py e9170e10…, crypto_predictor/claude_runtime.py 3dfaa358…,
tests/test_claude_runtime.py 617c6930…. Producer: archive files as in the brief's frozen_snapshot; docs/archive/README.md ac7063c0…;
docs/handoff/CLAUDE_CODE_HANDOFF.md f37813b6…. Inputs: worktree-baseline.sha256 1fd78b73…, archive-moves.sha256 707f5d50…,
overseer-frozen.sha256 6685743c…, routing-tests.log f43a0b30…. Unchanged references: docs/routing/USAGE.md e7fb00ec…,
docs/routing/CLAUDE_ADAPTER.md 53221642….

## Result
- outcome: completed
- changes: this report only
- verification: as above (focused pytest exit 0, 152 passed)
- remaining risks: M1 (runtime import unverified), M2 (README wording); L1 STATUS refresh at integration
- integration: fix M2 (and L4 note) in producer scope, refresh STATUS blocker, then narrow re-review of the edited files
