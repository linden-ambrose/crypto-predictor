# Current state (single handoff — replace, don't append)

Updated 2026-10-26 by the Claude Code overseer (session 7fb51195-ef91-41d0-9f45-25f60874ebc5).
History: [archive/STATUS_HISTORY.md](archive/STATUS_HISTORY.md) — evidence, not instructions.
Main HEAD 646722a; most work is uncommitted and must be preserved.

## Active goal
None running. Synchronized multi-asset CPU adapter done and independently reviewed (below).
Context-efficiency cleanup done (task `context-cleanup-archive-v1` verified,
[QA_CONTEXT_CLEANUP.md](QA_CONTEXT_CLEANUP.md); post-PASS fixes re-reviewed in
`runs/context-cleanup/qa/RENEWED_REVIEW.md`). Next scientific work awaits user approval.

## Jobs and checkpoints
- Running jobs: none. Locks `.gpu.lock` and
  `data/coinbase-expanded-5m-v1/acquisition-supervisor.lock` free at last check.
- LTC manual run `runs/ltc-fast-manual/20261019T135421.147705Z-58e04ebd1fb9/training/`:
  `latest.pt` = update 352 (time-capped, DEV 0.6407, not promoted), `best.pt` = update 39
  (DEV 0.48306). Neither is to be trained further or promoted without a decision.
- Approved full-pass reference: `.worktrees/systems/runs/ltc-highres-process-continuation/training/`
  (latest 52 / best 39); results [LTC_PROCESS_CONTINUATION_RESULTS.md](LTC_PROCESS_CONTINUATION_RESULTS.md)
  — no point improvement over zero-return baseline.

## Verified state
- Synchronized-set adapter `crypto_predictor/multiasset_sets.py` (cc011c74…) + tests: producer
  `multiasset-sync-adapter-v1` (opus/high), QA PASS_WITH_CONDITIONS, router-approved,
  [QA_MULTIASSET_ADAPTER.md](QA_MULTIASSET_ADAPTER.md). 81 focused tests pass under `.venv-backbone`
  (+`.venv` site-packages for pytest; CPU only). Eligible origins fit/dev/cal/val (12 assets):
  48173/2205/2204/4341; BTC+ETH identical. Conditions: full-hash decision, registry assertion,
  duplicate-origin guard, durable index path. Proposal: [ASSET_SET_PAIR_PILOT_PROPOSAL.md](ASSET_SET_PAIR_PILOT_PROPOSAL.md).
  Worktrees `.worktrees/multiasset-adapter{,-qa}`; files integrated to root, uncommitted.
- Adapter conditions closed (BTC/ETH full hash passed; canonical index `docs/MULTIASSET_ARTIFACT_INDEX.json`;
  registry/ID + duplicate-origin guards). Preflight runner code QA: attempt 1 FAIL (approvals under wrong
  router config), attempt 2 PASS_WITH_CONDITIONS, closed ([QA_PAIR_PREFLIGHT_REVISION_2.md](QA_PAIR_PREFLIGHT_REVISION_2.md),
  [_3.md](QA_PAIR_PREFLIGHT_REVISION_3.md)).
- **Pair profiling preflight executed once** (`runs/pair-preflight-v1/`, exit 0, cleanup PASS, 292 s, peak 10231/11100 MiB):
  32-microstep profiling updates (effective batch 32, not pilot updates) for d joint+Q/K LoRA, c joint frozen,
  b independent, all completed. Est. 256-set update: d 85 s, c 63 s, b 64 s; 100 updates ≈ 5.9 h total, dev eval
  unmeasured. Artifact QA PASS_WITH_CONDITIONS ([QA_PAIR_PREFLIGHT_ARTIFACTS.md](QA_PAIR_PREFLIGHT_ARTIFACTS.md));
  proposal text conditions fixed afterwards without a fresh diff review. Route was the local fallback
  (`fallback:no_key`), not live GLiDE. Details and windows: [ASSET_SET_PAIR_PILOT_PROPOSAL.md](ASSET_SET_PAIR_PILOT_PROPOSAL.md).
- Pre-launch artefacts of a stopped attempt preserved in `runs/pair-preflight-v1/superseded-v1/`.
- **Resumable pair trainer** `crypto_predictor/pair_trainer.py` + `scripts/pair_trainer.py` (+ tests): code QA attempt 1
  recorded failed (launch blocker found pre-launch), attempt 2 PASS ([QA_PAIR_TRAINER_CODE.md](QA_PAIR_TRAINER_CODE.md), [_2.md](QA_PAIR_TRAINER_CODE_2.md)).
  **Batch-256 resume verification executed once** (`runs/pair-trainer-v1/actual-verification/`, live GLiDE route, exit 0,
  cleanup PASS, 416 s, peak 10,256/11,100 MiB): two scratch 256-set LoRA updates (85.5 s, 83.5 s), destroy/reconstruct,
  strict reload with exact CPU-compared predictions, second update consumed the next origins; dev forward 256 origins:
  d 13.1 s, c 10.5 s, b 10.3 s (full dev ≈ 113/91/89 s). Not pilot progress. Frozen/independent arms untested at 256.
  Artifact QA PASS_WITH_CONDITIONS ([QA_PAIR_TRAINER_ARTIFACTS.md](QA_PAIR_TRAINER_ARTIFACTS.md)), proposal conditions fixed in text.
  Pilot budget ≈ 7.0 h (8.7 h with contingency) for 100 updates in each of three arms incl. dev/checkpoints/load.

## Blockers
- Fresh-session instruction availability CONFIRMED (2026-10-25): CLAUDE.md and AGENTS.md
  content were both in startup context. Loading mechanism (`@` import vs independent load)
  unverified. Subagents still get the session-start snapshot; router briefs list AGENTS.md.
- Adapter follow-ups: FIFO-hang fix (N1) with review; evidence-time binding (M3);
  reviewed config edit to enable haiku. Claude inventory proofs expire after 24 h.
- Host integrity: cached vs direct read of Phi-4 shard 3 disagreed on 2026-10-26 (cause unknown: RAM, storage I/O, kernel
  all possible; not proof of defective RAM or of healthy disk). Reviewed: [QA_SHARD_READ_DISCREPANCY.md](QA_SHARD_READ_DISCREPANCY.md).
  Earlier results neither shown corrupt nor certified. All training/GPU work paused.
- Renewed reviews must be separate files: appending to an approved report invalidates
  its router approval (happened once; approved bytes restored).
- Open lows: archived STATUS_HISTORY links are docs/-relative; brief lists WORKFLOW.md
  without "on demand".
- Test failures, untriaged: full suite 56 failed / 1309 passed (runs/claude-adapter/qa-tests-2.log):
  asset_set_checkpoint 18, asset_set_model 13, asset_set_checkpointed 10, structured_dns_qa 7,
  ltc_approval_config 5, highres_process_continuation 2, task_brief 1. The "7" in the adapter
  and cleanup QA is only the DNS subset of the same 56 (routing-scoped root runs). 41 asset-set
  failures resolved by running under `.venv-backbone`; 5 ltc_approval_config are a stale fixture
  (no `task_id`), irrelevant to the adapter; DNS/task_brief are env (live routing off).

## User decision (2026-10-28)
User explicitly skipped offline memory testing and accepts the unresolved host-reliability risk; not a prerequisite, no hardware
investigation expansion, no BIOS change. Fresh authorization for at most ONE launch of the reviewed LR stability diagnostic after
uncached-method re-verification of Phi-4 files and BTC/ETH artifacts (stop on any mismatch). No pilot, watchdog, scoring or holdout.

## Next bounded action
v3 B-vs-C update-stability diagnostic RAN ONCE (2026-10-29, `pair-diagnostic-v3-gpu`, exit 0, manifest passed, cleanup PASS, 4 committed scratch updates, no checkpoints, no pilot).
Artifact review PASS_WITH_CONDITIONS, router-approved: [QA_PAIR_DIAGNOSTIC_V3_ARTIFACTS.md](QA_PAIR_DIAGNOSTIC_V3_ARTIFACTS.md); evidence `runs/pair-diagnostic-v3/` (manifest 3417f555...);
plan [PAIR_DIAGNOSTIC_V3_PLAN.md](PAIR_DIAGNOSTIC_V3_PLAN.md) v3.2. Outcome of record (frozen rule): `smaller_update_supported`. Point loss on identical fit examples (B=0.1x, C=0.01x original rates; same init/batches):
training subset u1 B 1.055->6.021, C 1.055->0.443; u2 B 5.385->0.813, C 1.132->0.456; fixed monitor init 1.143, u1 B 5.295, C 1.151, u2 B 1.579, C 1.109. B reproduced v2 B bitwise.
Supports only: the first-step length from scratch init explains v2's deterioration (C's first update is 0.1000x B's, nearly same direction); update-1 monitor gap is fit-state damage, not generalization;
update-2 monitor gap and C's tiny monitor change are not informative for ranking rates; B's later "improvement" starts from a damaged state (not convergence). One seed, 32 fit origins, two updates/branch:
no convergence, policy, rate-choice, calibration or forecasting claim; loaded weights are NOT claimed equal to the manifest (buffered from_pretrained load unattested; buffered Phi-4 shard reads 1,2,3,5 each mismatched at some point; host risk accepted).
Record-keeping: host approval was the permission system's automatic accept (classifier), not an interactive prompt - user to confirm this counts as "normal host approval"; the 2026-10-28 re-verification record's own all_pass is false
(buffered shard-2 check failed; direct reads and BTC/ETH checks passed, 36 stat identities unchanged); authorization was operator-written with consent relayed by the overseer; wrapper description inaccuracy is a known carry-over (fix at next rebinding).
R1 residual stays open, non-blocker. Decision for user: next smallest experiment (e.g. C-scale or warm-up first step over a few more updates, or none); any pilot needs a new plan, review and authorization. No GPU run, pilot, watchdog change is currently authorized.

## C-rate short run: RAN ONCE (2026-11-01, `pair-c-run-gpu`); artifact QA PASS_WITH_CONDITIONS, router-approved
Exit 0, outcome `completed` (schedule_complete), cleanup PASS, 12/12 updates committed at C rates (3e-6/3e-6/1.0000000000000002e-6; saved param_groups verified), dev evals at 0/4/8/12 on identical origins vs zero-return.
Wall 1,849.9 s of 3,000; post-load 1,651.0 of 2,400. Report [QA_PAIR_C_RUN_ARTIFACTS.md](QA_PAIR_C_RUN_ARTIFACTS.md); plan [PAIR_C_RUN_PLAN.md](PAIR_C_RUN_PLAN.md); corrections [PAIR_RECORD_CORRECTIONS_2026-11-01.md](PAIR_RECORD_CORRECTIONS_2026-11-01.md); evidence `runs/pair-c-run/` (manifest 990be296...).
Pooled dev point loss: init 0.95850, u4 0.77341, u8 0.69027, u12 0.63353 (best trained = latest = ckpt-u0012-e4.pt; init not best); zero-return 0.33731. All six asset x horizon cells fall monotonically yet stay above zero-return (u12 +0.26..+0.33). No stop rule near threshold (max ratios 0.86/0.90/0.81).
Supports only: C stayed stable for 12 updates and moved away from a poor initialization. No skill, convergence, rate-choice, calibration or forecast claim; one seed, 6.4% of fit origins, overlapping dev label windows. Scratch checkpoints: not promoted, not a pilot init; GPU resume of this config untested; stale A-rate optimizer text in checkpoints does not authorize a resume.
Disclosures: sampled peak 10,593 MiB (507 MiB headroom, below the 512 MiB spare; later/longer runs need re-based memory admission); guard drain lag up to 2.97 s once (close to 3 s); clipping active every update; buffered load unattested, fingerprint shows consistency not equality to official weights; Oct 28 record all_pass false; launch auto-permitted by policy (user accepted), no interactive approval claimed; progress.json stale marker.
Decision for user: next concrete step (e.g. longer C run needing new memory admission + watchdog review, a rate comparison, or stop). No GPU run, pilot, subsequent training authorized.

## Router state integrity failure (2026-11-01 21:56Z): DIAGNOSED, NOT RECOVERED; router blocks all work
`runs/task-router/state.json` fails its signature (task_router.py:299); parses, canonical, events 617/617 and key verify; bytes unchanged by the e2fsck repair. Cause unresolved (no software defect demonstrated; transient memory/CPU fault is only a circumstantial hypothesis). Evidence, investigator + distinct reviewer (PASS_WITH_CONDITIONS) and recovery proposal R1 (audited re-seal of the unchanged payload, needs your exception): `runs/router-integrity-diagnosis-2026-11-01/recovery-proposal.md`. No external backup exists. Nothing repaired or re-signed.
Held: pair-c-resume r2 (`.worktrees/pair-c-resume`, unrouted, unapproved) and the r3 tolerance idea; memory admission BLOCKED (512 MiB spare, 11,100 MiB cap); GPU stopped. R1 authorized with conditions (2026-11-04, no backup by user waiver). Candidate built and verified (HMAC-only change) under `runs/router-integrity-diagnosis-2026-11-01/recovery/`; NOT installed: hold enforcement by existing router controls is incomplete (see `recovery/hold_enforcement.json`), so replacement is stopped pending approval of a control change. Router still fails closed.

## Evidence pointers
Ledger `runs/task-router/` (never edit) · adapter receipts `runs/claude-adapter/` ·
acquisition [MULTIASSET_JOB_STATUS.md](MULTIASSET_JOB_STATUS.md) · intake snapshot
[handoff/CLAUDE_CODE_HANDOFF.md](handoff/CLAUDE_CODE_HANDOFF.md) (historical) ·
architecture [ARCHITECTURE.md](ARCHITECTURE.md) (on demand).
