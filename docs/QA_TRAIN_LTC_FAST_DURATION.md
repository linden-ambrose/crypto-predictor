# Independent offline duration and work-bound amendment QA

**PASS for this exact five-file amendment.** Explicit positive finite manual time windows and positive integer additional-work bounds reach the offline backend without the former policy ceilings. Core/global/agent limits remain unchanged. No GPU/training or actual-checkpoint load was performed.

- task_id: `ltc-highres-manual-duration-qa`
- review_of: `ltc-highres-manual-duration-update`
- actual_reviewer: `/root/telemetry_review`; genuine runtime `01a15145-c449-76c2-8f60-fb5f6d5f118c`, client0.163.0
- requested/actual model and effort: `gpt-6.1-sol` / `medium`, **STANDARD**, under the current exact launcher/resume amendment exception including developer admission. Logical advanced consequence floors/global policy/permissions remain unchanged; actual standard is not described as advanced.
- Effective handoff: ROOT/runs/ltc-highres/manual-duration/qa.route.json, fallback:no_key/zero provider attempts. Same distinct independent reviewer explicitly retained. Exclusive report in `.worktrees/router-qa`; actual producer source in `.worktrees/systems`.

Exact frozen SHA256 scope:

| Path | SHA256 |
|---|---|
| scripts/train_ltc_fast.py | ae004419c5cbec7a86c4e7c49a004e1e1163051790ddf7f926c17d4d7dd6e178 |
| docs/TRAIN_LTC_FAST.md | a025a6f56359d5774b13a7def9baa671f285fb169b63d95cdeae2de1a5af26a7 |
| tests/test_train_ltc_fast.py | 89f102dedfecce09c29c5c3d880bc1146c780cc64cdeec65e1e8d40461496851 |
| crypto_predictor/highres_manual_resume.py | 8440bf35f9688b659dd4aceae0b96887f24891c83d79b9b971da05ea53a73693 |
| tests/test_highres_manual_resume.py | 878745561705a4b3459f4bdd81d0a48b5c05b43d6e932cbaf20cef15484336b4 |

## Reviewed behavior

The manual wrapper and offline bootstrap require positive finite train/dev time, finite overall time greater than10s, and the retained10s cleanup reserve. Former6300/8400 time and5200/100 work ceilings are removed only from this manual path. Additional updates/epochs require positive Python integers; booleans/fractions/nonpositive values are rejected. Exactly one resume work bound remains required. Fresh mode still performs one prescribed52-update pass; longer wall caps do not silently add epochs. Resume work remains explicitly bounded and stops at the real time deadline if the requested work exceeds it.

Both fresh and resume commands enter the exact hash-pinned offline bootstrap. Fresh dispatches unchanged core.run_updates with the supplied local Caps object, without a resume argument; resume dispatches the strict manual run_updates with explicit parent/companion hashes and work bound. No hidden call to core.attempt_limits reintroduces the old time ceilings. The original schedule remains an identity/data contract; its old stored cap fields do not replace the newly supplied manual runtime deadlines.

The local Caps subclass reuses the existing watchdog and guard logic. It constructs the inherited thread with hard=False, installs the bounded-wait wrapper, then starts that same inherited watchdog when requested. Wait chunks are at most60s, avoiding OS wait overflow for huge finite windows. Chunk expiration is not the real run deadline: inherited end()/clock checks still decide expiration. Existing memory polling remains at most0.1s between checks when a guard is attached. Train/dev begins at model readiness; wrapper preflight remains debited from overall. No new infinite/deadline-resetting loop is introduced. The canonical shared GPU lock, GNU foreground timeout/TERM/kill fallback,11100MiB conservative cap,3s freshness, allocator and finite-state guards remain.

Exact predecessor source369c85af532cf2ba6e58f108438ed64d58bbf8cb5e66ae319559e4eaf106cf5b is admitted only with the same manual-format schema. Its archived bytes independently match that previously approved digest. Failed revision f68..., unknown hashes, missing manual source and the predecessor digest paired with legacy format are rejected. Original legacy single-pass checkpoints lacking a manual-source field retain their strict legacy path. All other immutable identity/state checks remain; this is not arbitrary source-hash bypass. Parent source identity and exhausted budgets remain in lineage, and new output/current source identity is saved separately.

AST comparison confirms validate_state, epoch_order, run_updates and save_checkpoint are unchanged from the approved369 predecessor. This preserves complete moment/RNG/sampler/selection checks, pending-DEV correction, deterministic epochs, true valid-cell tail normalization, earliest global best/companion portability and atomic checkpoint behavior. Core highres_full.py is unchanged at c3ad2da61f3e9fc2bd08ec469cbb58ecdb58d1f8230bb7926d05ecdbd1bf2d57 in both main and producer worktree. Prior budget/guarded agent policies and historical artifacts are not edited.

Fresh finalization retains its existing one-pass behavior. Resume remains DEV-only by default; explicit finalize remains opt-in and epoch-complete only. No H1 evaluation loop or H2 scoring was added. **Known pre-existing limit:** resume finalize can fail the pinned legacy-format prediction oracle when the selected checkpoint is in manual format. This amendment documents and leaves that limitation unchanged; this PASS does not claim that resume-finalize compatibility works. It does not affect the default DEV-only continuation or fresh legacy-format finalization.

## Verification

Producer evidence reused: **106 focused CPU cases passed in8.65s**, exit0. OUT/implementation-tests.log SHA25626f2fa7b7347a12479ecb2d2ca33758184b7a5fba8c77dfe1162716f768fe263 independently matched. Earlier development stale-pin failure is retained in producer evidence; final source/pin tests passed. Existing unchanged scientific/data/GPU/core and resume checks were reused instead of broad reruns.

Independent inline command ran from `.worktrees/router-qa` with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 ROOT/.venv/bin/python and explicit producer import path. It verified final five digests/log/core, old369 archive digest, unchanged state/epoch/update/save AST and launcher source pin. It created a local nonrunning Caps with controlled clock and captured both backend dispatches:12h train/dev and24h overall reach the same Caps object with train_end43300 and overall_end86490 for clock100 (86390s process plus10s reserve). No model/backend execution occurred.

It independently accepted work beyond former ceilings, including1000 epoch completions and10^30 additional updates; rejected zero/negative/bool/fraction work and invalid/NaN/infinite/reserve-violating time values; accepted explicit12h/24h,24h/48h and huge finite time inputs. It checked exact prior/manual-schema admission and unknown/failed/wrong-schema rejection, plus rejection of altered immutable scales. Direct inherited-watchdog execution with mocked waits confirmed a huge finite window uses60s OS wait chunks while a0.02s deadline still expires at0.02s. **Exit0; all independent checks PASS.** Direct source diffs confirmed the intended local amendment. No file/output/checkpoint was created by those checks.

No GPU/probe, actual checkpoint/model/weight deserialization, training, new evaluation, provider/network call, install, global policy change or actual-root dry run occurred. Synthetic CPU predecessor migration/equivalence is producer evidence, not CUDA equivalence or a guarantee of completion for arbitrarily large requested work. A finite explicit time window remains binding. Actual integration and the planned plan-only dry run belong to the overseer. Normal observed invocation/current scoped exception and final signed review bind this exact report/snapshot. No blocking finding remains within this amendment, and this PASS grants no training or holdout-use permission.
