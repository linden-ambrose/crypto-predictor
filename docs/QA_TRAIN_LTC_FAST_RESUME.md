# Independent offline resume QA — revision 2

**PASS for the exact corrected five-file scope below.** The reproduced pending-DEV interruption failure is corrected and independently rechecked. This review performs no GPU/training launch, production-checkpoint deserialization or CUDA-equivalence claim.

- task_id: `ltc-highres-manual-resume-qa`
- review_of: `ltc-highres-manual-resume-update`
- actual_reviewer: `/root/telemetry_review`, genuine runtime `01a15145-c449-76c2-8f60-fb5f6d5f118c`, client0.163.0
- requested/observed model and effort: `gpt-6.1-sol` / `medium`, actual **STANDARD** under the current explicit user exception including developer admission for this exact offline resume extension. Logical advanced consequence floors/global policy remain unchanged. This explicitly retained reviewer is independent of `/root/offline_gpu_launcher`.
- Effective handoff consumed from ROOT/runs/ltc-highres/manual-resume/qa.retry.route.json, fallback:no_key/zero calls. Normal ROOT Router registered genuine invocation and current task-scoped exception before final review.
- Exclusive report in `.worktrees/router-qa`; actual producer source in `.worktrees/systems`. No source/shared STATUS edit or training launch by QA.

Exact final-scope SHA256:

| Path | SHA256 |
|---|---|
| scripts/train_ltc_fast.py | 0adf61d368cad0f8e4ad767ce41e2e773ae3c6ca3b7866bf35a3ab06feb60d49 |
| docs/TRAIN_LTC_FAST.md | f7c0f3843b9ffdd46bef42b2a0a86266529724412ff9a7c1da7f9462b313218f |
| tests/test_train_ltc_fast.py | edcb904b4938a6b7446b49123b1e23e28fab74c9eb8807d475f2f092f0a2491a |
| crypto_predictor/highres_manual_resume.py | 369c85af532cf2ba6e58f108438ed64d58bbf8cb5e66ae319559e4eaf106cf5b |
| tests/test_highres_manual_resume.py | 44e93954d2a358f3e5907e83d241b5eb8852cafebb79673564e77633fc36d394 |

## Initial failure and bounded correction

Initial revision1 FAIL, its exact five source bytes/report, source pins and normal signed failed review are retained in OUT/failed-review-v1. The same QA/producer tasks continued with retry_new_evidence; no failure was waived and no new reviewer or unrelated scope was introduced.

Revision1 required strictly increasing lineage.parent_updates. A resumed pending-DEV checkpoint can legitimately commit DEV at the same durable optimizer count; a further interruption/resume then added an equal count and made validation reject its own saved state. Independent original reproduction used a valid synthetic update0 state after DEV0: one parent0 passed, a distinct second parent0 failed. The same failure can occur at later DEV boundaries.

Correction accepts nonnegative, in-range, nondecreasing durable counts. Hash-format, parent identity/budget fields and chronology checks remain; repeated ancestor checkpoint digests are explicitly rejected. Distinct same-count parents represent durable DEV-only commits rather than a rewind. Only the resume module, its regression test and launcher's exact module pin changed; docs/launcher tests and highres_full core remained byte-identical to the reviewed first scope.

The added producer regression exercises the actual saved path: initial pendingDEV0 -> saved DEV0 -> controlled interruption before an optimizer step -> one-update resume -> another resume. The resulting model, native moments, RNG, DEV selection and counters equal the uninterrupted two-update synthetic run, and best remains portable. It also rejects negative/decreasing counts and duplicate checkpoint digests. This is synthetic CPU save/load evidence, not an actual production/CUDA replay.

Independent revision2 inline checks accepted the exact previously failing equal-count validator state, retained its distinct immutable hash/budget entries, and rejected five invalid variants: negative count, count beyond current progress, duplicate digest, malformed digest, and a nonnegative in-range decreasing sequence. All final five source/log digests matched. AST extraction confirmed the launcher pin equals the actual corrected module SHA256. Frozen-scope comparison confirmed exactly the three bounded changed paths; direct diffs showed module changes confined to this lineage check and launcher changes confined to that pin. No blocking finding remains.

## Other reviewed evidence

All five final frozen source hashes and both corrected producer test-log digests matched. Existing highres_full.py remains unchanged at c3ad2da61f3e9fc2bd08ec469cbb58ecdb58d1f8230bb7926d05ecdbd1bf2d57. Corrected producer checks: resume27 PASS in7.39s and launcher50 PASS in0.20s, totaling77 affected focused CPU cases. Initial combined75 and final launcher50 results remain archived, not added again to these counts. These cover synthetic split/resume equivalence, CPU moments/RNG, tail normalization, pending DEV, selected companion preservation, corruption rejection, output safeguards and native accumulation on CPU. Synthetic equivalence is not CUDA equivalence.

Production52 bootstrap identity compatibility was independently checked without deserializing a checkpoint: use the actual process-continuation `continuation-window.json:new_identity`, current fixed schedule, its saved metadata/scalers/model metadata/alignment and current actual `core.identity_record`. Add current telemetry contract, same fixed oracle binding, new explicit attempt limits and pinned manual source. Actual `compatible_identity(saved,current)` passes. Both identities have exactly12 core source hashes; the additional telemetry executable remains in approved dependency closure, not this identity schema. Source/model/preprocessing/scales/schedule/oracle values match; only explicitly allowed invocation limits/new executable metadata differ. No blind 13th-source schema mutation is needed.

Reviewed source preserves the canonical launcher lock, native GPU accumulation,11100MiB/3s process guard, finite-state checks and new explicit budgets with old snapshots in lineage. It rejects incomplete optimizer moments/steps/model/RNG/epoch/sampler/history and mismatched best companion before restoring validated state. The historical selected companion is copied verbatim when no improvement occurs; latest is not substituted for best. Epoch order is seed+epoch, batches do not cross epochs, actual valid cells normalize accumulation, and global earliest-best selection/DEV boundaries remain explicit. Default resume executes DEV only; calibration/H1/replay/metrics are under `args.finalize`, requiring an epoch-complete bound. H2 remains unscored. The new executable is hash-pinned in launcher and new checkpoints. The corrected lineage checks preserve these reviewed properties.

## Commands and limits

Read actual module/launcher/tests/docs and relevant unchanged core optimizer/runner helpers with targeted cat/sed/rg. Initial independent CPU inline command used OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 ROOT/.venv/bin/python, explicit producer sys.path and read-only actual production identity metadata. It verified initial source/log digests, production bootstrap compatibility and reproduced the expected blocking failure, exit0. Those valid identity/unchanged-scope checks are reused.

Revision2 used the same explicit CPU interpreter/settings. Independent inline checks verified final hashes and logs, exact changed-path scope and current source pin, accepted the previously failing same-update state and rejected the five malformed/decreasing lineage variants described above. **Exit0; all affected independent checks PASS.** `git diff --no-index` confirmed the bounded implementation/pin changes (normal exit1 means differences). An initial read used the wrong archive subdirectory and failed to find it; the corrected source/ path was used for actual comparison, with no source edit.

No actual model/checkpoint/weights deserialization, synthetic training run, GPU/probe, network/provider call, broad suite or actual-root dry run was performed by this reviewer. Producer CPU synthetic equivalence and saved-path regression are reused as evidence; CUDA equivalence and actual production semantic loading remain unverified until an explicitly authorized user launch. Dry run hashes checkpoint bytes but does not prove checkpoint semantic validity. Default DEV-only continuation does not automatically score H1; explicit finalization still creates evaluation evidence rather than a forecasting-performance claim. H2 remains unavailable to scoring.

Normal invocation/current task-scoped exception and final signed record_review are applied to this unchanged report/final producer snapshot through the existing ROOT Router. Overseer owns shared STATUS, exact integration and any planned dry run; no training permission is granted by this PASS. Relevant later edits invalidate affected checks/review.
