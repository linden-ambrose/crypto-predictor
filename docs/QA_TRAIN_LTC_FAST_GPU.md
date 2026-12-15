# Independent offline GPU launcher update QA

**PASS for the exact four-file update below.** The existing manual launcher selects the approved native-gradient GPU accumulation backend and process telemetry through a strictly bound local receipt chain. No training or GPU launch was performed or authorized by this review. The one actual main-checkout dry run remains an integration step.

- task_id: `ltc-highres-manual-gpu-launcher-qa`
- review_of: `ltc-highres-manual-gpu-launcher-update`
- actual_reviewer: `/root/telemetry_review`; genuine runtime `01a15145-c449-76c2-8f60-fb5f6d5f118c`, client0.163.0
- requested/actual model and effort: `gpt-6.1-sol` / `medium`, **STANDARD** under the current explicit user exception including developer admission for this offline update only, recorded in OUT/authorization.json. The route conservatively infers critical consequence/logical advanced tiers; actual execution is standard. Neither risk inference nor global floors/permissions were changed.
- Consumed guarded OUT/qa.route.json, fallback:no_key/provider attempts0. Genuine invocation and task-scoped exception were registered through the normal ROOT Router before this review. Distinct producer is `/root/offline_gpu_launcher`; reviewer context was explicitly retained.
- Worktree/exclusive output: `.worktrees/router-qa/docs/QA_TRAIN_LTC_FAST_GPU.md`; producer actual bytes read in `.worktrees/systems`. OUT is ROOT/runs/ltc-highres/manual-gpu-launcher.

Exact frozen SHA256 scope:

| Path | SHA256 |
|---|---|
| scripts/train_ltc_fast.py | 5bee7316fccdce52de78077412e946966203780be08b66d18c1c4e5202ad46fa |
| configs/ltc_fast_adamw.json | f149f3430ff6221a3c9db6d16a6f69eb4dcf1f394aa77e44c9cc06d68d6358cf |
| tests/test_train_ltc_fast.py | f9ca13b52d5bb7a74b792253d22238712d6bfa9874d97f1dd975bef912258eb9 |
| docs/TRAIN_LTC_FAST.md | 0af11c88b2da5bb2074b99e5b8e1d69d1792071e3aac8a67433e918e6a397488 |

## Findings and preserved behavior

No blocking finding. New configuration differs from the original reviewed constant-AdamW schedule only in memory_backend=`gpu_accumulated_cpu_adamw_fp32_v1`. Original archived schedule hash remains0e27b354efcb96c22a30d2e37b75547418f3a515a32210ec26fe0f2bc7639626. Rates, seed7, microbatch1, effectivebatch256,52 updates, initial eligibility, DEV0/13/26/39/52, tail, loss/precision/data/scales, Q4 calibration/H1 evaluation and unscored H2 policy remain unchanged.

Source validation first pins immutable base receipt/status and its local independent report. Later fixed receipts replace only highres_full.py from GPU accumulation and highres_memory.py plus the explicit new highres_telemetry.py dependency from monitoring. Each receipt bytes/status/report digest and pinned local report bytes are checked. Unrelated entries in later receipts cannot overwrite base expectations, and an arbitrary receipt-provided report path is never used. The resulting18-source closure includes the canonical GPU launcher, systems lock/cleanup implementation, replay oracle and unchanged base dependencies. Original schedule, new config and original target-alignment pins are checked before output creation or execution.

The wrapper remains standard-library-only. It has no network/API/provider/router/credential dependency, installation, download, privilege escalation or automatic launch on import. It requires explicit finite caps, retains maximum6300s train/dev and8400s overall, charges preflight against overall and reserves10s cleanup. Constructed command retains GNU timeout foreground/TERM/8s-kill fallback around canonical scripts/gpu_job.py --nonblocking and the reviewed highres_full runner. Shared project lock resolves through the main git checkout; early busy refusal precedes validation/output, and canonical child lock admission closes the race. Ctrl-C/descendant cleanup remain owned by the unchanged reviewed canonical launcher.

Outputs remain new timestamp/UUID directories or explicitly requested nonexistent paths; existing/dangling output symlinks are refused. Atomic exist_ok=False creation prevents overwrites. There is no resume/epochs flag, automatic repeat, production checkpoint input or deadline-renewing continuation. Failure exits nonzero. Dry run returns before mkdir/exec; the producer's focused mocked checks exercise that side-effect boundary. Documents distinguish a fresh52-update run from the earlier25-update continuation, avoid throughput guarantees and make no skill claim. Old docs/QA_TRAIN_LTC_FAST.md is preserved, matching its archived before copy.

## Verification

Reused producer focused evidence: **39 passed in0.18s**, exit0, OUT/implementation-tests.log SHA256 f74bcbc68f937b2ee25d53d72af7a27fe9240bea58439f6970b2f46f9ab0b92a independently matched. Those tests cover dry-run side effects, busy lock, source/report/status tampering, output refusal, explicit caps, canonical execution/timeout command, preflight debit and absent network/provider dependencies. Existing unchanged accumulation/telemetry/data/model QA was reused, with no broad suite or probe rerun.

Independent command ran in `.worktrees/router-qa` using PYTHONDONTWRITEBYTECODE=1 ROOT/.venv/bin/python with an importlib-loaded actual producer script and unittest.mock. It verified all four frozen digests, log digest, exact configuration-only delta, original schedule preservation, actual composed18-source closure and exactly three allowed changes. **27 independent tamper targets** (every closure source plus receipts/reports/config/original schedule/alignment) all failed closed. **Seven invalid cap fixtures** were rejected. Exact command flags,3590s outer timeout for3600s overall, fixed schedule/oracle/three baselines, nonblocking canonical launcher and absent resume/epochs were checked. AST imports are exactly the expected twelve standard-library modules. No output was created. **Exit0; all independent checks PASS.**

Main-checkout config is intentionally still old before integration. For the independent real receipt/source-closure check only, Path.read_bytes substituted the exact producer config bytes at that one pending-integration path; every receipt/report/other dependency came from actual root files unchanged. This was not an actual root dry run and did not patch any disk file. It avoids treating the expected preintegration config mismatch as a defect. Source validation and command construction were exercised directly without calling main/exec or loading data, model or weights.

No GPU, weights check, training, paid call, real-root dry run or extra reviewer was used. The overseer should integrate exactly these four reviewed files and perform the planned single CPU-only actual-root dry run. Any relevant later byte changes require affected-scope review. Normal signed record_review is the remaining registration step; overseer owns STATUS/integration. This scoped PASS grants no GPU launch permission and makes no predictive-performance claim.
