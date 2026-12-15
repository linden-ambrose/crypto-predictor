# Independent QA: checkpointed asset-set memory probe code

Outcome: **PASS for the exact new probe code/tests/design and fixed host wrapper below**, 2026-10-21 UTC. No actual memory reduction, larger-N feasibility or GPU throughput is established. This review does not execute the authorized systems session.

## Assignment and identity

Producer `asset-set-memory-probe-code-v1`, author `/root/asset_set_probe_code_v1_d56e94ea`; independent QA `asset-set-memory-probe-code-v1-qa`, reviewer `/root/asset_set_model_v1_qa_c3bcf484`. Requested and genuine runtime-observed reviewer STANDARD gpt-6.1-sol/medium; author likewise observed gpt-6.1-sol/medium with distinct agent. Current explicit user-scoped STANDARD review/developer exception covers this single activation-checkpointing remedy. Logical advanced routing floors are not actual advanced review. Global guards/permissions remain unchanged.

Consumed admitted runs/asset-set-memory-v1/probe-code-qa.after-model.route.json as the same continuing reviewer, matching actual identity. Initial concurrency block remains preserved; current assignment was admitted normally after prior model QA finished. Normal ROOT current router invocation and explicit review-exception succeeded before report writes, using existing scoped config/state. Runtime session01a15918-fef0-7b02-a219-37ac319e8679, client0.163.0, observed2026-10-21T00:37:22.547Z, observation digest9937a4c5d5f8ce67a6ddf17aadc4716844ec91a48bdb6efa25cff5ba6417ddfd.

ROOT=/home/linde/Desktop/crypto-predictor; QA worktree ROOT/.worktrees/router-qa; owned output only docs/QA_ASSET_SET_MEMORY_PROBE.md. Read shared INTERFACES.md, all three producer files, existing approved helpers and fixed wrapper. No source/receipt edits, GPU job, model weight/data access, acquisition interaction or old-suite rerun.

## Frozen scope and reference bindings

systems/ and learned-stats/ denote isolated worktrees under ROOT/.worktrees. All producer hashes match admitted freeze. Checkpointed model report remains9afa453aaca32014c5f79044cf24d2df9e890f81d81fa67b957c45caeee491f0. All original seven source hashes independently match ROOT/runs/asset-set-v1/code-qa-receipt.json; old source/approval scopes are byte-identical.

| File | SHA256 |
|---|---|
| systems/docs/ASSET_SET_MEMORY_DESIGN.md | 7ba706bf5812ddd28eddf384edbfcda45be2c98ad13c7c0f4139ba63300657c9 |
| systems/scripts/probe_asset_set_memory.py | 77f502f95f6d4bb4ed53a00deeaaf2e7376201ddd2a70e5e094fabfefdc24bb4 |
| systems/tests/test_asset_set_memory_probe.py | 315b110610fea99c44c6b002041d69e37a0afbbea1f0a0d4cc67c19d874e4bd7 |
| learned-stats/crypto_predictor/asset_set_checkpointed.py | 5fd9d443485d57af0cf2510c533ab1017afd5f7e8ffe64c60647033f9dfcd006 |
| learned-stats/tests/test_asset_set_checkpointed.py | ba965a77475d33300568ca37eff6129f62e7f606fccc8005541e9722a78d7793 |
| ROOT/runs/asset-set-memory-v1/approved_probe_once.py | 287fa20e35881e58a7593afb4787b51f4d7238aafa0de7f100e716c8409a9d60 |

Immutable original actual-model comparison manifest is f5e99ec89fd6cffacb1e86525f247c860fb0f04a161e6c5df3d94025548f74f4. Independent check read that primary artifact and reproduced its exact N4 rejection calculations; no convenience summary was substituted.

## Findings

No blocking finding remains. The driver is separately selectable and explicitly imports CheckpointedAssetSetPhi4Model with activation_checkpointing=True. No global monkeypatch/stealth replacement of the old runner. AST-level comparison of run() against the approved original shows only reference diagnosis/execution metadata, explicit constructor, baseline-record persistence and observed-update wrapper changes. Loading/quantization/40-layer audits, single base load, sequential ranks0/8, full encoder, optimizer/valid-cell weighting, checkpoint/resume, invariants, frozen quant-state fingerprints, stop/cleanup and deadlines retain the original code path.

admit_next is the SAME original function object. Original cap11100MiB, minimum256MiB increment, quadratic projection,512MiB spare and time reserve are unchanged. Baseline uses whole-device total-minus-free immediately after model+CPUoptimizer construction and before warmup/gradients. It is not inflated with post-update storage or allocator totals. Reference N2 baselines9411/9453MiB and peaks10325/10372MiB reproduce projections13067/13129MiB exactly. Increment attribution remains explicitly unknown, rather than being mislabeled activations. capture_baseline's observed_monotonic is captured immediately before its snapshot call; it is a call-boundary marker, not a precise hardware measurement timestamp.

SavedTensorInventory retains only numeric storage keys/counts and no observer tensor/graph references. Preexisting parameter/buffer/nested quant-state storage is distinguished from newly encountered saved storage. Pack returns detached same-storage alias only as autograd's saved payload, without cloning/offloading or replacing connected computation inputs/outputs. The observer wraps the unchanged complete_update and restores forward hooks/optimizer callback in finally. CPU tests and independent GC checks support no observer-held graph cycle or duplicate gradient buffer. An inventory union is not a simultaneous activation peak: batch input storage may be counted as new, addresses can be reused, internal checkpoint/custom autograd saves may be invisible, and workspaces/reservation/external allocations are excluded. These limitations are documented and must accompany actual results.

Forward/backward/finalized/optimizer/clear boundaries store numeric guarded measurements. Synchronization/telemetry waits add overhead; comparison with historical timings is instrumented feasibility, not an unbiased throughput benchmark. Two observed updates per cell carry saved-tensor summaries; checkpoint/resumed update reuses the original checked helper and is not claimed to have the same observer coverage.

Fixed wrapper requires current original/model/new-probe formal approvals, exact twelve-source receipt, report/self hashes, checkpointing=true and immutable-reference authorization, genuine observed operator matching fresh effective GPU route, and existing project shared-lock launcher. It rejects overrides/prior launch evidence and fixes one600s-postload/1200s-overall synthetic session, no retry/offload/precision/encoder alternative. Host timeout1190s plus8s cleanup retains existing process-group termination. Reused hard watchdog/loading sidecar,11100MiB/3s DeviceGuard, ProcessTelemetry and allocator tightening/margin remain unchanged.

## Checks actually run

All commands from QA worktree, CUDA_VISIBLE_DEVICES='', PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 where relevant, OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1.

1. `/home/linde/Desktop/crypto-predictor/.venv/bin/python -c 'import sys; sys.path.insert(0,"/home/linde/Desktop/crypto-predictor"); import pytest; raise SystemExit(pytest.main(["-q","/home/linde/Desktop/crypto-predictor/.worktrees/systems/tests/test_asset_set_memory_probe.py","-p","no:cacheprovider"]))'` — exit0, **10 passed in6.11s**, runs/asset-set-memory-probe-qa/tests-final.log. Tests exact admission/baseline/source receipts, storage alias accounting, hooks/callback cleanup, toy update/moment equality and actual installed three-layer tiny Phi3 rank0/8 instrumented/uninstrumented exact parameters/moments across two updates. No actual14B/GPU. Initial direct pytest command imported stale QA-worktree highres_memory and had two ImportErrors/eight passes; explicit ROOT precedence fixed test invocation without source change. Initial log retained.
2. Same CPU interpreter `runs/asset-set-memory-probe-qa/independent.py` — exit0, all checks PASS, independent.log. Reproduces actual primary historical admissions; verifies observer object is garbage-collected after success and measurement exception, recursively checks returned evidence contains no tensors, gradients clear, and callback/hooks restore. CUDA remained uninitialized.
3. Full bounded run() AST-source diff, exact hashes for new probe/model/wrapper and all old source bindings, immutable reference comparison, git diff --check for owned report — exit0. Original33/30 suites and completed model10checks reused without repetition.

## Limits and next gate

This establishes code/CPU correctness only. No direct allocation defect was demonstrated; targeted approved optimizer inspection shows native .grad, CPU masters/moments and per-microstep backward without retain_graph. Actual checkpointed quantized memory/timing and whether the EXACT conservative rule admits N4/8/12 remain unmeasured. A decline remains distinct from OOM/infeasibility. Diagnostic persistence is best-effort under storage failure; reviewed hard-stop path remains authoritative even if manifest is running. Existing checkpoints39/352, acquisition PID3326889, original results and approvals remain untouched. Only a separately host-approved, systems-owned locked session and independent actual-artifact review can establish measured benefit. No real fitting, holdout scoring, forecast skill or profitability claim.
