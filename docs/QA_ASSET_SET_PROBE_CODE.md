# Independent asset-set profiling code QA — authorized final correction

Outcome: **PASS for the exact seven-source profiling/model scope and fixed external wrapper below**, 2026-10-20. Both original findings are closed. This is implementation/CPU evidence only; no actual GPU feasibility, model-weight integrity or forecasting result is established.

## Assignment and identity

Same producer `asset-set-probe-code-v1`, systems author `/root/asset_set_probe_code_v1_d56e94ea`; same independent QA `asset-set-probe-code-v1-qa`, reviewer `/root/asset_set_model_v1_qa_c3bcf484`. Requested and runtime-observed reviewer are STANDARD gpt-6.1-sol/medium; author is likewise observed gpt-6.1-sol/medium with distinct identity. Logical advanced routing floors do not imply actual advanced review. Current explicit user approval covers this final narrow loading-evidence correction and exact STANDARD review. No global guard or permission change.

Producer's explicitly authorized signed per-task+1 preserves its two recorded implementation failures. QA retains its prior signed failure metadata1; successful reviewer FAIL verdicts are producer failures, not new failed QA executions. Both failed reports and signed history remain intact. ROOT current router admitted this SAME QA task offline, authorize_live=False, fallback:live_disabled with zero provider requests; saved runs/asset-set-v1/probe-code.qa.third.route.json/provenance. Effective handoff matched this continuing reviewer. Normal invocation and exact review-exception succeeded before report writes. Reviewer runtime session01a15918-fef0-7b02-a219-37ac319e8679, client0.163.0, observed2026-10-20T17:46:03.529Z, observation SHA2568c668c6a96f297a0e002fa2c2bc909f626906bfe8c368dad8810d15dc61912fb.

ROOT=/home/linde/Desktop/crypto-predictor. Owned output is only docs/QA_ASSET_SET_PROBE_CODE.md in ROOT/.worktrees/router-qa. Read current authorization scope profiler-loading-correction.md, source/tests/document and relevant existing watchdog/atomic writer/telemetry/guard callsites. Producer source was read directly, not edited. This final review reuses unchanged model-core33PASS and previously checked optimizer/quantization/accounting/guard/wrapper behavior; no model-suite rerun.

## Exact frozen hashes

systems/ and model/ denote their isolated worktrees under ROOT/.worktrees. All seven source hashes match prior model freeze and final admitted probe freeze; external overseer wrapper remains unchanged. Relevant later edits require renewed review.

| Path | SHA256 |
|---|---|
| systems/docs/ASSET_SET_GPU_PROBE.md | 7851e6304ff75a3b568ac4b824f96ab51e9762fedcb5f4fcbe80e67f44e931cc |
| systems/scripts/probe_asset_set.py | a1a0a5133f068e1aaf4ec0330cdf150063fa905392e0d1081912ee7bf1a99f67 |
| systems/tests/test_asset_set_probe.py | 95bb446ceb92dd0212cd65200815a23aa897ca6d8c62a63b390f35af462c6ed9 |
| model/crypto_predictor/asset_set_attention.py | b3e16ea0b274488931ff6b16c29f827711caabd3966a4abf9c9f1a96e7c2b6a9 |
| model/crypto_predictor/asset_set_checkpoint.py | 58249901b8a3de838229e79cff5237f45df80ec26706cab8b9a16a4190b81530 |
| model/crypto_predictor/asset_set_model.py | 03749159f0667ba836e0f26fbdd07be294c735acf409fa318b7091075e336c4d |
| model/crypto_predictor/asset_set_optim.py | e26b6a45965b28263763dd182b7d9c1ed64b77da39448cf9dbe3987d708e0b82 |
| ROOT/runs/asset-set-v1/approved_probe_once.py | 98ee0aa0a143127ee7ffba955c165171f3a689ca5360270f175403970960a4fd |

## Closed findings

**F1 closed, including the previously missing loading interval.** tighten() now records the applied quota plus its original telemetry sample; run() commits the pre-load manifest and invokes begin_loading() before from_pretrained. The existing watchdog publishes a bounded atomic loading-snapshot.json before entering the loader, updates it approximately every0.5s independently of loader completion, and attaches final guard/timeout reason when possible. Snapshot contains loading phase/monotonic marks, last accepted telemetry sequence/original receipt, receipt age/freshness,11100MiB cap, observed conservative use and quota status/original measurement age. A new snapshot timestamp never refreshes old telemetry or quota measurements. Missing values/stop reasons are explicit unknowns; current unsampled device use is explicitly unknown.

The watchdog reads existing accepted CPU telemetry records and makes no CUDA queries. Atomic replacement/fsync uses the existing durable writer. Guard/timeouts keep the same os._exit125/124 path, and diagnostic exceptions cannot prevent termination. Sidecar/terminal receipts remain separate from committed results. Normal exception allocator diagnostics remain independently guarded; primary failure survives diagnostic/cleanup errors. Post-load accounting and completed/in-flight cells remain retained. A process killed externally can only preserve its last committed snapshot and cannot invent its stop reason.

**F2 remains closed.** The prior corrected observed family/layer parameter, frozen quant-state, gradient, CPU-master and optimizer-state inventories are unchanged. Logical bytes and deduplicated underlying storage remain distinguished from allocator and sampled whole-device measurements. Earlier exact-accounting fixtures and current30-test suite validate those semantics.

## Checks actually run

Commands ran from ROOT/.worktrees/router-qa with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1.

1. `/home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q /home/linde/Desktop/crypto-predictor/.worktrees/systems/tests/test_asset_set_probe.py -p no:cacheprovider` — exit0, **30 passed in23.51s**, runs/asset-set-probe-third-qa/tests.log. Includes all unchanged26checks plus clock/unknown tests and three subprocess persistence tests. Actual candidate run(), existing DeviceGuard and real watchdog thread execute around mocked device/telemetry/loader boundaries. Real exit125 during blocked loader retains current sequence3/cap failure reason and applied quota from sequence1; real SIGKILL retains readable sequence2 snapshot with unknown stop; later snapshot/receipt writes failing still cause exit125 and preserve pre-loader snapshot. CUDA boundary mocks reject watchdog-thread calls. No14B model is loaded.
2. Same CPU interpreter `runs/asset-set-probe-third-qa/independent.py` — exit0, all checks PASS; runs/asset-set-probe-third-qa/independent.log. Independently validates pre-load atomic sidecar, stale-to-fresh sample progression, original quota timestamp/age despite new telemetry, future receipt classified unknown, timeout exit124 even when both snapshot/receipt writes raise, and unchanged prior manifest/snapshot bytes.
3. Independently matched final three producer hashes, four model hashes, fixed wrapper and prior report archives; targeted source/callsite review; git diff --check for this report — exit0.

Initial report archive remains SHA25659a2893428448b3be2ed2125a491bbde4c9aec2719fac384eb8946d226c01266; second-cycle archive remains afd2c3178b94970bfdf7860ffcfe28f96971e5a16dd1569d09d1f16dc9d280d7. Frozen model report remains4fd0999af53f9efe72f48a33f51724f571a0192a8c6f8ae7d928560b2d3920d5. No prior FAIL or test evidence was removed or reinterpreted as a PASS.

## Preserved behavior and limits

The reviewed full5120 encoder,40-layer noncausal/no-RoPE attention and160 NF4 nested BF16 projections remain exact production requirements. Rank0 then rank8 execute sequentially with one base and one custom encoder; N2 starts each variant, and N4/8/12 require measured conservative memory/time admission. No unattempted N12 can be labeled unfit. Complete CPU AdamW updates/native GPU accumulation use actual valid-cell counts, separate clipping and independently checked gradient/update groups. Sampled trainable updates cover1024 elements per parameter; frozen parameter/buffer/quant-state integrity uses complete hashes. Checkpoint strict prediction/masters/resumed-update evidence is conditional on time reserve; uninterrupted trajectory parity remains explicitly unmeasured. These unchanged implementation checks are not fresh actual-model measurements.

Wrapper98ee0aa0... still requires current formal model/probe PASS plus exact source/report/self hashes and fixed synthetic authorization, records matching observed systems-worker model/effort after fresh GPU-true routing, and launches through existing shared-lock gpu_job boundary. One600s post-load/1200s overall session,11100MiB cap,3s freshness and no OOM/reconfiguration retry remain unchanged. Whole-device samples can miss short spikes; allocator quotas control only the process allocator. Diagnostic writes can fail or hang outside exception handling guarantees: successful persistence is not guaranteed under arbitrary storage failure. On write exceptions termination still occurs, and a manifest may remain running; launcher exit code and any terminal receipt govern interpretation. No claim of guaranteed receipt delivery after SIGKILL or disk failure is made.

No GPU workload, real NVIDIA measurement, official-weight hashing/load, data access/fitting, acquisition PID3326889 interaction or checkpoint39/352 change occurred in this review. Actual execution still requires current full official integrity checks, systems ownership, exact host approval and shared lock. No forecast skill, calibration, profitability or production training approval follows. The authorized synthetic GPU session and its actual artifacts remain a separate systems execution/result-review milestone.
