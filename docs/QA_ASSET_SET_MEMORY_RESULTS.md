# Independent QA: actual checkpointed asset-set memory results

Outcome: **PASS for saved synthetic systems/correctness evidence at B1/N2, rank0 and rank8**. Checkpointing did not unlock a larger admitted set under the unchanged rule. N4 was declined; N8/N12 unattempted. This does not establish that larger sets cannot fit, forecast skill or profitability.

## Assignment and identity

Producer `asset-set-memory-gpu-v1`, systems operator `/root/asset_set_probe_code_v1_d56e94ea`; independent QA `asset-set-memory-gpu-v1-qa`, reviewer `/root/asset_set_model_v1_qa_c3bcf484`. Requested and genuine runtime-observed reviewer STANDARD gpt-6.1-sol/medium; operator likewise observed gpt-6.1-sol/medium with distinct identity. Current user-scoped STANDARD exception covers the activation-checkpointing remedy and its independent artifact review. Logical advanced floors/mapping are not actual advanced review. Global permissions/policy unchanged.

Consumed admitted runs/asset-set-memory-v1/gpu-qa.route.json as this continuing independent reviewer with matching model/effort. Normal ROOT current router invocation and exact review-exception succeeded before writes. Reviewer session01a15918-fef0-7b02-a219-37ac319e8679, client0.163.0, observed2026-10-21T00:48:44.248Z; observation digest93710d9812bb9fc000f48e526682689dbb87331d5e60c41fc9ba59dfd0d7aa07. Saved actual GPU route and operator observation were checked against each other and fixed command.

ROOT=/home/linde/Desktop/crypto-predictor; QA worktree ROOT/.worktrees/router-qa; only owned output docs/QA_ASSET_SET_MEMORY_RESULTS.md. Read producer report and primary evidence, shared memory scope, approved model/probe code and relevant unchanged controls. Existing code QA is reused without unrelated tests. No producer edits, GPU rerun/base load, real-data access or acquisition/checkpoint changes.

## Exact verified artifacts and source scope

systems/docs denotes ROOT/.worktrees/systems/docs; other paths relative to ROOT. Hashes independently streamed, including both new checkpoints. Convenience summaries/producer checkpoint-inspection receipts were not substituted for primary inspection.

| Artifact | SHA256 |
|---|---|
| systems/docs/ASSET_SET_MEMORY_RESULTS.md | 6a87b722877c3ab7300202eef66eb8309d6d52f210d6d62c8eac611256e2e8cf |
| .worktrees/systems/runs/asset-set-memory-v1/actual-probe/loading-snapshot.json | fb0c241ff65feb8b38bf1084026ee7b9bea96a66660986ffd1310f185bd8cb76 |
| .worktrees/systems/runs/asset-set-memory-v1/actual-probe/manifest.json | 4400614951072b6982f2dd272e26ba62ba0092d4e0abdf19cf2e6630694c791a |
| .worktrees/systems/runs/asset-set-memory-v1/actual-probe/progress.json | f36202a5c54f864ed32cc0d1efd1afec8e1cae56bb76c82c229f6dfcce9e924a |
| .worktrees/systems/runs/asset-set-memory-v1/actual-probe/rank0.pt | 3c20b577612f9a1e94b36b0714a59408968a8e4c35fc6fcfd413dca1c97343a2 |
| .worktrees/systems/runs/asset-set-memory-v1/actual-probe/rank8.pt | e3b28f960c75ee6c5399abcfcb767ba101207fb59f5a0a9d3365c10e33517046 |
| runs/asset-set-memory-v1/gpu.execution.json | 3c33a028a21d19d07d269068d54a0df9a270ff08e530b92265cb11ba37b40f00 |
| runs/asset-set-memory-v1/gpu.route.json | b2e75dbaa072ee8179d1eb158f3e33927a6de46ff50f765a909feba0d6fdc6f4 |
| runs/asset-set-memory-v1/gpu.identity.json | 3dcc3818521f96c74073149fc24554640893f04b7cfc1e1cfdf691a250742811 |
| runs/asset-set-memory-v1/gpu-job.log | 422a567b2ccc8119797e34df23643ac7b7c8a86739b21bc18c808b3adaf43915 |
| .worktrees/systems/runs/asset-set-memory-v1/cleanup-receipt.json | a9ddac2e04533799f7f43f77b12c130c6bd25001df14804487fa241d47006db1 |
| runs/asset-set-memory-v1/code-qa-receipt.json | ee475a537329011e97f911dd5c2dac4ea2b15c8ed05e04a43d89595cffe2acbe |
| runs/asset-set-memory-v1/approved_probe_once.py | 287fa20e35881e58a7593afb4787b51f4d7238aafa0de7f100e716c8409a9d60 |

All twelve execution source hashes match receipt, manifest and actual ROOT files. Referenced model/probe reports match their frozen receipt hashes; fixed wrapper287fa20e... remains unchanged:

| Source | SHA256 |
|---|---|
| scripts/probe_asset_set.py | a1a0a5133f068e1aaf4ec0330cdf150063fa905392e0d1081912ee7bf1a99f67 |
| tests/test_asset_set_probe.py | 95bb446ceb92dd0212cd65200815a23aa897ca6d8c62a63b390f35af462c6ed9 |
| docs/ASSET_SET_GPU_PROBE.md | 7851e6304ff75a3b568ac4b824f96ab51e9762fedcb5f4fcbe80e67f44e931cc |
| crypto_predictor/asset_set_model.py | 03749159f0667ba836e0f26fbdd07be294c735acf409fa318b7091075e336c4d |
| crypto_predictor/asset_set_attention.py | b3e16ea0b274488931ff6b16c29f827711caabd3966a4abf9c9f1a96e7c2b6a9 |
| crypto_predictor/asset_set_optim.py | e26b6a45965b28263763dd182b7d9c1ed64b77da39448cf9dbe3987d708e0b82 |
| crypto_predictor/asset_set_checkpoint.py | 58249901b8a3de838229e79cff5237f45df80ec26706cab8b9a16a4190b81530 |
| crypto_predictor/asset_set_checkpointed.py | 5fd9d443485d57af0cf2510c533ab1017afd5f7e8ffe64c60647033f9dfcd006 |
| tests/test_asset_set_checkpointed.py | ba965a77475d33300568ca37eff6129f62e7f606fccc8005541e9722a78d7793 |
| scripts/probe_asset_set_memory.py | 77f502f95f6d4bb4ed53a00deeaaf2e7376201ddd2a70e5e094fabfefdc24bb4 |
| tests/test_asset_set_memory_probe.py | 315b110610fea99c44c6b002041d69e37a0afbbea1f0a0d4cc67c19d874e4bd7 |
| docs/ASSET_SET_MEMORY_DESIGN.md | 7ba706bf5812ddd28eddf384edbfcda45be2c98ad13c7c0f4139ba63300657c9 |

## Independent checks

From QA worktree with CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1:

1. `/home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python runs/asset-set-memory-gpu-qa/inspect_primary.py` — exit0, all assertions PASS, checks.log and verified-summary.json. Streamed all producer-table artifact digests/sizes; checked source/report/wrapper bindings, route/operator identities, time bounds, complete quantization/layer audits, groups/updates/invariants/frozen hashes,1424 telemetry samples and saved cleanup. CPU mmap inspection of both full checkpoints checked every finite trainable/moment, names/shapes/group rates, step2, registry/config/execution flag, preprocessing/scales/progress and RNG schema. CUDA stayed uninitialized.
2. Same interpreter `runs/asset-set-memory-gpu-qa/compare_saved.py` — exit0, all assertions PASS, comparison.log/comparison.json. Rehashed immutable old manifest and both old checkpoints; independently compared every saved custom parameter and native Adam moment/step tensor against the new scratch checkpoints in bounded CPU chunks. All tensor differences are EXACTLY0 for both ranks. Torch and CUDA RNG bytes are equal. This is full checkpoint-after-two-updates parity across the saved runs, extending the producer's sampled update evidence. It is not a rerun or independently uninterrupted third-update trajectory.
3. Recomputed original/reference and current baseline/admission equations, phase/observer semantics, current-source and prior verification-evidence digests; git diff --check for this report — exit0. Official29.3GB model weights were not independently rehashed here; actual run's full integrity receipt matches pinned reviewed evidence and enforced source path.

## Reconciled outcome

One fixed host-approved session exited0. Wrapper261.114959s<1200s, load84.184s, recorded post-load110.962934s<600s. Existing ROOT/.gpu.lock is recorded; no retry/alternative model/offload/precision/encoder remedy. One pinned Phi-4 base,160 unique NF4 nested BF16 projections,40 actual QKV audits and exact100629504-parameter encoder were verified in artifacts. Separate checkpointed execution is explicitly enabled in manifest and strict checkpoint metadata.

Each rank completes two weighted full CPUAdamW updates over6+5 valid cells and one6-cell resumed update: six full updates/ten microsteps across both variants. All required group gradients and sampled updates are finite/nonzero, including Q/K with bounded first-step A exemption. Variance isolation follows unchanged approved objective/head code and prior tests; this session does not separately perturb uncertainty weight. Rank0/rank8 trainable counts100731910/106056710 and bytes402927640/424226840 match original; CPU masters/gradients/native moments and complete initialized step2 states reconcile. Before/after frozen base+quant-state fingerprint is unchanged363820540a83111857dcc371f290865d2d8664d88974495a6f160dde26b6b64b. Fingerprint assertions were executed by reviewed GPU code, not recomputed through a base reload in QA.

Initial zero-adapter parity[0,0], permutation errors[0,0], masked-NaN invariance/allmasked finite-zero, both directions of cross-asset influence and40 rank8 V-zero delta reconstructions reconcile. Structural V evidence and full frozen hashes do not constitute a raw activation comparison at every layer. Saved checkpoint prediction reload[0,0], exact CPU-master synchronization and full resumed updates pass; base weights are not duplicated. Original versus checkpointed saved weights AND Adam moments/steps are now independently demonstrated bit-identical at step2. Exact uninterrupted next-update parity remains unmeasured.

| MiB measurement | Rank0 old | Rank0 checkpointed | Rank8 old | Rank8 checkpointed |
|---|---:|---:|---:|---:|
| Prewarmup/pregradient whole-device baseline | 9411 | 9462 | 9453 | 9504 |
| Observed conservative N2 peak | 10325 | 10186 | 10372 | 10228 |
| Peak minus baseline | 914 | 724 | 919 | 724 |
| Allocated peak | 8864.09 | 8851.82 | 8905.93 | 8892.47 |
| Reserved peak | 9228 | 9134 | 9270 | 9176 |
| Same-rule N4 projection | 13067 | 12358 | 13129 | 12400 |

Baseline is captured in the original required phase after model/CPUoptimizer construction, before warmup/gradients. Recomputed current N4 projections use the original function/formula and unchanged512MiB spare;12870/12912MiB including spare exceed11100MiB. No N4 execution/OOM occurred. Baselines+51MiB, observed peaks-139/-144MiB, allocated peaks only-12.2744/-13.4551MiB and reservation-94MiB do not identify a checkpointing-only activation reduction. Different external/nonallocator conditions and added synchronized observation prevent causal attribution. The admission outcome is unchanged.

All1424 samples have consecutive sequences, valid acquisition/receipt/consumption order, query duration≤2s, first-consumption receipt lag≤3s and conservative use≤11100MiB. Session peak10228MiB, maximum first-consumption lag1.178952s and query duration0.260162s; zero recorded telemetry errors. Quotas only tighten with128MiB margin. These are sampled observations, not every guard-check age or continuous peak; reviewed live guards enforce3s freshness. Loading sidecar preserves actual sample/quota clocks and is not a post-exit hardware reading.

Both observed two-microstep updates record414 outer pack events and zero observer-held tensor references; instrumented phase order/guarded boundary measurements reconcile. New saved-storage union is not live activations: counts include inputs, possible address reuse and omit checkpoint internals/custom autograd fields/workspaces/external usage. No equivalent old inventory exists. Reservation increases350MiB after the second backward while endpoint native-gradient bytes stay fixed; this locates reservation behavior without identifying its allocation cause or authorizing another remedy. Instrumented step times6.069/5.397s and5.957/5.542s are slower than historical4.599/3.983s and4.842/4.362s, but include observer overhead and are not unbiased recomputation/real-training throughput measurements.

Saved cleanup receipt records absent probe4069357/telemetry4070145, shared-lock reacquisition and empty compute-process listing; launcher exit0 agrees with reviewed cleanup. Expected telemetry worker-15 and no errors reconcile. Reviewer inspected saved post-exit observations, without a new hardware query.

## Limits and disposition

The one authorized checkpointed synthetic session is consumed. Keep the selectable configuration and measured evidence; no larger admitted set or real-training schedule was established. No third remedy, follow-up GPU job, synchronized real dataset, fit/holdout evaluation, skill/calibration/profitability claim is authorized by PASS. Acquisition PID3326889, checkpoints39/352, original reports/artifacts and historical code approvals remain untouched. Any further memory change needs a separately scoped decision and independent code/result gates.
