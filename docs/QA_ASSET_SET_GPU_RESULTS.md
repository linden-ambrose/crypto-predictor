# Independent QA: actual asset-set synthetic GPU results

Outcome: **PASS for the saved bounded systems/correctness evidence: microbatch1/N2, rank0 and QK-only rank8**, 2026-10-20. N4 was declined by conservative measured-headroom admission for both variants; N8/N12 were unattempted. This does not show larger sets cannot fit, and establishes no forecast skill or profitability.

## Assignment and actual identities

Producer `asset-set-gpu-v1`, systems operator `/root/asset_set_probe_code_v1_d56e94ea`; independent QA `asset-set-gpu-v1-qa`, reviewer `/root/asset_set_model_v1_qa_c3bcf484`. Requested and genuine runtime-observed reviewer identity are STANDARD gpt-6.1-sol/medium; operator identity is likewise gpt-6.1-sol/medium with distinct agent. User's exact scoped STANDARD exception covers this asset-set model/profiling/results review. Logical advanced floors/mapping are not actual advanced execution. No global policy or permission change.

Consumed preregistered ROOT/runs/asset-set-v1/gpu.qa.route.json: offline fallback:live_disabled, zero provider attempts, effective identity matched this continuing independent reviewer. Normal invocation and scoped review-exception succeeded before report writes. Reviewer runtime session01a15918-fef0-7b02-a219-37ac319e8679, client0.163.0, observed2026-10-20T22:15:32.589Z, observation digest98a24aaf48c6c12d24a61f0779d755c74c25ebf2ebd663d6514eeded4039463d. Producer runtime/session and fixed-host route were checked independently in saved gpu.identity.json and gpu.route.json; actual model/effort match effective route before launch.

ROOT=/home/linde/Desktop/crypto-predictor. QA worktree ROOT/.worktrees/router-qa; sole owned output docs/QA_ASSET_SET_GPU_RESULTS.md. Producer report was read directly from systems, source/receipts unchanged. Architecture/workflow/routing constraints remain applicable. Existing exact model/profiler code PASS is reused; no33/30-test rerun, GPU initialization/workload, real dataset access or weight reload occurred. Two earlier code FAILs and their archives remain historical facts.

## Independently verified artifact hashes

systems/docs denotes ROOT/.worktrees/systems/docs. All other paths relative to ROOT. Primary artifacts were checked directly, not trusted via convenience actual-summary.json. Both large checkpoint digests were independently streamed.

| Artifact | SHA256 |
|---|---|
| systems/docs/ASSET_SET_GPU_RESULTS.md | 80992eb0bcd3700132a939d75bfeab81b8d2772f9b351e9428733836fefb6bd1 |
| .worktrees/systems/runs/asset-set-v1/actual-probe/loading-snapshot.json | 85677b52b503ea9b237acd91e23ccb43ac623c9d80c4d96754d7ad6b3145aa82 |
| .worktrees/systems/runs/asset-set-v1/actual-probe/manifest.json | f5e99ec89fd6cffacb1e86525f247c860fb0f04a161e6c5df3d94025548f74f4 |
| .worktrees/systems/runs/asset-set-v1/actual-probe/progress.json | 09d99fe04350ca82d654b1c9b8bebcec52e405ab2ae3ee930714c31581fbda31 |
| .worktrees/systems/runs/asset-set-v1/actual-probe/rank0.pt | 97168998b275f39263f21e4768940aaa942d5d2a040602406c505cf1aa9acf60 |
| .worktrees/systems/runs/asset-set-v1/actual-probe/rank8.pt | d790d8e74f34b6b2847ff2f7244dec0e02a9cee14077959f37fba577d729ee77 |
| runs/asset-set-v1/gpu.execution.json | 2d69e52896a8f08c5af7c848b6bd1d706cdc0c3f08df857df9831f6b369a095b |
| runs/asset-set-v1/gpu.route.json | 257d2953737cc04fd242b56345ab324dbaa24f2ad0b366e7c3d8f532576e34c1 |
| runs/asset-set-v1/gpu.identity.json | b393a810fffd3f4ee9c8229ff04c814fc28eda72f0d9835e55ba9c7c49f789bc |
| runs/asset-set-v1/gpu-job.log | eac3806d7ac03a761d1c3cd2c2c062abcf81ee8079aee09d845cc954302d54e5 |
| .worktrees/systems/runs/asset-set-v1/cleanup-receipt.json | 43bae96e413d7473cc3d40bb95505dcb354f323fc8507705dcd473e98a17526b |
| runs/asset-set-v1/code-qa-receipt.json | 6e7e4b58d1c1781863a77d62aaceedf72585fa95b474886cc850976cd7dc3046 |
| runs/asset-set-v1/approved_probe_once.py | 98ee0aa0a143127ee7ffba955c165171f3a689ca5360270f175403970960a4fd |

Current seven-source bindings match manifest, receipt and actual ROOT execution bytes; referenced model/probe review-report hashes match their frozen reports:

| Source | SHA256 |
|---|---|
| scripts/probe_asset_set.py | a1a0a5133f068e1aaf4ec0330cdf150063fa905392e0d1081912ee7bf1a99f67 |
| tests/test_asset_set_probe.py | 95bb446ceb92dd0212cd65200815a23aa897ca6d8c62a63b390f35af462c6ed9 |
| docs/ASSET_SET_GPU_PROBE.md | 7851e6304ff75a3b568ac4b824f96ab51e9762fedcb5f4fcbe80e67f44e931cc |
| crypto_predictor/asset_set_model.py | 03749159f0667ba836e0f26fbdd07be294c735acf409fa318b7091075e336c4d |
| crypto_predictor/asset_set_attention.py | b3e16ea0b274488931ff6b16c29f827711caabd3966a4abf9c9f1a96e7c2b6a9 |
| crypto_predictor/asset_set_optim.py | e26b6a45965b28263763dd182b7d9c1ed64b77da39448cf9dbe3987d708e0b82 |
| crypto_predictor/asset_set_checkpoint.py | 58249901b8a3de838229e79cff5237f45df80ec26706cab8b9a16a4190b81530 |

## Verification actually performed

Command from QA worktree, OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1:

`/home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python runs/asset-set-gpu-qa/inspect_primary.py > runs/asset-set-gpu-qa/checks.log 2>&1`

Exit0, all assertions PASS. Independent retained script and verified-summary.json record exact checks/results. Read-only CPU mmap checkpoint loading verified every custom trainable and Adam moment tensor is finite with exact names/shapes, nonnegative second moments and saved step2. CUDA remained uninitialized. Additional source/receipt/report reads, current-source hashes, prior official-verification evidence digest comparison and git diff --check for this report passed. This review did not independently rehash29.3GB official weights; it checks the actual run's full verification receipt against the existing pinned reviewed manifest and source enforcement.

## Reconciled systems result

One fixed host-approved launch exited0. Saved wrapper interval260.252282s is below1200s; weight load85.582611s; recorded post-load elapsed105.448072s is below600s. Existing shared ROOT/.gpu.lock is recorded by launcher and manifest. Fixed command matches approved synthetic-only wrapper, sources/report/self gates and no-retry authorization. No second session or altered precision/offload/encoder is implied.

Actual evidence contains one loaded pinned Phi-4 base,160 unique NF4 nested BF16 projections and40 per-layer QKV audits: Q[0:5120],K[5120:6400],V[6400:7680]. Production encoder17600→5120 retains100629504 parameters. Rank0 and rank8 run sequentially; initial zero-adapter parity errors[0,0]. Each measured N2 cell completes two CPU AdamW updates with native gradients accumulated over6/5 valid cells, normalized by11; each checkpoint-resumed update adds one6-cell update. Total six full updates/ten microsteps. No accumulation over distinct sets creates larger all-to-all context.

| Measurement | Rank0 | Rank8 |
|---|---:|---:|
| First full update seconds | 4.599083 | 4.841653 |
| Second full update seconds | 3.983209 | 4.361738 |
| Trainable elements | 100731910 | 106056710 |
| Actual unique trainable bytes | 402927640 | 424226840 |
| Peak allocated MiB | 8864.09 | 8905.93 |
| Peak reserved MiB | 9228 | 9270 |
| Observed cell conservative peak MiB | 10325 | 10372 |

Recomputed whole-session sampled conservative peak total-minus-free is10372MiB, below11100MiB. All1396 saved samples have consecutive sequences, finite chronological acquisition/receipt/consumption ordering, query duration≤2s, receipt-to-first-consumption≤3s and conservative memory≤cap. Maximum observed receipt-to-first-consumption lag0.844025s and query duration0.183219s reconcile with producer. Quotas only tighten, account for external/nonallocator use and128MiB margin. The retained loading sidecar distinguishes its last sample633 from quota sample2, preserves original clocks/ages and reports loading completion; it is not current post-run telemetry.

Every required encoder/identity/token_norm/mean/variance/Q/K group has finite nonzero gradients and sampled update evidence. Rank8 later A gradients are nonzero; initial zero A gradients follow zero B initialization. All actual saved per-parameter gradient norms are finite. Trainable update evidence samples leading1024 elements per parameter, not full parameter changes. Complete frozen-base fingerprints including quantization state are identical before/after both variants:363820540a83111857dcc371f290865d2d8664d88974495a6f160dde26b6b64b.

Permutation errors[0,0], exact masked-NaN invariance/all-masked finite zeros, and both directions of cross-asset influence reconcile. Rank8 reports zero V-delta reconstructions for all40 layers. This is structural QK-only evidence plus frozen-base hashing, not an exhaustive independent raw-V activation comparison at every layer; the approved attention code and earlier tests supply that implementation context.

Strict checkpoints contain no backbone trainables/weight duplication; exact registry12, rank/config, synthetic preprocessing, all per-asset horizon scales, sampler/progress, RNG and complete CPU AdamW state are present. Independently inspected trainable counts/bytes match accounting; group rates/preset and complete finite moments at step2 match two pre-save updates. Torch/NumPy/Python RNG schemas are accepted by CPU generators; saved single-device CUDA RNG bytes were inspected structurally without CUDA restore. Actual run reports exact prediction reload errors[0,0], CPU-master equality and complete resumed update. No independently uninterrupted next-update trajectory was measured; this limit is preserved. Recorded checksum validates saved artifacts but cannot reproduce GPU prediction parity without a rerun, which was deliberately not performed.

Saved post-exit cleanup receipt records absent probe3960428/telemetry3961105, shared-lock reacquisition and empty compute-process listing. Launcher exit0 follows its reviewed process-group cleanup path. Reviewer verifies that saved receipt and timestamps, not a new current hardware query. Telemetry worker exit-15 is consistent with expected termination and zero acquisition errors.

## Boundaries

The single authorized synthetic session is consumed. N4 projected admission13067/13129MiB plus512MiB spare was denied; N8/N12 untested. This is evidence of N2 feasibility under these exact measured settings, not maximal capacity, training throughput or a real-training schedule. Telemetry can miss brief peaks; saved first-consumption ages do not enumerate every guard-check age, though reviewed live guards enforce3s freshness. Storage inventories are distinct from allocator and whole-device peaks. Full frozen-hash/parity assertions were executed by reviewed systems code and reconciled from artifacts; this QA independently rehashed outputs and inspected checkpoint state without reloading the base.

No acquisition PID3326889 interaction, real preprocessing fit, synchronized real-data assembly/split audit, checkpoint39/352 change, holdout evaluation, forecast skill/calibration/profitability claim or production training approval. Future real-data work requires its own audited dataset, prespecified experiment and measured schedule; no rerun is authorized by this report.
