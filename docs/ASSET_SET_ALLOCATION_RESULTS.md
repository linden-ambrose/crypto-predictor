# Actual shared-encoder allocation diagnostic — 2026-10-21

Outcome: **the one authorized diagnostic session passed synthetic systems checks for rank0/rank8 at B1/N2**. It captured actual shared incoming-gradient and bitsandbytes dequantization allocations and reuse. No duplicated per-asset or persistent second gradient buffer was demonstrated; no optimizer/model/admission correction was made. N4 declined under original_v1 for both variants, and N8/N12 were unattempted. This result does not establish forecasting value, larger-set feasibility, or a uniquely attributed global memory peak. Independent artifact QA is pending.

## Scope, identity and unchanged execution

Producer `asset-set-allocation-gpu-v1`; existing systems operator `/root/asset_set_probe_code_v1_d56e94ea`, requested and runtime-observed gpt-6.1-sol/medium. The user-scoped STANDARD developer/reviewer exception applies to this exact diagnostic/admission scope; logical QA floors are not claims of actual advanced-model execution. One standing-consent GLiDE decision admitted effective STANDARD sequential execution, matched the genuine observed operator, and recorded normal invocation before GPU work.

Executed fixed reviewed wrapper `ROOT/runs/asset-set-allocation-v1/approved_probe_once.py`, SHA256 `b8a96d4b2c5835ad74f5b3a1fa91a3a0215271e9694aa96418ffbd2cc2a780a8`, through specific supported host approval. It verified five formal code approvals, exact16-source/self and three review-report bindings, original_v1/512spare authorization, latest reference and genuine runtime, then existing shared-lock gpu_job launcher. One base load/session only. Earlier12 source bytes/results/approvals, acquisition and checkpoints39/352 stayed unchanged. No retry, custom backward, architecture/rate/clipping/precision/rank/encoder change or offload occurred.

Pinned Phi-4 revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`; full official current SHA256 preflight succeeded. Actual160 NF4 double-quant/BF16 projections and40 fused Q/K/V slices were audited. Same separate approved nonreentrant-checkpointed model, full100629504-parameter FP32 shared HistoryEncoder17600→5120, identity registry12, heads/horizons3/24/168 and approved GPU accumulation/CPU AdamW. Rank0 then8 reused one base. Torch2.7.1+cu128, transformers4.51.3, bitsandbytes0.50.2.

Synthetic seed7/data `fixed_generated_v1`; no real data, fit preprocessing, temporal split or holdout access. Per variant: two full weighted updates, two microsteps each with6+5 valid cells, then strict checkpoint/reloaded full6-cell update. Six updates/ten microsteps total across both variants. Separate accumulated sets never create joint context; each individual asset set retains all available-token attention.

## Evidence interpretation required by qualified code PASS

Generic dispatch records retain legacy `evidence="measured CPU tensor metadata"` even when `device="cuda:0"`. In this report those records mean **CPU-observed device/shape/dtype/storage-pointer metadata only**. They are not physical GPU allocation, free or peak proof. Weakref times describe Python tensor-wrapper lifetime only. Physical conclusions below require separate CUDA allocator action/block state plus matching pointer/size and relevant stack. Missing/truncated history is unknown. `free_completed` means allocator reuse is permitted; it does not mean reserved VRAM was returned to the device/driver.

Original CPU phase1 evidence remains unchanged (not rerun):10.219s actual full encoder/approved CPU optimizer at N2/N4, peak3383316KiB, projection343.75MiB shared incoming gradient independent of N; artifact SHA256 `8a9973bf8016ca2597e9fb86df87e8d76afac4c04def287d6b06c8ae2ae63420`. That CPU trace alone never established CUDA peak cause.

## Actual second-backward allocation and lifetime findings

Each first N2 update had1002 significant dispatch records, zero dropped events and zero retained observer tensor/graph references. Device-aware metadata recorded40 `bitsandbytes.dequantize_4bit.default` outputs `[35840,5120]` BF16,367001600bytes=350MiB, and one `aten.mm.default` incoming encoder gradient `[5120,17600]` FP32,360448000bytes=343.75MiB. These dimensions distinguish competing tensors. The physical evidence is more specific:

| Correlation | Rank0 | Rank8 |
|---|---|---|
| Incoming gradient pointer | 138725967265792 | 138725967265792 |
| Existing/persistent native gradient pointer | 138726336364544 | 138726336364544 |
| Retained350MiB alloc/free_requested/free_completed cycles at first snapshot | 29 /29 /29 | 23 /23 /23 |
| After-accumulate native pointer | same existing pointer | same existing pointer |

1. First incoming snapshot contains a CUDA allocator `alloc` for343.75MiB at incoming pointer138725967265792. Block snapshots show that pointer and native pointer138726336364544 both `active_allocated`, each343.75MiB. Projection hooks and matching `aten.mm` metadata connect that allocation to the incoming shared weight gradient; it is distinct from existing native `.grad`.
2. Retained350MiB allocator cycles use the same address138725967265792. Their saved stacks include installed bnb `backends/cuda/ops.py:432`, `functional.py:1063 dequantize_4bit`, and `autograd/_functions.py:384 backward`. Matching BF16 `[35840,5120]` metadata and allocator size/pointer/actions attribute these observed cycles to full gate_up dequantization. This is actual reuse, not merely a reserved-memory-size coincidence.
3. These350MiB cycles precede the343.75MiB gradient allocation at that address. They do not coexist as two distinct active regions at that same address. The original native gradient remains in its separate pointer; accumulation uses `aten.add_` and the after-accumulate hook retains that existing pointer.
4. At completed-backward/finalized-gradient/optimizer-complete snapshots, the region at incoming address is an **inactive350MiB block**, while native `.grad` remains active343.75MiB. The incoming free action itself has rolled out of the finite history by those snapshots; inactive block state supports availability for reuse by the snapshot, but exact incoming free-action timing is unknown.
5. After zero_grad, the native gradient has explicit `free_requested` and `free_completed` actions for343.75MiB and its region is inactive350MiB. Both blocks remain reserved/inactive; this is not evidence of whole-device VRAM release.

Twelve snapshots total (six per instrumented rank) stayed within512 filtered large events/64 large blocks/8 prioritized frames each. Every8192-entry history ring reached its bound and may have wrapped; first snapshots retain only29/23 complete350MiB cycles, while device metadata observed40 calls each. No filtered-event truncation occurred in saved snapshots, but ring loss prevents a complete lifetime history for every call. Snapshot monotonic start/end timestamps bound observation; action ordinals have no wall-clock timestamp. Python wrapper death, allocator free-request and allocator completion are distinct.

The trace demonstrates both real shared temporaries and reuse, and rules out the claimed persistent/per-asset duplicate in this observed path. It does **not** prove which allocation set the unique global peak: other scratch, nested quantization scales, queued lifetimes and allocator/external usage are not fully reconstructed by the finite trace. No admission-rule change or removal of a necessary gradient is inferred.

## Measured memory, admission and runtime

Original admit_next is unchanged, including512MiB spare, and baseline was captured after model+CPU optimizer construction BEFORE warmup/gradients. Latest checkpointed reference SHA256 `4400614951072b6982f2dd272e26ba62ba0092d4e0abdf19cf2e6630694c791a` was enforced; the older f5e99... comparison remains historical. MiB=1048576bytes.

| Measurement | Rank0 | Rank8 |
|---|---:|---:|
| Prewarmup/pregradient whole-device baseline MiB | 9457.00 | 9500.00 |
| N2 sampled whole-device peak MiB | 10359.00 | 10400.00 |
| PyTorch peak allocated MiB | 8850.21 | 8890.86 |
| PyTorch peak reserved MiB | 9158.00 | 9200.00 |
| Original N4 projection MiB | 13065.00 | 13100.00 |
| Projection +512MiB spare | 13577.00 | 13612.00 |
| First full update, diagnostic on, s | 7.018 | 6.323 |
| Second full update, no allocator trace, s | 4.666 | 5.163 |
| Two-update wall span, s | 12.180 | 12.233 |

Whole-session conservative sampled peak **10401MiB**, below11100MiB. Both N4 attempts declined before execution (`rank0:memory_headroom`, `rank8:memory_headroom`); N8/N12 were unattempted. This is a conservative admission outcome, not an OOM or proof of infeasibility. Relative to prior checkpointed run, current whole-device cell peaks are173/172MiB higher, while process peak allocation is about1.61MiB lower and peak reservation24MiB higher. Different nonallocator/external usage, baselines, allocation schedules and diagnostic overhead prevent interpreting these differences as a model-memory regression or saving.

Callback counters add no device synchronization; original guarded evidence/synchronization remains. The first update includes dispatch/history/snapshot overhead; second update omits this instrumentation. Their times are not an unbiased kernel-throughput comparison.

| First-update allocator boundary MiB | Rank0 allocated | Rank0 reserved | Rank8 allocated | Rank8 reserved |
|---|---:|---:|---:|---:|
| after_backward_micro1 | 8487.81 | 8808.00 | 8528.44 | 8848.00 |
| after_backward_micro2 | 8487.81 | 9158.00 | 8528.44 | 9198.00 |
| finalized_gradients | 8487.81 | 9158.00 | 8528.44 | 9198.00 |
| optimizer_complete | 8487.81 | 9158.00 | 8528.44 | 9198.00 |
| after_zero_grad | 8103.55 | 9158.00 | 8123.86 | 9198.00 |

Wrapper interval `2026-10-21T13:03:14.746306+00:00` → `2026-10-21T13:07:40.101783+00:00`: **265.355s** including integrity/import/loading/cleanup, below1200s. Load81.945s; recorded post-load work115.483s, below600s. Dedicated telemetry1432 valid samples, zero errors, max query0.296398s. Whole-device11100MiB/3s freshness, independent hard watchdog/loading snapshots and only-tightening allocator quotas remained unchanged. Sampling can miss brief spikes; process allocator limits do not control external usage.

Fixed storage/state remained as before: base+quantization/buffer8060672896bytes; trainables/native-gradient/CPU-master/CPU-gradient counts402927640bytes rank0 or424226840 rank8; CPU Adam state805855348/848454388bytes. Observed CPU `_to_copy`, Adam moments/sqrt/div and model `copy_` are device-labeled and must not be mistaken for extra GPU accumulators. Peak host RSS6441272KiB (6.143GiB); end MemAvailable16467988KiB.

## Gradient, masking, checkpoint and cleanup checks

All required encoder/identity/token-normalization/mean/variance and rank8 Q/K gradient groups and sampled updates were finite/nonzero. First zero-initialized LoRA-A exemption remained bounded. Second-update recorded norms/update maxima match prior checkpointed run at stored precision. Weight changes sample up to1024 leading elements per parameter; this is not exhaustive full-update equality. Full before/after frozen base+quant-state SHA256 stayed `363820540a83111857dcc371f290865d2d8664d88974495a6f160dde26b6b64b` for both variants.

Initial zero-adapter parity max `[0,0]`, permutation errors `[0,0]` for both variants, exact unavailable-NaN invariance/allmasked finite-zero, nonzero two-way asset influence and all40 exact rank8 V-zero reconstructions passed. BF16 declared tolerances remain atol0.002/rtol0.02; actual max errors were zero.

Checkpoint save costs11.402/11.912s; save/reload/full-resumed costs26.045/27.590s. Reload prediction errors `[0,0]`, CPU masters exact, then full resumed updates3.951/4.413s. Direct CPU inspection verified canonical checkpointing mode enabled,17/177 trainable tensors with17/177 complete native Adam states, sampler offset4/updates2/seed7 and frozen fingerprint. No base weights duplicated. GPU next-update parity against a separate uninterrupted trajectory remains unmeasured.

Launcher exit0; expected telemetry worker-15. Probe PID353804 and telemetry PID354789 absent after exit; shared lock reacquired nonblocking=True. Post-host read-only check: RTX5070 total12227/used518/free11250MiB; compute-process listing empty. No cleanup errors, retry/second GPU job, source edit or acquisition/checkpoint39/352 interaction occurred. Final manifest device counters precede teardown; cleanup receipt separately records post-exit checks.

## Immutable evidence

ROOT=`/home/linde/Desktop/crypto-predictor`. Source/self/report gate is `runs/asset-set-allocation-v1/code-qa-receipt.json`; actual route/operator/command/timestamps in gpu.route.json/gpu.identity.json/gpu.execution.json/gpu-job.log. Primary artifacts below are ignored run evidence, never committed model weights/data.

| Artifact relative to ROOT | Bytes | SHA256 |
|---|---:|---|
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/allocator-rank0/0-second-incoming.json` | 220738 | `4b71cf0485e42a7e731ff380af145b9d0ad3321f2759933a862f4296fe249723` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/allocator-rank0/1-second-accumulated.json` | 221018 | `25cba9a70dba7fa82ccad6a2d4d4e17487c04d1d2906b0c0e5a5f891a5a0a849` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/allocator-rank0/2-second-backward.json` | 1287 | `71a8d4bc5bf11aa10fde91c9c90467bc25d7ed643cb879576d68f701b576d131` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/allocator-rank0/3-finalized_gradients.json` | 1570 | `457c5ba6adb7ccd2a0179e7d4872cd7d21e93b55596b357c27637a95e0432393` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/allocator-rank0/4-optimizer_complete.json` | 1847 | `5d720002abfc044ecc2cbddbb642aa74d45cd1637069ef6e5ac22b733b200498` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/allocator-rank0/5-after-zero-grad.json` | 6197 | `4904cedccf7c5c98d610202e7cf2af2f67cce04e85fac830a3a281385159766f` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/allocator-rank8/0-second-incoming.json` | 175483 | `604a5560666b94319fa027526f783b4b0dd349dbde84cdfd13a811a37e5a1f35` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/allocator-rank8/1-second-accumulated.json` | 175763 | `cfcd1237b675acd0e1199569b298a94029fa9e0fedf37aea1934c0b097808a37` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/allocator-rank8/2-second-backward.json` | 1287 | `1b9fc28b40b1b3c5abb1aa27c83ec442ff1bdc0bc578a458e290fe8e25cb27fe` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/allocator-rank8/3-finalized_gradients.json` | 1571 | `fe965853bcb19bcd50a4133fcfb1227ad1bc0c762fd75abe31ea44553a684753` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/allocator-rank8/4-optimizer_complete.json` | 1848 | `016eae4559c12f2e9387df0df92cbab5e4b4e72bea6ca41fd5ab8bd7533f9ad5` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/allocator-rank8/5-after-zero-grad.json` | 6197 | `6ec31c6571a7b2c37650a333b4ff0be195f19ab7088425605067be5b53597280` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/loading-snapshot.json` | 1391 | `f6880b676746d6e34ec0155d0174465ed3bc9837947a71723c43af11af3a8a35` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/manifest.json` | 8578751 | `3bf7ab8931ce749f54a5aa5222772d0da159af227223cb363113dc980cadd818` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/progress.json` | 107 | `cf56b2cab8daa88666a00be48f053a782605dbb41a04a64c096247e622b05cea` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/rank0.pt` | 1208825681 | `239af7a81a60d2719c5dd374bcc7bbd974191042177fa3a963152e12881c1f6c` |
| `.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/rank8.pt` | 1272920691 | `d62542fe73c44043c530adf1de636a3f21409208bad3648751da4333bcc96db4` |
| `runs/asset-set-allocation-v1/gpu.execution.json` | 1167 | `b078f706ff96dd2d18acf8d6dab46223d27b02f0cdb257348130d287ee7cc96c` |
| `runs/asset-set-allocation-v1/gpu.route.json` | 4511 | `9b05c2bcb1371652ef07dc3fb67cf17be15eb590785e8251cb44838cec0642bf` |
| `runs/asset-set-allocation-v1/gpu.identity.json` | 580 | `d1dd1d3ce974be1cc899a8fe9bc0f71c46ceefdf10ffb43ac1c1a91250280dfd` |
| `runs/asset-set-allocation-v1/gpu-job.log` | 728 | `5a1d0d13710208497b8595ce8e85c04f318c237f3f8410800a27bb0b6c5b2a37` |
| `.worktrees/systems/runs/asset-set-allocation-v1/cleanup-receipt.json` | 340 | `f4f8ff39a13615adb2689f4fb81654ee90bdbff5f12b5d7a5ee97c71fc3077a2` |
| `.worktrees/systems/runs/asset-set-allocation-v1/checkpoint-inspection.json` | 689 | `122bfd95ea468188f8bb0ada562ef7fdd1ece36a4f9097bb5a786a26d17f42e2` |

Decision: retain original model/optimizer/admission unchanged. This bounded diagnostic identified actual reusable shared temporaries and explicit evidence limits, not an authorized waste fix. Any further remedy or admission change requires a separately scoped evidence-backed decision/review; no additional GPU session or real fitting is implied.
