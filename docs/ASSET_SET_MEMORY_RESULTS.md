# Checkpointed asset-set GPU memory results

Outcome: **the one authorized checkpointed session passed synthetic systems checks at B1/N2 for rank0 and rank8; it did not admit N4, N8 or N12**. Both N4 admissions declined under the unchanged conservative rule; N8/N12 were never attempted. No OOM, failure, retry, model substitution, second GPU job or real fit occurred. Artifact review remains pending. This is not evidence of forecasting skill, profitability or large-set training feasibility.

## Execution and scope

GPU producer `asset-set-memory-gpu-v1`; existing systems operator `/root/asset_set_probe_code_v1_d56e94ea`, requested and runtime-observed gpt-6.1-sol/medium. The fixed reviewed host wrapper SHA256 `287fa20e35881e58a7593afb4787b51f4d7238aafa0de7f100e716c8409a9d60` verified four formal code approvals, exact12-source receipt and two new review reports, own hash, genuine operator, source/reference authorization and no prior launch. One live GLiDE decision admitted effective STANDARD sequential execution, matching the observed worker, before the existing shared-lock launcher. The exact user-scoped STANDARD admission/review exception applies; global floors and permissions are unchanged.

One pinned Phi-4 revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25` base loaded once after full official SHA256 integrity checks. Actual160 NF4 double-quant/BF16 projections and40 per-layer fused Q/K/V slices were audited. Original approved model/profiler/results remain unchanged; this run explicitly selected the separate checkpointed model. Nonreentrant per-layer activation checkpointing preserves RNG and connected encoder/adapters. Full100629504-parameter FP32 HistoryEncoder,17600 features/5120 hidden,12-identity registry, horizons3/24/168, heads, rates, CPU AdamW, clipping, microbatch and masks stayed fixed. Rank0 then rank8 ran sequentially on the same base. No offload, precision/rank/encoder change or unused-embedding remedy was applied.

Synthetic seed7/data version `fixed_generated_v1`, no real dataset/split/preprocessing fit. Each variant completed two actual weighted updates with two microsteps (6+5 valid cells) and one strict checkpoint-resumed update (6 cells): three updates/five microsteps each, six updates/ten microsteps overall. Accumulated separate sets never form all-to-all context. Installed environment remained torch2.7.1+cu128, transformers4.51.3, bitsandbytes0.50.2.

## Original admission and observed memory

Original comparison manifest SHA256 `f5e99ec89fd6cffacb1e86525f247c860fb0f04a161e6c5df3d94025548f74f4` was enforced and its decisions reproduced before load. `admit_next` is the identical old function object. The new manifest explicitly records baseline phase `after_model_and_CPUoptimizer_before_forward_or_gradients`, before initial warmup or native gradient creation; no post-update baseline or allocator substitute was used. MiB below means1048576bytes.

| Measurement | Rank0 original | Rank0 checkpointed | Rank8 original | Rank8 checkpointed |
|---|---:|---:|---:|---:|
| Prewarmup/pregradient whole-device baseline, MiB | 9411.00 | 9462.00 | 9453.00 | 9504.00 |
| N2 observed whole-device peak total-minus-free, MiB | 10325.00 | 10186.00 | 10372.00 | 10228.00 |
| Peak minus baseline, MiB | 914.00 | 724.00 | 919.00 | 724.00 |
| PyTorch peak allocated, MiB | 8864.09 | 8851.82 | 8905.93 | 8892.47 |
| PyTorch peak reserved, MiB | 9228.00 | 9134.00 | 9270.00 | 9176.00 |
| Projected N4, MiB | 13067.00 | 12358.00 | 13129.00 | 12400.00 |

Checkpointed sampled whole-session peak **10228MiB**, below11100MiB. N4 projections plus512MiB spare remain **12870/12912MiB**, above the same cap. Exact stops: `rank0:memory_headroom`, `rank8:memory_headroom`. Decline is not OOM and does not prove N4+ cannot fit.

Observed whole-device peaks were139/144MiB lower than the old run, while baselines were51MiB higher for both variants. Peak-minus-baseline increments fell from914/919 to724/724MiB. Reserved peaks fell94MiB for each variant; allocated peaks fell only12.27/13.46MiB. Different external/nonallocator baselines and added synchronized phase instrumentation prevent attributing the whole difference solely to checkpointing. The measured improvement is insufficient to change the admission outcome.

Dedicated ProcessTelemetry recorded1424 samples with no errors, maximum query duration0.260162s. Whole-device11100MiB/3s DeviceGuard, independent hard deadline, durable loading sidecar and unchanged allocator margin/tightening remained active. Sampled readings can miss brief spikes; allocator limits control this process only. No observed overcap/stale/timeout receipt exists.

## What phase and saved-tensor observations establish

Actual parameter/state counts and bytes match the original fixed architecture: frozen base+quant-state/buffer unique storage8060672896bytes (7687.257MiB); trainables402927640/424226840bytes (384.262/404.574MiB). Native gradients and CPU masters/gradient accumulators each match those trainable byte counts; native Adam state805855348/848454388bytes remains CPU. No duplicate persistent GPU gradient accumulator was observed in approved source/state accounting. These are storage inventories, distinct from allocator peaks and whole-device totals.

| Checkpointed first-update boundary, MiB | Rank0 allocated | Rank0 reserved | Rank8 allocated | Rank8 reserved |
|---|---:|---:|---:|---:|
| before_forward | 8097.03 | 8432.00 | 8125.47 | 8452.00 |
| after_forward | 8098.28 | 8434.00 | 8126.72 | 8454.00 |
| after_backward_microstep | 8489.42 | 8784.00 | 8530.05 | 8826.00 |
| after_backward_microstep #2 | 8489.42 | 9134.00 | 8530.05 | 9176.00 |
| optimizer_complete | 8489.42 | 9134.00 | 8530.05 | 9176.00 |
| after_zero_grad | 8105.16 | 9134.00 | 8125.47 | 9176.00 |

The second microstep backward increased reserved memory by350MiB in each variant while endpoint native-gradient bytes stayed fixed. This locates an observed reservation increase; it does not independently identify the responsible temporary/workspace allocation or justify another remedy. Dequantization scratch, gradient temporaries, backend workspaces and reservation lifetimes are not separated by endpoint observations.

Each measured two-microstep update recorded414 outer saved-tensor pack events,86966180 logical bytes,42137600bytes of preexisting parameter/buffer/quant-state aliases. New saved-storage address unions were2485688bytes for rank0 and2567640bytes for rank8; the observer retained zero tensor/graph references. Pack uses a same-storage detached alias only as autograd saved payload, never as a replacement for connected model inputs/outputs/adapters. No copy/offload/second gradient buffer was introduced.

These small new-storage unions are **not total retained activations or a live peak**: they include saved inputs, union rather than simultaneous lifetimes, possible pointer reuse, and omit checkpoint internal hooks/custom autograd context fields, nonsaved scratch and external allocations. There is no corresponding old-run saved-reference inventory. Therefore no old/new activation-byte reduction is claimed. Fixed costs dominate the observed storage inventory; the unused pretrained vocabulary embedding remains a fixed possible future investigation, not an activation or an authorized silent offload.

## Runtime, gradients and checkpoint evidence

Fixed-wrapper interval `2026-10-21T00:41:16.888625+00:00` → `2026-10-21T00:45:38.003584+00:00` is **261.115s** including preflight, below1200s overall. Load **84.184s**; recorded post-load work/cleanup **110.963s**, below600s. Initial forward warmup was0.752/0.067s. Full update times include observer synchronization/telemetry overhead and are not an unbiased recomputation-only throughput comparison.

| Full update timing | Rank0 original s | Rank0 checkpointed s | Rank8 original s | Rank8 checkpointed s |
|---|---:|---:|---:|---:|
| First complete update | 4.599 | 6.069 | 4.842 | 5.957 |
| Second complete update | 3.983 | 5.397 | 4.362 | 5.542 |
| Two-update wall span including logging | 8.755 | 12.310 | 9.394 | 12.347 |

For the two measured microsteps per update, second-update set-microsteps/s were0.371/0.361, versus original0.502/0.459; this tiny synthetic observation is not a real-training schedule. Host peak RSS6316284KiB (6.024GiB); end MemAvailable23136988KiB.

All prediction/loss/gradient checks finite; encoder/identity/token norm/mean/variance gradients and sampled updates nonzero, plus Q/K for rank8. First zero-B LoRA A-gradient exemption remained bounded; later A gradients passed. Second-update gradient group norm sums and sampled update maxima match the immutable original run numerically at stored precision. Sampling is at most1024 leading elements per trainable tensor, not exhaustive update equality. Full before/after base+quant-state fingerprint equals `363820540a83111857dcc371f290865d2d8664d88974495a6f160dde26b6b64b` for both variants.

Initial zero-adapter parity `[0,0]`, permutation errors `[0,0]` both variants, exact unavailable-NaN invariance/allmasked finite zero, nonzero two-way asset influence and all40 exact rank8 V-zero delta reconstructions passed. Declared BF16 tolerances remain atol0.002/rtol0.02; actual maximum errors were zero.

Strict checkpoints recorded canonical metadata `activation_checkpointing: enabled`, exact registry/config/provenance, trainables/CPU moments/RNG/preprocessing/scales/sampler. Prediction reload errors `[0,0]` and CPU-master equality exact, then complete resumed optimizer updates3.846/4.139s. Save costs10.959/11.157s; total save/reload/resumed costs24.961/25.572s. Artifact sizes1208825681/1272920627bytes; base weights are not duplicated. GPU-probe next-update parity against an uninterrupted second trajectory remains unmeasured.

## Cleanup and immutable evidence

Launcher exit0 and expected telemetry worker-15. Probe PID4069357 and worker PID4070145 absent afterward; shared project lock reacquired nonblocking=True. Read-only host check: RTX5070 total12227/used370/free11397MiB; compute-process output empty. No cleanup errors, second workload, acquisition/checkpoint39/352 interaction or source changes. The manifest final device snapshot precedes process exit; the cleanup receipt is the separate post-exit observation.

ROOT=`/home/linde/Desktop/crypto-predictor`. Source/report/self bindings: `runs/asset-set-memory-v1/code-qa-receipt.json`; real route/identity/command/timestamps in its `gpu.route.json`, `gpu.identity.json`, `gpu.execution.json`, `gpu-job.log`. All primary artifacts below are ignored run files, not committed weights/data.

| Artifact relative to ROOT | Bytes | SHA256 |
|---|---:|---|
| `.worktrees/systems/runs/asset-set-memory-v1/actual-probe/loading-snapshot.json` | 1390 | `fb0c241ff65feb8b38bf1084026ee7b9bea96a66660986ffd1310f185bd8cb76` |
| `.worktrees/systems/runs/asset-set-memory-v1/actual-probe/manifest.json` | 1094986 | `4400614951072b6982f2dd272e26ba62ba0092d4e0abdf19cf2e6630694c791a` |
| `.worktrees/systems/runs/asset-set-memory-v1/actual-probe/progress.json` | 108 | `f36202a5c54f864ed32cc0d1efd1afec8e1cae56bb76c82c229f6dfcce9e924a` |
| `.worktrees/systems/runs/asset-set-memory-v1/actual-probe/rank0.pt` | 1208825681 | `3c20b577612f9a1e94b36b0714a59408968a8e4c35fc6fcfd413dca1c97343a2` |
| `.worktrees/systems/runs/asset-set-memory-v1/actual-probe/rank8.pt` | 1272920627 | `e3b28f960c75ee6c5399abcfcb767ba101207fb59f5a0a9d3365c10e33517046` |
| `runs/asset-set-memory-v1/gpu.execution.json` | 1148 | `3c33a028a21d19d07d269068d54a0df9a270ff08e530b92265cb11ba37b40f00` |
| `runs/asset-set-memory-v1/gpu.route.json` | 4488 | `b2e75dbaa072ee8179d1eb158f3e33927a6de46ff50f765a909feba0d6fdc6f4` |
| `runs/asset-set-memory-v1/gpu.identity.json` | 580 | `3dcc3818521f96c74073149fc24554640893f04b7cfc1e1cfdf691a250742811` |
| `runs/asset-set-memory-v1/gpu-job.log` | 728 | `422a567b2ccc8119797e34df23643ac7b7c8a86739b21bc18c808b3adaf43915` |
| `.worktrees/systems/runs/asset-set-memory-v1/cleanup-receipt.json` | 335 | `a9ddac2e04533799f7f43f77b12c130c6bd25001df14804487fa241d47006db1` |

Decision: keep this selectable execution mode as measured synthetic evidence; **checkpointing did not unlock a larger admitted set under the current unchanged rule**. No additional memory remedy or new GPU run is authorized by this result. A separately scoped decision is needed for further memory work; synchronized real-data assembly, dataset QA and a measured schedule are prerequisites before real fitting.
