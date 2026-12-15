# Actual asset-set synthetic GPU probe — 2026-10-20

Outcome: **systems feasibility passed for microbatch1/N2, rank0 and QK-only rank8**. The single authorized session exited0. N4 was skipped for both variants by the conservative measured-headroom rule; N8/N12 were consequently unattempted. This does not establish that larger sets cannot fit. Independent artifact QA is pending. No real fitting, datasets, holdout evaluation, predictive-performance or profitability claim.

## Identity, authorization and configuration

Producer `asset-set-gpu-v1`, operator `/root/asset_set_probe_code_v1_d56e94ea`; requested and runtime-observed gpt-6.1-sol/medium. Normal fixed-host routing used one GLiDE attempt, source `glide`, effective STANDARD execution with sequential dependencies; actual identity matched before launch. Existing explicit user-scoped STANDARD exception applies to this exact model/profiling/review scope; global permissions/floors are unchanged. Earlier profiler-code failures remain preserved, followed by its third-cycle formal PASS; model-core PASS stayed frozen.

Executed exactly once: `ROOT/.venv/bin/python ROOT/runs/asset-set-v1/approved_probe_once.py` with specific host approval, fixed reviewed wrapper SHA256 `98ee0aa0a143127ee7ffba955c165171f3a689ca5360270f175403970960a4fd`. It verified formal source/report approvals, exact seven-source receipt, operator observation and synthetic-only authorization, then invoked existing `scripts/gpu_job.py --nonblocking` with inherited shared `ROOT/.gpu.lock`. No overrides, automatic retries, alternative precision/offload/encoder, other GPU job, acquisition interaction or production checkpoint39/352 write occurred.

Pinned `microsoft/phi-4` revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`; full current local official SHA256 checks succeeded before loading. One bare base loaded once,160 actual NF4 nested/double-quant BF16 projections; all40 actual layer Q/K/V slices audited as `[0,5120)`, `[5120,6400)`, `[6400,7680)`. Each variant used exact100629504-parameter FP32 HistoryEncoder,17600 bucket-major features and5120 hidden units, registry12 synthetic identities, horizons3/24/168. Rank0 and rank8 encoders/optimizer state ran sequentially on the same frozen base. Environment: torch2.7.1+cu128, transformers4.51.3, bitsandbytes0.50.2.

Synthetic data version `fixed_generated_v1`, seed7; generated standardized values plus binary missing flags, zero missing values, independent input-availability and target-validity masks. No chronological split or real preprocessing fit applies. Each measured update accumulates two distinct B1/N2 sets with6 and5 valid cells, normalized by11 actual cells, then performs full CPU AdamW and GPU weight copy. A checkpoint-resumed update uses one6-cell set. Total: three complete updates and five microsteps per variant, six updates/ten microsteps across the session. Separate accumulated sets never create all-to-all context.

## Measured time and memory

Wrapper interval `2026-10-20T22:09:06.738595+00:00` → `2026-10-20T22:13:26.990877+00:00`: **260.252s** end to end, including integrity/import/loading/profiling/cleanup, below1200s overall. Weight loading **85.583s**; post-load work through recorded cleanup **105.448s**, below600s. Per-step times include backward, gradient checks/copy, CPU AdamW, model update, sample checks and accounting; explicit initial forward warmup is separate. These tiny synthetic timings are not a real-training schedule.

| Measurement | Rank0 | Rank8 |
|---|---:|---:|
| Initial forward warmup, s | 0.782 | 0.071 |
| First full update, s | 4.599 | 4.842 |
| Second full update, s | 3.983 | 4.362 |
| Two-update wall span, s | 8.755 | 9.394 |
| Checkpoint total with reload/resumed update, s | 25.223 | 26.069 |
| Resumed full update, s | 3.593 | 4.040 |
| PyTorch peak allocated, MiB | 8864.09 | 8905.93 |
| PyTorch peak reserved, MiB | 9228.00 | 9270.00 |
| Observed cell whole-device peak total-minus-free, MiB | 10325.00 | 10372.00 |

Whole-session conservative sampled peak **10372.00MiB**, below11100MiB; maximum measured N=2 for each variant. Both N4 projections (13067.00 / 13129.00MiB), plus512MiB spare, exceeded the cap, giving exact stop reasons `rank0:memory_headroom`, `rank8:memory_headroom`. No OOM or hard guard/timeout occurred.

Dedicated ProcessTelemetry recorded1396 valid samples, no errors; maximum query duration0.183219s and maximum observed receipt-to-consumer lag0.844026s. The unchanged3s freshness and11100MiB DeviceGuard stayed active during loading and native CPU work. Allocator quotas accounted for observed external use,128MiB margin and only tightened. Telemetry samples can miss brief spikes; allocator constraints cover this process, not external processes. The final loading sidecar retains genuine receipt and quota clocks; it is evidence of loading, not a fresh post-run device reading.

| Observed storage/state | Rank0 bytes | Rank8 bytes |
|---|---:|---:|
| Trainable unique storage | 402927640 | 424226840 |
| CPU masters / native gradients / CPU gradient accumulators (each) | 402927640 | 424226840 |
| CPU Adam state including step tensors | 805855348 | 848454388 |
| Checkpoint artifact | 1208825617 | 1272920627 |

Actual trainable counts:100731910 /106056710. Shared families: encoder100629504 (402518016bytes), identity61440 (245760), token norm10240 (40960), mean15363 (61452), variance15363 (61452). Rank8 adds Q3276800 (13107200) and K2048000 (8192000); each of40 adapter layers has133120 elements/532480bytes. Frozen parameter storage7844177920bytes, quant-state tensor storage216494720bytes and one256-byte buffer give deduplicated frozen-plus-quant storage8060672896bytes. Logical tensors/unique physical storage are distinct from allocator totals/peaks; combined inventories deduplicate aliases, per-category unique totals may overlap. Native gradients and CPU-master gradients are present at measured step boundaries and cleared before checkpointing.

Peak host RSS 5870032KiB (5.598GiB); end host `MemAvailable`23858412KiB. Full accounting by family/layer/boundary and CPU transfer/optimizer timing counters are in manifest, rather than inferred from a memory estimate.

## Gradient, update and correctness evidence

All forecast/loss/gradient checks were finite. Every required trainable family had nonzero gradient norm and sampled update evidence, including Q and K. The first zero-initialized LoRA B permits zero A gradients; later A gradients passed the nonzero requirement. The second-update group norms below are sums of individual parameter norms after normalization/clipping, not a single vector norm.

| Family | Rank0 second-update norm sum | Rank8 second-update norm sum |
|---|---:|---:|
| encoder | 0.481151382 | 0.480844501 |
| identity | 0.00413647713 | 0.00413408456 |
| token_norm | 0.00928029371 | 0.00927022472 |
| mean | 0.926575414 | 0.926662447 |
| variance | 1.00717466 | 1.00718462 |
| Q | not present | 0.00407845028 |
| K | not present | 0.00323660657 |

Trainable update evidence samples at most1024 leading elements per parameter; it is not an exhaustive full-parameter update comparison. Actual sampled maximum group changes were approximately3.00e-4 for encoder/identity/token norm/mean,1.00e-4 for variance, and rank8 Q/K2.95e-4/3.00e-4 on the second update. Full frozen-base fingerprints, including quantization metadata, were identical before/after both variants: `363820540a83111857dcc371f290865d2d8664d88974495a6f160dde26b6b64b`.

Exact initial zero-adapter parity max errors `[0,0]`; tensor permutation max errors `[0,0]` in both variants. Declared BF16 tolerances remain atol0.002/rtol0.02, but measured errors were zero. Exact masked-NaN invariance and all-unavailable finite-zero assertions passed. Two-asset all-pair mean-output influence was nonzero in both directions. All40 rank8 fused V-delta reconstructions were exactly zero; actual attention uses separate Q/K branches and leaves native V untouched.

Both strict checkpoints saved trainables, CPU optimizer moments, RNG, exact registry/config/backbone provenance, synthetic preprocessing/scales and sampler progress; no base-weight duplication. Reload prediction max errors `[0,0]` and CPU-master equality were exact, followed by a complete resumed optimizer update. Rank0/rank8 save-only costs11.242/11.462s; total save/reload/resumed costs25.223/26.069s. Next-update parity against a separately uninterrupted trajectory was explicitly **not measured**.

## Cleanup and immutable evidence

Launcher exit0 confirmed its normal process-group cleanup path. Probe PID3960428 and telemetry PID3961105 were absent afterward; telemetry worker exit-15 was expected termination with zero acquisition errors. The shared project lock was independently reacquired nonblocking. A read-only host check returned RTX5070 total12227/used418/free11349MiB; compute-process listing was empty. No second GPU workload ran. The manifest final-memory snapshot precedes process teardown; the cleanup receipt records the separate post-exit observations.

ROOT is `/home/linde/Desktop/crypto-predictor`. Source bindings are in `runs/asset-set-v1/code-qa-receipt.json`; exact launcher command/start/end/exit in `runs/asset-set-v1/gpu.execution.json`; routing and actual identity in `gpu.route.json`/`gpu.identity.json`; attached log `gpu-job.log`. Primary artifacts below are ignored run artifacts, never Git weights/data.

| Artifact relative to ROOT | Bytes | SHA256 |
|---|---:|---|
| `.worktrees/systems/runs/asset-set-v1/actual-probe/loading-snapshot.json` | 1390 | `85677b52b503ea9b237acd91e23ccb43ac623c9d80c4d96754d7ad6b3145aa82` |
| `.worktrees/systems/runs/asset-set-v1/actual-probe/manifest.json` | 1021070 | `f5e99ec89fd6cffacb1e86525f247c860fb0f04a161e6c5df3d94025548f74f4` |
| `.worktrees/systems/runs/asset-set-v1/actual-probe/progress.json` | 108 | `09d99fe04350ca82d654b1c9b8bebcec52e405ab2ae3ee930714c31581fbda31` |
| `.worktrees/systems/runs/asset-set-v1/actual-probe/rank0.pt` | 1208825617 | `97168998b275f39263f21e4768940aaa942d5d2a040602406c505cf1aa9acf60` |
| `.worktrees/systems/runs/asset-set-v1/actual-probe/rank8.pt` | 1272920627 | `d790d8e74f34b6b2847ff2f7244dec0e02a9cee14077959f37fba577d729ee77` |
| `runs/asset-set-v1/gpu.execution.json` | 999 | `2d69e52896a8f08c5af7c848b6bd1d706cdc0c3f08df857df9831f6b369a095b` |
| `runs/asset-set-v1/gpu.route.json` | 4396 | `257d2953737cc04fd242b56345ab324dbaa24f2ad0b366e7c3d8f532576e34c1` |
| `runs/asset-set-v1/gpu.identity.json` | 580 | `b393a810fffd3f4ee9c8229ff04c814fc28eda72f0d9835e55ba9c7c49f789bc` |
| `runs/asset-set-v1/gpu-job.log` | 728 | `eac3806d7ac03a761d1c3cd2c2c062abcf81ee8079aee09d845cc954302d54e5` |
| `.worktrees/systems/runs/asset-set-v1/cleanup-receipt.json` | 397 | `43bae96e413d7473cc3d40bb95505dcb354f323fc8507705dcd473e98a17526b` |

This establishes a bounded actual-model systems/correctness result only. Larger-set feasibility, a synchronized real-data assembler/split audit, statistical value and a measured real-training schedule remain unestablished. The authorized single probe session is consumed; no rerun is implied.
