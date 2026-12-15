# Shared encoder allocation investigation v1

This is a diagnostic-only continuation after the checkpointed memory milestone.
No demonstrated waste, model change, optimizer change or admission correction is
implemented. The new module/driver/test/design are the only changed source files;
all previous12 approved source bytes, results/approvals, acquisition and
checkpoints39/352 remain untouched. No GPU execution occurs before distinct code
QA PASS and the existing supported host approval.

## Phase1: actual full CPU projection evidence

Saved command (not repeated after continuation):
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ROOT/.venv/bin/python scripts/probe_asset_set_allocation.py --cpu-output runs/asset-set-allocation-v1/cpu-phase1`
from the isolated systems worktree. At that phase the CLI was CPU-only; the same
optional diagnostic mode remains available. It used actual HistoryEncoder
100629504 FP32 parameters, including `[5120,17600]` shared input projection, and
the approved SetGPUAccumulatedCPUAdamW/mean-variance loss. It omitted Phi-4 and
used a local numerical readout, so it is not an end-to-end model/GPU simulation.
B*N rows pass through ONE encoder; no encoder or gradient is created per asset.

One weighted two-microstep update each at N2 and N4 completed in10.219s. Peak RSS
3383316KiB (3.227GiB);283 bounded events, no retained observer tensors/graphs.
Artifact: `ROOT/.worktrees/systems/runs/asset-set-allocation-v1/cpu-phase1/cpu-trace.json`,
257829bytes, SHA256
`8a9973bf8016ca2597e9fb86df87e8d76afac4c04def287d6b06c8ae2ae63420`.
The accompanying cpu-phase1.log is preserved. The raw trace is original evidence;
later additions to the observer do not retroactively add fields to this artifact.

| Name/op | Shape, dtype, bytes | Lifetime/shared/N dependence | Evidence status |
|---|---|---|---|
| Shared projection parameter |[5120,17600], FP32,360448000=343.75MiB|One parameter, model lifetime; fixed in N|Measured CPU metadata; production shape unchanged|
| First `aten.mm` weight gradient |[5120,17600], FP32,343.75MiB|Incoming storage becomes the native `.grad`; shared across all rows|Measured pre/post-accumulate pointer equality|
| Second incoming gradient |[5120,17600], FP32,343.75MiB|Distinct storage temporarily coexists with native `.grad`; fixed shape at N2 AND N4|Measured CPU pointers/op; physical CUDA lifetime unresolved|
| `aten.add_` accumulation |Same existing native gradient storage|In-place accumulation into the first buffer; no persistent second accumulator|Measured existing/native pointer equality|
| All native trainable gradients |17 tensors, FP32,402927640bytes|Fixed parameter shapes; from backward until zero_grad|Measured CPU accounting at N2/N4 boundaries|
| CPU masters / copied gradients, each |402927640bytes|Host state; copied gradients cleared before checkpoint|Measured CPU accounting, same-device copy proxy here|
| Native CPU Adam state |805855348bytes incl step tensors|Host moments after first update; fixed in N|Measured CPU accounting|
| CPU Adam sqrt/div temporary |[5120,17600], FP32,343.75MiB each|Transient host tensors; model `copy_` targets existing parameter|Measured CPU dispatch; not a GPU temporary claim|
| Frozen gate_up dequantization |[35840,5120], BF16,367001600=350MiB|Shared full weight temporary; independent of active N in this implementation|Derived from pinned config and installed bnb source; actual GPU lifetime/peak unresolved|
| Inputs / projection outputs |[N,17600]/[N,5120], FP32|Rows grow with N; weights remain shared|Derived from actual forward contract|
| Quant/dequant scratch, CUDA workspaces, allocator/external usage |Unresolved|May overlap at different times; cannot infer from endpoint deltas|Requires actual bounded GPU evidence|

At N2 the second incoming projection-gradient wrapper lived approximately50.7ms
between observed mm output and wrapper release; N4 showed the same size and
accumulation pattern. Wrapper release is only a Python lifetime bound: aliases
can retain storage and CUDA kernels can defer reuse. Trace address reuse at N4 is
explicit; a previously seen pointer does not establish a retained allocation.
Clipping/normalization were in-place. CPU copying/moments and model weight sync
followed the approved implementation; this CPU experiment cannot measure GPU
transfer latency or prove CUDA allocation timing.

The first result was reported to the overseer BEFORE further driver work. It
shows a real shared incoming gradient temporary, not duplicated per-asset state
or demonstrated waste. The original model and admission remain unchanged.

## Competing 350MiB dequantization hypothesis

Pinned Phi-4 config has hidden5120/intermediate17920, hence fused gate_up
`[35840,5120]`. Installed bitsandbytes0.50.2 `autograd/_functions.py`
`MatMul4Bit.backward` calls `dequantize_4bit(B,ctx.state).to(grad_output.dtype)`
for input gradients; the CUDA dequantize backend allocates the full state.shape
output. This is367001600bytes in BF16, distinguishable from encoder's360448000bytes
FP32. The installed CUDA GEMM fallback also contains a full dequantized matrix.
These source paths identify competing possible allocations, not which path or
allocation determined the actual maximum. Prior350MiB reserved growth alone
cannot choose between them, allocator rounding or another workspace.

The approved checkpointed reference is
`ROOT/.worktrees/systems/runs/asset-set-memory-v1/actual-probe/manifest.json`,
SHA256 `4400614951072b6982f2dd272e26ba62ba0092d4e0abdf19cf2e6630694c791a`.
Its N2 baselines9462/9504MiB and peaks10186/10228MiB give724MiB mixed increments.
The original N4 projections12358/12400MiB plus512MiB spare declined. Fixed gradient
sizes must not simply be subtracted from these mixed peaks: overlap, slack,
nonallocator usage, rounding and sampling differ. No revised rule is introduced.

## Diagnostic driver and exact controls

`scripts/probe_asset_set_allocation.py` explicitly selects the already-approved
checkpointed model and calls original complete_update, optimizer, loss,
checkpoint, integrity, telemetry, loading watchdog/failure controls and invariants.
Only first N2 update for rank0 and rank8 receives allocation diagnostics; subsequent
updates follow original complete_update. The original admit_next function object
and prewarmup/pregradient baseline are unchanged. One base load; ranks0/8
sequentially; B1/N2 first; N4/8/12 only if that exact rule admits. Decline is not
OOM. No retry, custom backward, offload, precision/rank/encoder/rate/clipping or
architecture change is present. No detached asset context or pairwise processing
replaces all-asset attention.

GPU CLI remains `--weights --output --qa-receipt --stop-receipt
--prior-verification --reference-manifest --seconds 600`. The reference is the
latest checkpointed manifest above; its original f5e99... reference remains
historical/nested. `SOURCES` is exact16: previous12 plus the new allocation
module/probe/test/design. Root owns the fixed wrapper/receipt/source report gates
and the1200s overall budget. Driver enforces600s postload through the unchanged
hard watchdog;11100MiB whole-device cap,3s freshness,512MiB spare and shared GPU
lock remain unchanged. No GPU job is launched in this implementation task.

The root-owned `runs/asset-set-allocation-v1/approved_probe_once.py` was read for
integration:16-file set matches SOURCES, five formal code-approval gates,
model/probe/allocation report references, exact source/self hashes, original_v1
admission/512spare authorization, genuine runtime operator and existing trusted
host route/shared launcher are retained. Its fixed reference/output/CLI match
this driver. It requires normal supported host approval; routing grants none.
No integration defect was identified in this bounded callsite read.

## Trace APIs, bounds and interpretation

`AllocationTrace` uses supported TorchDispatchMode to store numeric metadata,
shape/dtype/device, storage address/size, operation, observed monotonic time and
selected Python frames for significant outputs. It keeps weak references only;
no activation/gradient/model graph, tensor copy or offload is retained. Initial
CPU evidence used minimum8MiB/max2048 events; GPU diagnostic mode uses8MiB/max4096
and enables output recording after the first microstep backward. Large CPU Adam
operations are labeled CPU and must not be conflated with GPU allocations.

Projection pre-gradient and post-accumulate hooks distinguish the second incoming
buffer and native `.grad`. The observer records current/reserved/peak allocator
host counters at callback boundaries without adding device synchronization.
Existing approved optimizer synchronization and guarded evidence calls are kept.
Hooks/callbacks are removed/restored in finally; history is disabled even on
failure. Diagnostic cleanup errors do not replace an existing primary error.
Unsupported allocator-history APIs are terminal rather than silently replaced.

`CudaAllocationHistory` uses the installed torch2.7.1 internal allocator APIs
`torch.cuda.memory._record_memory_history(enabled='all',context='all',stacks='python',max_entries=8192)`
and `_snapshot()`. No torch profiler, CUPTI or external tracing dependency is used.
Recording starts after first microstep backward; snapshots occur at second
projection incoming, post-accumulation, completed backward, finalized clipping/
CPU gradient copy, optimizer completion, and zero-grad completion. Maximum six
snapshots per instrumented update; history ring8192 entries; each output retains
last512 relevant allocator actions (>=128MiB or OOM), at most64 large block states,
and at most8 frames/action. Large dispatch stacks keep at most10 selected frames
from a bounded40-frame Python extraction. Filename/name lengths are bounded.
Truncation/ring-wrap flags are explicit. Both bnb backward/dequantization and
encoder attribution callers are prioritized without assuming frame order; original
frame indices/counts are retained. Missing/truncated frames are not fabricated.

Allocator `alloc`, `free_requested`, `free_completed`, and active/inactive block
states are distinct from weakref wrapper-release observations. Allocator action
ordinals do NOT have wall-clock timestamps; snapshot start/end clocks bound
observation only. Async frees may remain pending. Reused addresses and a wrapped
ring can make a lifetime incomplete; absent free is not proof of leakage.
Only PyTorch allocator-visible events are covered; external/CUDA workspaces may
be missing. The two343.75/350MiB hypotheses can also be distinguished by measured
shape/dtype/size when stacks are unavailable. An actual GPU maximum still needs
matching pointer/size/action/lifetime attribution; no CPU-to-GPU extrapolation or
peak-minus-baseline assignment is treated as that proof.

## Focused verification

Saved initial focused log had8PASS2.19s and is reused as historical evidence.
Additional focused checks cover multi-layer checkpointed rank0/8 observation
versus original updates/Adam moments, masking, unequal6/5 valid counts, strict
checkpoint/resume next-update equality, variance isolation, missing-gradient
blocking, bounded allocator action/frame output and cleanup failure isolation.
All use CPU or mocked allocator APIs. Prior approved suites and the full CPU
projection trace are not repeated without a new scope or failure requiring it.
