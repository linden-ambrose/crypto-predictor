# Separate activation-checkpointing memory probe v1

This milestone adds only `scripts/probe_asset_set_memory.py`, its focused tests,
and this design note. A separate model worker owns the new selectable
`CheckpointedAssetSetPhi4Model`. The four approved original model modules, three
approved original probe files, results, source receipts and approvals remain
byte-identical. No actual-model/GPU execution occurs before independent code PASS.
This is synthetic systems investigation, with no forecasting or real-training claim.

## Existing measurements and bounded remedy

Immutable reference: `ROOT/.worktrees/systems/runs/asset-set-v1/actual-probe/manifest.json`,
SHA256 `f5e99ec89fd6cffacb1e86525f247c860fb0f04a161e6c5df3d94025548f74f4`.
The overseer scalar summary `runs/asset-set-memory-v1/prior-memory-summary.json`
is a convenience; the new driver reproduces admission directly from the manifest
and records that source hash. All byte calculations below use MiB=1048576bytes.

| Category | Rank0 MiB | Rank8 MiB | Dependence on active N |
|---|---:|---:|---|
| Frozen base, quantization state and buffer, unique storage |7687.257|7687.257|Fixed|
| Trainable FP32 parameters |384.262|404.574|Fixed for the registered12 identities|
| Native FP32 GPU gradients |384.262|404.574|Fixed parameter shapes|
| CPU FP32 masters |384.262|404.574|Fixed; host memory|
| CPU gradient accumulators |384.262|404.574|Fixed; host memory|
| CPU Adam state including step tensors |768.524|809.149|Fixed; host memory|
| Whole-device baseline before warmup/gradients |9411|9453|Measured baseline, not parameter attribution|
| N2 observed conservative whole-device peak |10325|10372|Measured peak, includes external use/reservation|
| N2 peak minus baseline |914|919|Mixed costs; no activation-only interpretation|

Trainable rank8 adds Q12.5MiB and K7.8125MiB. Encoder383.871MiB dominates
custom parameter/gradient storage; identity/token-normalization/heads remain small.
The native-gradient optimizer accumulates into each model parameter's own `.grad`;
CPU masters/moments stay CPU, and each microstep backward frees its graph. Targeted
source inspection found no second GPU gradient accumulator or `retain_graph`
path. This is bounded source evidence, not proof that every backend allocation
is optimal. No demonstrated direct allocation defect supersedes the authorized
single remedy: activation checkpointing.

Original N2→N4 projection is exactly `peak + max(256MiB, peak-baseline)*3`, then
512MiB spare is required below11100MiB. Rank0:13067+512=13579MiB; rank8:
13129+512=13641MiB, both declined. If baselines remained constant, the observed
N2 peaks would need to fall by619.75/635.25MiB respectively to admit N4. This is a
conditional arithmetic threshold, not a promise that checkpointing supplies it.
Activations, numerical inputs and attention intermediates can grow with N;
backend scratch, reserved blocks, delayed allocator reuse and external use cannot
be decomposed from those peaks. Checkpointing may leave the conservative admission
result unchanged. A decline is not an OOM and does not establish infeasibility.

## Separate driver and unchanged controls

The new driver explicitly imports the separate checkpointed model; it neither
changes old `run()` imports nor monkeypatches production globals. Existing
`admit_next` is imported as the identical function object. The baseline is sampled
from whole-device telemetry immediately after model plus CPU optimizer construction,
BEFORE initial forward warmup or gradient creation, exactly as the old run. It
never substitutes allocator bytes or a post-update reading for that baseline.
Baseline phase/time/memory are persisted in each variant.

The run body follows the approved original bounded sequence and imports original
watchdog/loading sidecar, integrity, synthetic batch, full step, invariants,
checkpoint, parameter-accounting and failure-diagnostic helpers. The old complete
step is called unchanged by an observation wrapper. One base load, rank0 then8,
microbatch1, two set microsteps with actual valid-cell weighting6/5 at N2, full
CPU AdamW including initialization, original rates/clipping and FP32 trainables,
NF4/double-quant BF16 compute, exact full17600→5120 history encoder and registry
are unchanged. N2 then4/8/12 use only the exact old headroom/time admission.
No OOM retry, precision/offload/rank/encoder change or additional remedy exists.

Whole-device11100MiB cap, maximum3s receipt freshness, ProcessTelemetry, allocator
margin/tightening, shared project lock, independent hard watchdog and durable
loading snapshots remain the existing approved implementation. The future fixed
host wrapper must enforce the same one600s-postload/1200s-overall session and source
reviews. This code assignment does not launch that workload. The original stored
checkpoints39/352, old probe checkpoints and acquisition stay untouched.

Required CLI fields are `--weights`, new `--output`, new `--qa-receipt`, existing
`--stop-receipt`, `--prior-verification`, and `--reference-manifest`; `--seconds`
default/max600. The new PASS receipt must bind exactly `SOURCES`: all original
seven approved files plus new model/test and new driver/test/design files. The
new constructor sets `activation_checkpointing=True`; checkpoint metadata records
this selectable execution mode. Original strict optimizer/checkpoint functions
are reused; missing or different execution mode is not silently migrated.

## Instrumentation semantics and limits

Forward completion and approved optimizer progress callbacks capture numeric
phase, monotonic time and the original guarded memory snapshot. Boundaries cover
before forward, each forward, each microstep backward/native accumulation,
finalized gradients, CPU optimizer completion and zero-gradient completion.
Parameter/state accounting and whole-device/allocator peaks remain separate.
Forward hooks and the temporary per-instance optimizer callback are removed or
restored in `finally`, including terminal errors. They store no output/input,
activation, gradient or graph references. This adds measurement synchronization
and telemetry wait overhead, so timing comparison is instrumented feasibility,
not an unbiased throughput benchmark.

`saved_tensors_hooks` records only numeric storage identities `(device,address,
size)` and counts. It distinguishes saved views of preexisting model parameter,
buffer and quant-state storage from newly encountered saved storage. Logical
saved bytes count every pack event; union bytes deduplicate repeated aliases.
The hook returns a detached same-storage alias ONLY as autograd's serialized
saved payload to avoid a reference cycle; it never replaces or detaches connected
model inputs, outputs, adapters, or the loss. No clone, second gradient buffer,
CPU transfer or activation offload is introduced. Gradient/update/moment
comparison against an uninstrumented control verifies this observation transport.

A union of saved-storage keys is NOT a simultaneous live activation peak. New
saved storage can include already-created batch inputs; addresses may be reused
within an update. Checkpoint internal hooks and custom autograd context fields
may bypass the outer observer. CUDA workspace allocations, nonsaved temporaries,
allocator reservation and external processes are outside this inventory. The
counts characterize observed saved references; allocator and whole-device phase
readings remain the measured memory evidence. No inferred activation total or
expected memory saving is substituted for actual execution.

The manifest retains the immutable original N2 comparison and new measured
phase/saved-reference summaries. Initial forward, full optimizer-inclusive steps,
state memory, fixed-base fingerprints, initial zero-adapter parity, permutation,
masks/Vzero, and strict checkpoint/reload/resumed update are recorded as before,
with explicit skipped coverage and stop reasons. Next-update parity against an
uninterrupted second trajectory remains unmeasured by the GPU probe.

The frozen base also contains the pretrained vocabulary embedding although this
manual numerical-token path never calls it. Its storage is a fixed cost and a
possible separately scoped future investigation. It is not an N-dependent
activation, an allocation defect demonstrated here, or permission to remove,
move or offload it in this checkpointing experiment.
