# Independent QA: bounded allocation investigation code

Outcome: **PASS for the exact diagnostic-only code/tests/design and fixed host wrapper below**, 2026-10-21. No waste/admission/model correction is implemented or approved. Actual GPU allocation lifetimes and physical peak attribution remain unmeasured; they cannot be inferred from CPU wrappers, source-derived sizes or prior peak-minus-baseline.

## Assignment and actual identity

Producer `asset-set-allocation-code-v1`, systems author `/root/asset_set_probe_code_v1_d56e94ea`; independent QA `asset-set-allocation-code-v1-qa`, reviewer `/root/asset_set_model_v1_qa_c3bcf484`. Requested and genuine runtime-observed reviewer are STANDARD gpt-6.1-sol/medium; author is likewise observed gpt-6.1-sol/medium with distinct identity. Current explicit user-scoped STANDARD developer/reviewer exception applies to this diagnostic investigation. Logical advanced routing floors are not actual advanced execution. No global policy, permission or safety-threshold change.

Consumed admitted ROOT/runs/asset-set-allocation-v1/code-qa.route.json as a continuing independent reviewer, effective identity matched. Normal current ROOT helper invocation and exact review-exception succeeded before report writes, using runs/ltc-highres/scoped-config.json and runs/task-router. Reviewer session01a15918-fef0-7b02-a219-37ac319e8679, client0.163.0, observed2026-10-21T12:54:13.024Z; observation digest821a1231d9e34556cb31013fc509a681a3a747c9de915b6fc06c0e448b1b8415.

ROOT=/home/linde/Desktop/crypto-predictor; QA worktree ROOT/.worktrees/router-qa; sole owned output docs/QA_ASSET_SET_ALLOCATION_CODE.md. Read compact INTERFACES.md, four producer files, relevant old optimizer/encoder/probe/allocator callsites and installed bnb/torch API sources. No source edits, GPU history start/query/workload, actual model load, full CPU projection-trace rerun, acquisition interaction or broad test rerun.

## Exact frozen scope

systems/ denotes ROOT/.worktrees/systems. First four hashes match admitted freeze. Fixed overseer wrapper is separately inspected/bound. Installed implementation hashes are attribution evidence, not new execution-source ownership.

| File | SHA256 |
|---|---|
| systems/crypto_predictor/asset_set_allocation.py | fd31ad1323cd6caaef4411362078192f210f1a6d5354a5d6243533235373c76b |
| systems/docs/ASSET_SET_ALLOCATION_DESIGN.md | 17e89d51e480108d745010d9ef415e4d7b855fa69777f2347d6bec4289d1a6be |
| systems/scripts/probe_asset_set_allocation.py | 0327ade292d9f378e6e6886d5fcea2a2069c58a337b1eed7c8b2b94c81be70bc |
| systems/tests/test_asset_set_allocation.py | 171d92c0c2260c7ec5c84a0830c2f3d2eb83f87ba36fac327e8643e7e389827c |
| ROOT/runs/asset-set-allocation-v1/approved_probe_once.py | b8a96d4b2c5835ad74f5b3a1fa91a3a0215271e9694aa96418ffbd2cc2a780a8 |
| ROOT/.venv-backbone/lib/python3.12/site-packages/bitsandbytes/autograd/_functions.py | 77ca54c87b69ad470ac73e5d7dde94948f20de9de8b8764957728bc29831f37f |
| ROOT/.venv-backbone/lib/python3.12/site-packages/bitsandbytes/backends/cuda/ops.py | d58fa0a0c053d5a0ecd1e93d847531d5e0226a0bd8048472ee0ca632464cc20f |
| ROOT/.venv-gpu/lib/python3.12/site-packages/torch/cuda/memory.py | e80622ac86dcbbd390aef592a5497a66cf7337e5c53c383ce3a051760a161886 |

All twelve prior approved ROOT source bytes independently match runs/asset-set-memory-v1/code-qa-receipt.json. Prior model/loss/masks/checkpoint/memory/data/guard evidence remains applicable to its unchanged scope.

## Findings and evidence interpretation

No blocking allocation/gradient/guard correctness finding remains. New run() source compared against approved memory-probe run(): execution metadata adds diagnostic-only/original_v1; only the first N2 update per rank is routed through allocation_update; other updates call unchanged original.complete_update. Exact checkpointed model/full encoder/NF4 BF16/FP32 trainables/CPUAdamW/clipping/loss/masks and connected all-asset attention remain unchanged. No custom autograd, new optimizer, offload, precision/rank/encoder remedy or admission revision.

The retained phase1 CPU artifact cpu-phase1/cpu-trace.json is257829bytes, SHA2568a9973bf8016ca2597e9fb86df87e8d76afac4c04def287d6b06c8ae2ae63420. Independent read verifies283 bounded events/no drops, full shared projection[5120,17600] FP32=360448000bytes (343.75MiB), and both N2/N4 patterns: first incoming pointer becomes native .grad, second incoming pointer differs from existing .grad, and post-accumulation retains the existing native pointer. This proves a fixed shared incoming-gradient temporary/in-place accumulation pattern on CPU, not per-asset persistent gradients or CUDA physical lifetime. The full trace was not rerun; later observer fields are not retroactively attributed to it.

Pinned bnb MatMul4Bit.backward explicitly dequantizes full B for input gradient, and installed CUDA dequantize kernel allocates the supplied full shape. Gate_up[35840,5120] BF16 derives367001600bytes (350MiB). This is a distinct source-derived competing allocation hypothesis, not proof of which allocation sets a GPU peak. Aliases/async reuse/backend paths cannot be inferred from wrapper release or historical350MiB reservation growth.

TorchDispatchMode stores bounded numeric metadata and weak references only, with no tensor/graph copy or offload. Incoming/post-accumulate hooks record second-microstep gradient identities; weakref wrapper release is explicitly not physical storage free. Allocator history starts after first backward, captures at second incoming/post-accumulate/backward/finalization/optimizer/zero-grad boundaries and disables in finally. Callback and both hooks restore on success/error. Unsupported history APIs or capture failures are terminal, not silently bypassed; cleanup failure is attached to an existing primary exception. There is no retained graph/second persistent gradient buffer introduced by diagnostic code.

CudaAllocationHistory uses inspected torch2.7.1 internal APIs with ring8192, maximum6 snapshots, last512 qualifying >=128MiB/OOM events, at most64 large blocks and8 selected frames per action; dispatch caps4096 metadata events and bounded stacks. Relevant bnb/encoder callers are prioritized without assuming stack order. Ring/filter/block truncation flags and original frame indices/counts are retained. Alloc/free_requested/free_completed actions and active/awaiting-free/inactive states are distinct from Python wrapper deaths. Event ordinals have no wall-clock timestamp; snapshot start/end bound observation only. Recording starts after the first native gradient exists, so its earlier allocation event need not be present. Missing free/stack evidence can be asynchronous, pre-recording or truncated; it is not proof of a leak. External/workspace allocations may be invisible. Physical peak attribution must remain unknown unless measured pointer/size/actions/lifetimes and attribution evidence support it.

**Known nonblocking label limitation:** AllocationTrace hardcodes event evidence text as measured CPU tensor metadata, even when reused for CUDA outputs, and carries a CPU-trace limitation string. The recorded device field remains explicit/truthful. Treat these events solely as Python-observed tensor metadata on their recorded device, never as measured physical GPU allocator actions. Separate CudaAllocationHistory actions plus pointer/size/stack correlation govern any GPU attribution. This review does not silently reinterpret the CPU label as GPU physical evidence. The label does not alter computation/guards or prevent distinguishing the two evidence streams, so it does not block this diagnostic code scope.

## Admission, launcher and safety

admit_next is the identical original function object; prewarmup/pregradient baseline delegates to approved capture_baseline after model+CPUoptimizer construction. Same total-minus-free accounting,11100MiB cap,512MiB spare/minimum256MiB/quadratic/time formula; no subtraction of alleged fixed costs or baseline inflation. Reference is exact checkpointed actual manifest4400614951072b6982f2dd272e26ba62ba0092d4e0abdf19cf2e6630694c791a, with earlier original reference retained historically. Diagnostic driver preserves one base/ranks0 then8/B1/N2 first; N4/8/12 only exact reviewed admission; any OOM/guard/finiteness failure terminates without retry.

Fixed wrapper requires five current formal code approvals, exact16-source receipt plus model/probe/allocation report and self hashes, correct reference/checkpointing/original_v1/512spare authorization, genuine operator matching fresh effective route and invocation before fixed command. Existing host boundary/shared GPU lock/process-group cleanup,1190s timeout+8s cleanup under1200s overall and600s post-load watchdog remain. Unchanged ProcessTelemetry/3s freshness/allocator margin-tightening/loading sidecar and hard-stop diagnostics are reused; routing grants no host/GPU permission.

## Checks actually run

Commands from QA worktree with CUDA_VISIBLE_DEVICES='', PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 where relevant, OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1.

1. `/home/linde/Desktop/crypto-predictor/.venv/bin/python -c 'import sys; sys.path.insert(0,"/home/linde/Desktop/crypto-predictor"); import crypto_predictor; crypto_predictor.__path__.insert(0,"/home/linde/Desktop/crypto-predictor/.worktrees/systems/crypto_predictor"); import pytest; raise SystemExit(pytest.main(["-q","/home/linde/Desktop/crypto-predictor/.worktrees/systems/tests/test_asset_set_allocation.py","-p","no:cacheprovider"]))'` — exit0, **12 passed in7.51s**, runs/asset-set-allocation-code-qa/tests.log. Tests observer bounds/weakrefs, fixed shared-gradient patterns, bounded mocked allocator free actions/frames/truncation, exact update/moment equality, variance isolation/missing-gradient blocking, terminal API/cleanup errors, and actual installed three-layer checkpointed Phi3 rank0/8 masking/weighted-update/strict-resume equivalence. No actual CUDA history was started. Candidate test uses the backbone interpreter only for tiny CPU Phi3 subprocess.
2. `/home/linde/Desktop/crypto-predictor/.venv/bin/python runs/asset-set-allocation-code-qa/independent.py` — exit0, independent.log. Verifies saved full CPU trace hash/size/pointer identities without rerun, shared-versus-derived sizes, recursive result contains no tensors, successful cleared gradients/callback/hook cleanup, and injected snapshot-write failure remains terminal while history/callback/both hooks restore. CUDA stayed uninitialized.
3. Bounded run() AST-source diff, exact source/wrapper/old receipt hashes, installed API/source attribution reads, git diff --check for report — exit0. No prior model/data/memory suites rerun.

## Limits and disposition

PASS approves diagnostic code, not a physical-GPU conclusion or further remedy. Bounded future GPU evidence may be incomplete due history truncation, pointer reuse, async operations or missing stacks; those cases remain unknown. Instrumentation overhead must not be presented as production throughput. Existing model/architecture/weights/admission remain unchanged. No acquisition PID3326889, checkpoints39/352, real fit/holdout, predictive/calibration/profitability claim. Actual execution still requires the separate specifically host-approved systems session and independent result review; no rerun or permission follows from this report alone.
