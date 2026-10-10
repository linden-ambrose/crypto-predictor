# GPU visibility diagnosis and bounded readiness probe

## Diagnosis: sandbox visibility, not a demonstrated host driver defect

At 2026-10-10T20:14:34Z the approved host comparison succeeded:
RTX 5070, driver 595.91.07, compute capability 12.0, total 12227 MiB,
free 11243 MiB in the explicit query. VRAM fluctuates with desktop processes;
the preceding default table sampled 524 MiB used. `nvidia-smi` reports CUDA
13.2 as the driver's supported maximum, not an installed CUDA toolkit.

| Evidence | Sandbox | Approved host |
|---|---|---|
| `nvidia-smi` exit code | 9 | 0 |
| stdout | Driver communication failure | GPU table and successful query |
| stderr | Empty | Empty |
| `/dev/nvidia*` device nodes | None | nvidia0, nvidiactl, nvidia-uvm, nvidia-uvm-tools, nvidia-modeset |
| proc GPU identity | RTX 5070 | RTX 5070 |
| main `.venv` | torch 2.6.0+cpu, no CUDA build | Same CPU-only build |

Exact commands/stdout/stderr/exit codes are preserved in ignored
`runs/gpu-diagnosis/sandbox.json` and `host.json`. No device node, driver,
module, permission, system library or global environment was changed.
Library symlinks resolve to 595.91.07. The package-status capture shows
595 installed and old 580 components as residual `config-files`, rather
than two installed driver versions. Earlier failure/coexistence inferences
in milestone A were provisional and are superseded by this comparison.

There are two independent limitations: sandbox device nodes are hidden,
and the original local Python environment deliberately uses CPU-only torch.
Neither requires automatic driver repair. GPU commands need the permitted
host execution context and a separate CUDA-enabled project environment.

## Official compatibility evidence checked 2026-10-10

[NVIDIA compute capability table](https://developer.nvidia.com/cuda/gpus)
lists RTX 5070 under capability 12.0. [PyTorch 2.7 release](https://pytorch.org/blog/pytorch-2-7/)
introduced Blackwell support and CUDA 12.8 wheels. The
[official previous-version commands](https://pytorch.org/get-started/previous-versions/)
explicitly publish torch 2.7.1 for the cu128 index. This deliberately pinned
historical release is a bounded compatibility probe, rather than a claim
that 2.7.1 is the current release.

[CUDA 12.8 Update 1 release notes](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html)
give Linux toolkit driver 570.124.06 and describe backward compatibility
with later drivers; observed 595.91.07 exceeds that version. This supports
the proposed runtime/driver pairing, subject to actual execution checks.
[Current PyTorch 2.12 guidance](https://pytorch.org/blog/pytorch-2-12-release-blog/)
deprecates new cu128 wheels and recommends CUDA 13.0+ for newer Blackwell
deployments, requiring Linux driver 580.65.06 or later. A subsequent model
environment can select a current release after its exact requirements are known.

The tiny readiness test uses float32 only. BF16 support is queried and
recorded, but no mixed precision or quantized backbone compatibility is
asserted. FP16/BF16/FP8/model kernels need model-specific verification.

## Reproduce the evidence and probe

Only training/systems may launch GPU jobs. From the main repository:

```bash
.venv/bin/python scripts/gpu_diagnose.py --label sandbox --output runs/gpu-diagnosis-new
# Run in a normal terminal or approved host context:
.venv/bin/python scripts/gpu_diagnose.py --label host --output runs/gpu-diagnosis-new
UV_CACHE_DIR=/tmp/crypto-uv-cache uv venv --python /usr/bin/python3 .venv-gpu
UV_CACHE_DIR=/tmp/crypto-uv-cache uv pip install --python .venv-gpu/bin/python torch==2.7.1 numpy==2.2.6 --index-url https://download.pytorch.org/whl/cu128
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-gpu/bin/python scripts/gpu_job.py -- .venv-gpu/bin/python scripts/gpu_probe.py --output runs/gpu-diagnosis-new/probe.json
```

The separate `.venv-gpu` is ignored; the main CPU `.venv` stays unchanged.
Downloaded packages are runtime wheels, not pretrained model weights.
Do not rerun venv creation over an existing environment; use the existing
GPU environment when present. Evidence paths must be fresh.

The launcher resolves one main `.gpu.lock` across worktrees. The probe
requires an inherited matching lock descriptor and rejects direct invocation.
It executes a real CUDA matrix multiply, then a tiny SmallForecaster
forward/backward/first Adam optimizer step, verifies finite outputs/gradients,
nonzero encoder gradients and weight updates, frozen weights unchanged and
ordered intervals. It records synchronized elapsed time, peak allocated and
reserved memory, and before/after whole-device memory snapshots. A passing
probe establishes only this tiny float32 workload, not feasibility for an
8 GB external backbone or predictive performance.

## Result

The approved host execution passed at 2026-10-10T20:22:49Z. Evidence:
`runs/gpu-diagnosis/probe.json`, GPU package freeze in
`runs/gpu-diagnosis/requirements-gpu.txt`, and unchanged CPU dependency
verification in `runs/gpu-diagnosis/cpu-env-unchanged.json`.

| Check | Observed result |
|---|---|
| GPU runtime | torch 2.7.1+cu128, CUDA build 12.8; compiled sm_120 and compute_120 |
| Real CUDA matrix multiply | Finite; synchronized sum 510720.0 |
| Complete tiny float32 step | Forward + backward + first Adam step passed, 4.423 seconds including setup |
| Encoder gradient / update | Finite norm 0.4218311; weights updated |
| Frozen weights / intervals | Unchanged frozen backbone; ordered finite output bounds |
| Loss / Adam state | Finite loss 1.5609907; four optimizer parameter state entries |
| Peak allocated / reserved | 17,065,472 / 23,068,672 bytes |
| Whole-device before / after | 536 / 777 MiB reported used; 11232 / 10990 MiB free; total 12227 MiB |
| BF16 | Runtime reports supported; no BF16 training step tested |
| CPU environment | All original 15 pinned versions match; torch remains 2.6.0+cpu |

No GPU job remains running. Whole-device snapshots include desktop/context
allocations and NVIDIA accounting reservations, so reported used+free need
not sum exactly to total. These observations are not a model memory budget.
The GPU environment contains only runtime dependencies and occupies about
6.3 GiB installed; compressed wheel downloads were about 3.8 GiB. The
installation took about 6.5 minutes after approved DNS/network retry.
No system modifications or model weight downloads occurred.

The scripts passed Python compile checks. Direct probe invocation was
intentionally rejected before CUDA work because no inherited lock descriptor
was supplied; saved evidence is `direct-invocation-rejected.json`.
The exact external backbone identifier remains missing; no model weights or
external-backbone memory probe is included in this milestone.
