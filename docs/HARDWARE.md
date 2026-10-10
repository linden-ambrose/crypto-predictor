# Hardware and local environment

Inspected 2026-10-10. These are observations, not a training feasibility claim.

| Item | Finding |
|---|---|
| GPU | NVIDIA GeForce RTX 5070, reported by `/proc/driver/nvidia/gpus/0000:06:00.0/information`; PCI 10de:2f04 |
| Loaded NVIDIA driver | Open kernel module 595.91.07; firmware 595.91.07 |
| GPU health / free VRAM | `nvidia-smi` failed to communicate with driver. Total and available VRAM could not be measured. GPU jobs blocked. |
| CPU | AMD Ryzen 7 2700X; 8 physical cores / 16 logical CPUs |
| RAM | 31 GiB total, approximately 21 GiB available at inspection; 2 GiB swap |
| Disk | Project filesystem 916 GiB total, approximately 795 GiB available |
| System Python | 3.12.3; no torch or numpy importable in system interpreter |
| CUDA toolkit | No `nvcc` on PATH; no CUDA directory observed in `/usr/local`; toolkit version unverified |
| Installed driver packages | NVIDIA 595.91.07 components and older 580.173.02 components coexist; no diagnosis or changes attempted |
| Git | 2.43.0 |
| Codex | codex-cli 0.162.1 |
| uv | 0.12.23 |

No GPU jobs were launched. No drivers or global Python packages were changed.
The exact backbone identifier remains unspecified; an 8 GB weight footprint
does not imply 8 billion parameters or an 8 GB training footprint.

## Reproduction

From the main repository or any project worktree:

```bash
bash scripts/setup_env.sh
```

The script resolves the Git common directory and creates the one shared main
repository `.venv` with system Python 3.12.3. Dependencies are pinned in
`requirements.txt`: NumPy 2.2.6, pytest 8.3.5, CPU PyTorch 2.6.0+cpu.
Only PyTorch CPU wheels are used; no CUDA runtime or large model weights are
downloaded. Downloads require network access. The initial sandbox DNS failure
was recorded and installation retried with explicit escalated approval.

Use the main repository `.venv/bin/python` from all worktrees. Keep CPU thread
limits at one (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) for smoke runs.

## GPU admission

Only the training/systems worker may use:

```bash
.venv/bin/python scripts/gpu_job.py -- COMMAND ARGS
```

All worktrees resolve the same main repository `.gpu.lock` using
`git rev-parse --path-format=absolute --git-common-dir`. A POSIX advisory
exclusive lock is held throughout the child process. `--nonblocking` exits
with status 3 if occupied. CUDA preflight failure exits with status 2 before
launching any child. This CPU environment intentionally fails GPU preflight.
Other callers must obey the launcher policy; advisory locks do not stop a
process that bypasses the launcher.

The child inherits the lock descriptor, so unexpected launcher death does not
immediately release admission. SIGTERM, SIGINT and SIGHUP are forwarded to the
job's process group; jobs that ignore termination are killed after five seconds.
Remaining descendants in that group are killed before normal admission release.
GPU jobs must remain attached, must not escape the process group, and must retain
`CRYPTO_GPU_LOCK_FD` while using the GPU (including explicitly passing it to any
subprocess that continues after its parent). Daemonized jobs are unsupported.

GPU work needs a functioning driver, measured available VRAM, a suitable
project-local CUDA-enabled PyTorch environment, and the exact backbone
identifier before any measured memory probe. Driver repair is outside this
milestone and must not be attempted automatically.
