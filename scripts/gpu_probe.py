#!/usr/bin/env python3
"""Bounded systems-only CUDA readiness probe; requires inherited launcher lock."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crypto_predictor.systems import gpu_lock_path


def require_launcher_lock():
    fd = int(os.environ.get('CRYPTO_GPU_LOCK_FD', '-1'))
    if fd < 0:
        raise RuntimeError('Use scripts/gpu_job.py; inherited GPU lock FD is required')
    lock_path = gpu_lock_path()
    if os.fstat(fd).st_ino != lock_path.stat().st_ino or os.fstat(fd).st_dev != lock_path.stat().st_dev:
        raise RuntimeError('Inherited descriptor is not the shared project GPU lock')
    with lock_path.open('a+') as contender:
        try:
            fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return str(lock_path)
        raise RuntimeError('Inherited descriptor does not hold exclusive GPU admission')


def gpu_memory():
    result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total,memory.free',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True)
    return {'exit_code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}


def probe():
    lock = require_launcher_lock()
    import torch
    from crypto_predictor.model import SmallForecaster, interval_loss
    torch.set_num_threads(1)
    torch.manual_seed(7)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; CPU results cannot establish readiness')
    device = torch.device('cuda:0')
    properties = torch.cuda.get_device_properties(device)
    report = {'created_at': datetime.now(timezone.utc).isoformat(),
              'lock': lock, 'torch': torch.__version__, 'cuda_build': torch.version.cuda,
              'name': properties.name, 'compute_capability': list(torch.cuda.get_device_capability(device)),
              'compiled_architectures': torch.cuda.get_arch_list(), 'dtype': 'float32',
              'bf16_supported': torch.cuda.is_bf16_supported(), 'total_vram_bytes': properties.total_memory,
              'memory_before': gpu_memory(), 'seed': 7, 'input_shape': [1, 3, 3, 4],
              'backbone_identifier': 'small-local', 'external_backbone_tested': False,
              'scope': 'tiny float32 readiness only; not representative model feasibility',
              'hypothesis': 'Host-visible RTX5070 executes CUDA tensor and complete tiny optimizer step',
              'success_criteria': ['real CUDA matmul', 'finite output/loss/gradients',
                                   'nonzero encoder gradients and update', 'unchanged frozen weights',
                                   'ordered intervals', 'complete first Adam step'],
              'python': sys.version,
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'git_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
              'source_sha256': {str(p.relative_to(Path(__file__).resolve().parents[1])):
                                hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [Path(__file__).resolve(),
                                          Path(__file__).resolve().parents[1] / 'crypto_predictor/model.py']}}
    # Require actual device execution and synchronization before model work.
    tensor = torch.arange(64, device=device, dtype=torch.float32).reshape(8, 8)
    product = tensor @ tensor.T
    torch.cuda.synchronize()
    assert torch.isfinite(product).all() and product.is_cuda
    report['tensor_check_sum'] = product.sum().item()
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    model = SmallForecaster(3, 4, 3).to(device)
    frozen = {n: p.detach().clone() for n, p in model.backbone.named_parameters()}
    encoder_before = model.encoder.projection.weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    features = torch.randn(1, 3, 3, 4, device=device)
    target = torch.randn(1, 3, 3, device=device) * .01
    outputs = model(features)
    loss = interval_loss(*outputs, target, torch.ones_like(target, dtype=torch.bool))
    optimizer.zero_grad()
    loss.backward()
    encoder_grad = model.encoder.projection.weight.grad
    assert encoder_grad is not None and torch.isfinite(encoder_grad).all() and encoder_grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    gradient_norm = encoder_grad.norm().item()
    optimizer.step()  # Includes first-step Adam state allocation.
    torch.cuda.synchronize()
    assert not torch.equal(encoder_before, model.encoder.projection.weight)
    assert all(torch.equal(frozen[n], p) for n, p in model.backbone.named_parameters())
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert all(torch.isfinite(t).all() for t in outputs)
    assert (outputs[1] <= outputs[0]).all() and (outputs[0] <= outputs[2]).all()
    report.update({'status': 'passed', 'loss': loss.item(), 'encoder_gradient_norm': gradient_norm,
                   'complete_step_seconds': time.perf_counter() - started,
                   'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                   'peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
                   'memory_after': gpu_memory(), 'optimizer_state_entries': len(optimizer.state),
                   'frozen_backbone_unchanged': True, 'encoder_updated': True})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        parser.error('output already exists; choose a new evidence file')
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = probe()
    except Exception as error:
        report = {'status': 'failed', 'error': str(error), 'traceback': traceback.format_exc()}
        destination.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report))
        return 2
    destination.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
