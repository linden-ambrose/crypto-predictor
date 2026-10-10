#!/usr/bin/env python3
"""Systems-worker-only launcher: python scripts/gpu_job.py -- COMMAND ARGS."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crypto_predictor.systems import gpu_lock, gpu_lock_path, run_locked_command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nonblocking', action='store_true')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == '--':
        command = command[1:]
    if not command:
        parser.error('provide a command after --')
    try:
        with gpu_lock(blocking=not args.nonblocking) as handle:
            import torch
            if not torch.cuda.is_available():
                parser.exit(2, 'GPU preflight failed: CUDA unavailable; no job launched.\n')
            print(f'GPU lock: {gpu_lock_path()}', flush=True)
            return run_locked_command(command, handle)
    except BlockingIOError:
        parser.exit(3, 'GPU busy: shared project lock held.\n')


if __name__ == '__main__':
    raise SystemExit(main())
