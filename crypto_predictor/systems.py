"""JSON experiment persistence and shared advisory GPU admission lock."""
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
import fcntl
import json
import os
from pathlib import Path
import platform
import subprocess
import signal
import sys
from datetime import datetime, timezone


def project_root(cwd=None):
    common = subprocess.check_output(
        ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
        cwd=cwd, text=True).strip()
    return Path(common).resolve().parent


def gpu_lock_path(cwd=None):
    return project_root(cwd) / '.gpu.lock'


@contextmanager
def gpu_lock(cwd=None, blocking=True):
    """Hold this lock through the entire job; every worktree resolves one path."""
    with gpu_lock_path(cwd).open('a+') as handle:
        flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        fcntl.flock(handle, flags)
        try:
            yield handle
        finally:
            # Closing releases our reference only. An inherited child descriptor
            # must continue protecting its job if the launcher dies unexpectedly.
            handle.close()


def run_locked_command(command, handle):
    """Run an attached job with inherited admission FD and group cleanup.

    GPU jobs must not daemonize, escape the process group or close their
    inherited CRYPTO_GPU_LOCK_FD while still using the device.
    """
    child = None
    previous = {}

    class JobInterrupted(Exception):
        pass

    def forward(signum, frame):
        if child is not None:
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass
        raise JobInterrupted(signum)

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        previous[signum] = signal.signal(signum, forward)
    try:
        environment = dict(os.environ, CRYPTO_GPU_LOCK_FD=str(handle.fileno()))
        child = subprocess.Popen(command, start_new_session=True,
                                 pass_fds=(handle.fileno(),), env=environment)
        return child.wait()
    except JobInterrupted as interruption:
        if child is not None:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        return 128 + interruption.args[0]
    finally:
        if child is not None:
            # Also stop descendants left behind when the direct child exits.
            # SIGKILL avoids releasing admission while an ignored SIGTERM job
            # remains alive. The launcher holds the lock until cleanup finishes.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _json(value):
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Cannot serialize {type(value).__name__}')


def write_run(path, config, metrics, predictions, metadata):
    """Persist complete caller metadata, including splits, hashes and failures.

    path is a run directory. Overwriting an existing run is rejected.
    Metadata should contain hypothesis, success criteria, dataset, exact splits,
    failures, reviewer findings and promotion decision. No synthetic performance
    claim is implied by these stored metrics.
    """
    import numpy as np
    import torch
    destination = Path(path)
    destination.mkdir(parents=True, exist_ok=False)
    git = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip())
    environment = {'python': sys.version, 'platform': platform.platform(),
                   'numpy': np.__version__, 'torch': torch.__version__,
                   'torch_cuda': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
                   'git_commit': git, 'git_dirty': dirty}
    manifest = {'created_at': datetime.now(timezone.utc).isoformat(),
                'config': config, 'metrics': metrics, 'metadata': metadata,
                'environment': environment}
    (destination / 'manifest.json').write_text(json.dumps(manifest, default=_json, allow_nan=False, indent=2) + '\n')
    with (destination / 'predictions.jsonl').open('w') as stream:
        for prediction in predictions:
            stream.write(json.dumps(prediction, default=_json, allow_nan=False) + '\n')
