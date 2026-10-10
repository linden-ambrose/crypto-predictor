#!/usr/bin/env python3
"""Read-only GPU diagnostics. Writes evidence only under the requested run dir."""
import argparse
import glob
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


def capture(command):
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=30)
        return {'command': command, 'exit_code': result.returncode,
                'stdout': result.stdout, 'stderr': result.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'command': command, 'exit_code': None, 'stdout': '', 'stderr': str(error)}


def diagnose(python):
    commands = [
        ['nvidia-smi'],
        ['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.free,compute_cap', '--format=csv,noheader'],
        ['cat', '/proc/driver/nvidia/version'],
        ['ldconfig', '-p'],
        ['dpkg-query', '-W', '-f=${binary:Package}\t${Version}\t${db:Status-Status}\n', 'libnvidia-compute-*', 'nvidia-utils-*', 'nvidia-driver-*', 'nvidia-dkms-*'],
        [python, '-c', 'import json,torch; print(json.dumps(dict(torch=torch.__version__,cuda_build=torch.version.cuda,cuda_available=torch.cuda.is_available(),architectures=torch.cuda.get_arch_list())))'],
    ]
    for filename in glob.glob('/proc/driver/nvidia/gpus/*/information'):
        commands.append(['cat', filename])
    devices = []
    for filename in glob.glob('/dev/nvidia*'):
        path = Path(filename)
        info = path.stat()
        devices.append({'path': filename, 'is_directory': path.is_dir(),
                        'mode': oct(info.st_mode), 'uid': info.st_uid, 'gid': info.st_gid,
                        'readable': os.access(path, os.R_OK), 'writable': os.access(path, os.W_OK)})
    links = {p: os.path.realpath(p) for p in ['/usr/lib/x86_64-linux-gnu/libcuda.so.1',
                                             '/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1']}
    return {'created_at': datetime.now(timezone.utc).isoformat(),
            'devices': devices, 'library_links': links, 'captures': [capture(c) for c in commands]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--label', choices=['sandbox', 'host'], required=True)
    parser.add_argument('--python', default=sys.executable)
    args = parser.parse_args()
    directory = Path(args.output)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{args.label}.json'
    if path.exists():
        parser.error(f'evidence already exists: {path}')
    report = diagnose(args.python)
    report['context_label'] = args.label
    path.write_text(json.dumps(report, indent=2) + '\n')
    smi = report['captures'][0]
    print(json.dumps({'evidence': str(path), 'nvidia_smi_exit': smi['exit_code'],
                      'device_nodes': [d['path'] for d in report['devices']]}))


if __name__ == '__main__':
    main()
