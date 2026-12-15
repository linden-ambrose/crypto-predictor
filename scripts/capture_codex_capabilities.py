#!/usr/bin/env python3
"""Capture only the installed host CLI version; run from a normal terminal."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/'runs/codex-runtime-capabilities.json')
    args = parser.parse_args(argv)
    if any(name in os.environ for name in ('CODEX_SESSION_ID', 'CODEX_THREAD_ID')):
        parser.error('Run from a normal host terminal outside a Codex session')
    try:
        result = subprocess.run(['codex', '--version'], stdout=subprocess.PIPE, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f'Host version capture failed: {exc}', file=sys.stderr)
        return 1
    match = re.fullmatch(r'codex-cli ([0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.-]+)?)\s*', result.stdout)
    if match is None:
        print('Host CLI returned an invalid version response', file=sys.stderr)
        return 1
    evidence = {'schema_version': 1, 'client_version': match.group(1), 'captured_at_utc': datetime.now(timezone.utc).isoformat()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.is_symlink():
        print('Host capture output must not be a symlink', file=sys.stderr)
        return 1
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=args.output.parent, prefix=args.output.name+'.', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(evidence, indent=2)+'\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, args.output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    print(f'Host CLI version {match.group(1)} captured at {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
