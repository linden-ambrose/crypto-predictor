"""Audited DNS-only child. Invoke through task_router execute-operation.

No project imports, environment inspection, file reads, supplied code or shell.
The parent validates the signed task, verifies this file and bounds runtime.
"""
import json
import socket
import sys


def inspect_dns(hostname):
    try:
        records = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except socket.gaierror as error:
        return {'ok': False, 'error': 'dns_resolution_failed', 'errno': error.errno}
    except OSError as error:
        return {'ok': False, 'error': 'resolver_os_error', 'errno': error.errno}
    addresses = sorted({record[4][0] for record in records})
    if len(addresses) > 128:
        return {'ok': False, 'error': 'resolver_result_limit', 'errno': None}
    return {'ok': True, 'addresses': addresses}


def main():
    if len(sys.argv) != 2:
        return 2
    print(json.dumps(inspect_dns(sys.argv[1]), sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
