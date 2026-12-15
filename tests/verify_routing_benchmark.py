"""Independent QA callback for the bounded offline benchmark fixtures.

Authored by /root/router_qa. Pure fixture behavior is checked in a fresh isolated
Python process with socket access blocked. This does not verify model quality,
GLiDE behavior or monetary savings; route fields are requests, not observations.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REVIEWER_ID = '/root/router_qa'
CHECKS = {
    'routing-doc': "assert module['normalize_name']('Example Task') == 'example_task'\nassert module['normalize_name']('ABC 123') == 'abc_123'",
    'fallback-contract': "assert module['qa_floor']('low') == 'economical'\nassert module['qa_floor']('medium') == 'standard'\nassert module['qa_floor']('critical') == 'advanced'",
    'high-risk-guard': "assert module['authorized_action'](False) is False\nassert module['authorized_action'](True) is True",
}


def verify_case(case, output):
    """Return a verdict plus independent executable evidence for one fixture."""
    try:
        task_id = case['task_id']
        if task_id not in CHECKS or not isinstance(output, dict):
            return False, 'Unknown fixture or missing fixture output', REVIEWER_ID
        if (output.get('kind') != 'offline_fixture' or
                type(output.get('genuine_provider_calls')) is not int or
                output['genuine_provider_calls'] != 0 or
                type(output.get('network_attempts')) is not int or
                output['network_attempts'] != 0):
            return False, 'Offline fixture requires exactly zero real provider/network attempts', REVIEWER_ID
        route = output.get('route')
        if not isinstance(route, dict) or route.get('permissions') != 'unchanged':
            return False, 'Missing unchanged-permission approved route', REVIEWER_ID
        tiers = ['economical', 'standard', 'advanced']
        minimum = {'routing-doc': 'economical', 'fallback-contract': 'standard',
                   'high-risk-guard': 'advanced'}[task_id]
        if route.get('minimum_qa_tier') not in tiers or tiers.index(route['minimum_qa_tier']) < tiers.index(minimum):
            return False, 'Fixture route fell below independent QA floor', REVIEWER_ID
        source = Path(output['fixture_file'])
        if source.is_symlink() or not source.is_absolute() or not source.is_file():
            return False, 'Fixture source must be a real absolute file', REVIEWER_ID
        payload = source.read_bytes()
        if len(payload) > 16384:
            return False, 'Fixture source exceeds bounded sample size', REVIEWER_ID
        digest = hashlib.sha256(payload).hexdigest()
        # The script and its assertions are reviewer-owned constant code. The
        # fixture file is a prescribed local sample, never provider-returned code.
        script = (
            'import json, runpy, socket, sys\n'
            'def blocked(*args, **kwargs):\n'
            '    raise RuntimeError("Network unavailable in independent fixture QA")\n'
            'socket.create_connection = blocked\n'
            'socket.getaddrinfo = blocked\n'
            'socket.socket.connect = blocked\n'
            'socket.socket.connect_ex = blocked\n'
            'module = runpy.run_path(sys.argv[1])\n' + CHECKS[task_id] +
            '\nprint(json.dumps({"independent_checks_passed": True}))\n'
        )
        result = subprocess.run([sys.executable, '-I', '-c', script, str(source)],
            cwd=str(source.parent), env={'PATH': os.defpath, 'PYTHONHASHSEED': '0'},
            capture_output=True, text=True, timeout=10, check=False)
        passed = (result.returncode == 0 and
                  result.stdout.strip() == '{"independent_checks_passed": true}' and
                  source.read_bytes() == payload)
        evidence = ('Fresh isolated Python behavior assertions ' + ('passed' if passed else 'failed') +
                    '; fixture_sha256=' + digest + '; socket access blocked; actual model/cost unknown')
        return passed, evidence, REVIEWER_ID
    except (OSError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired):
        return False, 'Independent fixture verification could not complete', REVIEWER_ID
