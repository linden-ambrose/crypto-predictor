"""Validate narrow runtime-version evidence without launching another client.

A selected Codex session is authoritative. Host-terminal captures are useful only
outside a session, or as explicitly requested corroboration of that session.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.-]+)?\Z")
_SESSION_ID = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\Z")
_MAX_AGE = 24 * 60 * 60
_MAX_BYTES = 65536


def _version(value):
    if not isinstance(value, str) or not _VERSION.fullmatch(value):
        raise ValueError('Invalid runtime client version')
    return value


def _fresh(timestamp, now):
    age = now.timestamp() - timestamp
    if not 0 <= age <= _MAX_AGE:
        raise ValueError('Runtime version evidence is stale or future dated')


def _host_version(path, now):
    try:
        with Path(path).open('rb') as stream:
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError('Host runtime evidence exceeds size limit')
        data = json.loads(raw)
        if not isinstance(data, dict) or set(data) != {'schema_version', 'client_version', 'captured_at_utc'}:
            raise ValueError('Invalid host runtime evidence schema')
        if type(data['schema_version']) is not int or data['schema_version'] != 1:
            raise ValueError('Invalid host runtime evidence schema version')
        stamp = data['captured_at_utc']
        if not isinstance(stamp, str):
            raise ValueError('Invalid host runtime evidence timestamp')
        captured = datetime.fromisoformat(stamp.replace('Z', '+00:00'))
        if captured.tzinfo is None or captured.utcoffset().total_seconds() != 0:
            raise ValueError('Host runtime evidence timestamp must be UTC')
        _fresh(captured.timestamp(), now)
        return _version(data['client_version'])
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, OverflowError) as exc:
        raise ValueError('Host runtime version evidence unavailable or malformed') from exc


def _session_version(session_id, session_home, now):
    if not isinstance(session_id, str) or not _SESSION_ID.fullmatch(session_id):
        raise ValueError('Invalid current runtime session ID')
    home = Path(session_home).expanduser().resolve()
    matches = list(home.glob(f'*/*/*/rollout-*{session_id}.jsonl'))
    if len(matches) != 1:
        raise ValueError('Current runtime metadata missing or ambiguous')
    path = matches[0]
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(home):
            raise ValueError('Current runtime metadata escapes session directory')
        _fresh(resolved.stat().st_mtime, now)
        with resolved.open('rb') as stream:
            line = stream.readline(_MAX_BYTES + 1)
        if len(line) > _MAX_BYTES:
            raise ValueError('Current runtime metadata exceeds size limit')
        record = json.loads(line)
        if not isinstance(record, dict) or record.get('type') != 'session_meta':
            raise ValueError('Current runtime metadata must start with session_meta')
        payload = record.get('payload')
        if not isinstance(payload, dict) or payload.get('id') != session_id:
            raise ValueError('Current runtime metadata session ID mismatch')
        return _version(payload.get('cli_version'))
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, OverflowError) as exc:
        raise ValueError('Current runtime version evidence unavailable or malformed') from exc


def client_version(session_id=None, session_home=None, host_evidence=None, now=None) -> str:
    """Return a fresh evidenced version; never fall back from invalid session data.

    ``session_home`` is the sessions root (normally ~/.codex/sessions). Explicit
    host evidence is also checked against an active session when one is selected.
    """
    now = datetime.now(timezone.utc) if now is None else now
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset().total_seconds() != 0:
        raise ValueError('Runtime evidence validation time must be UTC')
    if session_id is None:
        # Workers inherit the overseer's SESSION_ID; THREAD_ID identifies the
        # actual active worker. A present but invalid thread ID fails closed.
        session_id = os.environ.get('CODEX_THREAD_ID', os.environ.get('CODEX_SESSION_ID'))
    if session_id is not None:
        version = _session_version(session_id, session_home or Path.home()/'.codex/sessions', now)
        if host_evidence is not None and _host_version(host_evidence, now) != version:
            raise ValueError('Host capture and current runtime client versions differ')
        return version
    path = host_evidence if host_evidence is not None else Path(__file__).resolve().parents[1]/'runs/codex-runtime-capabilities.json'
    return _host_version(path, now)
