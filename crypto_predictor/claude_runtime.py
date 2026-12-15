"""Claude Code client evidence for the task router (metadata only).

The validator computes exactly one transcript path from (project root, session,
agent, home). It reads only a fixed set of metadata fields and never returns
prompt, message or tool content, nor any environment value other than the four
client-selection variables. Nothing here launches a client or touches a network.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from .routing_contracts import ContractError, RouteBlocked, safe_text
from .routing_policy import _unique_object, validate_config

CLIENT = 'claude_code'
MAX_AGE = 24 * 60 * 60
MAX_BYTES = 32 * 1024 * 1024
_UUID = re.compile(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\Z')
# Pinned from a real subagent transcript: 'a' followed by 16 lowercase hex digits.
_AGENT = re.compile(r'a[0-9a-f]{16}\Z')
_ACTOR = re.compile(r'claude-code:([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})/agent-(a[0-9a-f]{16})\Z')
_VERSION = re.compile(r'[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.-]+)?\Z')
_EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max')
_OVERLAY_KEYS = ('client', 'model_map_version', 'tiers', 'models')


def detect_client(environ=None):
    """Return (client, session_id|None) from the four permitted variables only."""
    env = os.environ if environ is None else environ
    claude = env.get('CLAUDECODE') == '1'
    codex = bool(env.get('CODEX_THREAD_ID') or env.get('CODEX_SESSION_ID'))
    if claude and codex:
        raise RouteBlocked('Ambiguous client: both Claude Code and Codex are indicated')
    if claude:
        session = env.get('CLAUDE_CODE_SESSION_ID')
        if not isinstance(session, str) or not _UUID.fullmatch(session):
            raise RouteBlocked('Claude Code session ID missing or invalid')
        return CLIENT, session
    if codex:
        return 'codex', None
    raise RouteBlocked('No client detected; pass --client explicitly')


def valid_session(value):
    if not isinstance(value, str) or not _UUID.fullmatch(value):
        raise RouteBlocked('Claude Code session ID missing or invalid')
    return value


def bind_session(session_id=None, environ=None):
    """Explicit or environment session UUID; a Claude router never runs unbound."""
    if session_id is not None:
        return valid_session(session_id)
    client, session = detect_client(environ)
    if client != CLIENT:
        raise RouteBlocked('Claude Code session unavailable in this environment')
    return session


def actor_id(session_id, agent_id):
    if not _UUID.fullmatch(str(session_id)) or not _AGENT.fullmatch(str(agent_id)):
        raise RouteBlocked('Invalid Claude session or agent ID')
    return f'claude-code:{session_id}/agent-{agent_id}'


def parse_actor(value):
    match = _ACTOR.fullmatch(value) if isinstance(value, str) else None
    if not match:
        raise RouteBlocked('Expected canonical Claude Code actor ID')
    return match.group(1), match.group(2)


def encode_project(root):
    return re.sub(r'[^A-Za-z0-9]', '-', str(Path(root).resolve()))


def expected_path(root, session_id, agent_id, home=None):
    base = Path(home) if home is not None else Path.home()
    project = base / '.claude/projects' / encode_project(root)
    return (project / session_id / 'subagents' / f'agent-{agent_id}.jsonl',
            project / f'{session_id}.jsonl')


def _check_components(path, projects):
    """No symlink at ~/.claude, ~/.claude/projects or any component below it."""
    try:
        relative = path.relative_to(projects)
    except ValueError:
        raise RouteBlocked('Claude evidence outside projects directory') from None
    for guard in (projects.parent, projects):
        if guard.is_symlink():
            raise RouteBlocked('Symlink in Claude evidence path')
    current = projects
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise RouteBlocked('Symlink in Claude evidence path')


def _check_info(info, uid, now):
    """Fail closed on type, ownership, permissions, size and freshness."""
    if not stat.S_ISREG(info.st_mode):
        raise RouteBlocked('Claude transcript is not a regular file')
    if info.st_uid != uid:
        raise RouteBlocked('Claude transcript owner mismatch')
    if info.st_mode & 0o022:
        raise RouteBlocked('Claude transcript writable by others')
    if info.st_size > MAX_BYTES:
        raise RouteBlocked('Claude transcript exceeds size limit')
    if not 0 <= now - info.st_mtime <= MAX_AGE:
        raise RouteBlocked('Claude transcript stale or future dated')


def _read_checked(path, projects, uid, now):
    """Open without following links, validate the opened descriptor, hash the same bytes."""
    _check_components(path, projects)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        raise RouteBlocked('Claude transcript missing or unsafe to open') from None
    with os.fdopen(fd, 'rb') as stream:
        _check_info(os.fstat(stream.fileno()), uid, now)
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise RouteBlocked('Claude transcript exceeds size limit')
    return raw


def _utc_stamp(value):
    if not isinstance(value, str):
        raise RouteBlocked('Invalid transcript timestamp')
    try:
        stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        raise RouteBlocked('Invalid transcript timestamp') from None
    if stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0:
        raise RouteBlocked('Transcript timestamp must be UTC')
    return stamp.timestamp()


def observe(root, actor, home=None, now=None, uid=None):
    """Validate the one expected transcript and return identity metadata only."""
    session, agent = parse_actor(actor)
    sub, main = expected_path(root, session, agent, home)
    base = Path(home) if home is not None else Path.home()
    projects = base / '.claude/projects'
    uid = os.getuid() if uid is None else uid
    now = datetime.now(timezone.utc).timestamp() if now is None else now
    _read_checked(main, projects, uid, now)  # sibling must exist and pass the same checks
    try:
        raw = _read_checked(sub, projects, uid, now)
        digest = hashlib.sha256(raw).hexdigest()
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    except RouteBlocked:
        raise
    except Exception:  # RecursionError, UnicodeError, ValueError, ...: never leak content
        raise RouteBlocked('Claude transcript unreadable or malformed') from None
    return _summarize(records, session, agent, actor, sub, digest, now)


def _summarize(records, session, agent, actor, sub, digest, now):
    models, wire_models, efforts, versions, stamps = set(), set(), set(), set(), []
    api_errors = 0
    for record in records:
        if not isinstance(record, dict):
            raise RouteBlocked('Malformed Claude transcript record')
        if 'sessionId' in record and record['sessionId'] != session:
            raise RouteBlocked('Transcript session ID mismatch')
        if 'agentId' in record and record['agentId'] != agent:
            raise RouteBlocked('Transcript agent ID mismatch')
        if record.get('isSidechain') is False:
            raise RouteBlocked('Transcript is not a subagent sidechain')
        version = record.get('version')
        if version is not None:
            if not isinstance(version, str) or not _VERSION.fullmatch(version):
                raise RouteBlocked('Invalid transcript client version')
            versions.add(version)
        kind = record.get('type')
        if kind == 'assistant':
            message = record.get('message')
            model = message.get('model') if isinstance(message, dict) else None
            if not isinstance(model, str) or not model:
                raise RouteBlocked('Assistant record lacks model')
            # Client-synthesized API-error turns (e.g. HTTP 429) are not model output.
            if model == '<synthetic>' and record.get('isApiErrorMessage') is True:
                api_errors += 1
                continue
            models.add(model)
            stamps.append(_utc_stamp(record.get('timestamp')))
        elif kind == 'api-request':
            params = record.get('params')
            if not isinstance(params, dict) or not isinstance(params.get('model'), str):
                raise RouteBlocked('Malformed api-request parameters')
            wire_models.add(params['model'])
            config = params.get('output_config')
            effort = config.get('effort') if isinstance(config, dict) else None
            if effort is not None and effort not in _EFFORTS:
                raise RouteBlocked('Unrecognized wire effort')
            efforts.add(effort)
    if len(models) != 1 or len(wire_models) != 1:
        raise RouteBlocked('Ambiguous or missing Claude model evidence')
    if len(efforts) > 1:
        raise RouteBlocked('Ambiguous Claude effort evidence')
    if len(versions) != 1:
        raise RouteBlocked('Ambiguous or missing Claude client version')
    effort = next(iter(efforts)) if efforts else None
    if not stamps:
        raise RouteBlocked('No timestamped assistant evidence')
    latest = max(stamps)
    if not 0 <= now - latest <= MAX_AGE:
        raise RouteBlocked('Transcript observation timestamp stale or future dated')
    return {'client': CLIENT, 'actor_id': actor,
            'actual_model': next(iter(models)), 'actual_reasoning_effort': effort,
            'requested_model_wire': next(iter(wire_models)),
            'model_provenance': 'api_response_message_model',
            'effort_provenance': 'client_request_params' if effort is not None else 'unobserved',
            'runtime_client_version': next(iter(versions)), 'runtime_session_id': session,
            'runtime_observed_at': datetime.fromtimestamp(latest, timezone.utc).isoformat(),
            'runtime_evidence_path': str(sub), 'runtime_evidence_sha256': digest,
            **({'api_error_records': api_errors} if api_errors else {})}


def load_overlay(path):
    try:
        text = Path(path).read_text(encoding='utf-8')
        if len(text) > 65536:
            raise ContractError('Claude configuration exceeds size budget')
        return json.loads(text, object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise ContractError('Cannot read valid Claude router configuration') from None


def merge_config(base, overlay):
    """Replace only model identity fields; base policy fields are never overridden."""
    if not isinstance(overlay, dict) or set(overlay) != set(_OVERLAY_KEYS) or overlay['client'] != CLIENT:
        raise ContractError('Claude configuration may define only client, model_map_version, tiers, models')
    safe_text(overlay['model_map_version'], 80)
    merged = {k: v for k, v in base.items()}
    for key in _OVERLAY_KEYS[1:]:
        merged[key] = overlay[key]
    return validate_config(merged)
