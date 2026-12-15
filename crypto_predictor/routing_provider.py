"""Bounded Fastino recommendations and authenticated local decision caching.

This module never authorizes execution. Live inference requires explicit consent
on every recommend call, independently of whether credentials are configured.
"""
import email.utils
import fcntl
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import tempfile
import time
import urllib.error
import urllib.request

from .routing_contracts import (ContractError, Decision, Task, SCHEMA_VERSION,
                                TIERS, SPECIALISTS, MODES, ESCALATIONS, exact,
                                safe_text)

ENDPOINT = 'https://api.fastino.ai/v1/systemone'
REQUEST_MODEL = 'fastino/GLiDE'
# Keep the existing public request identifier; the wire response uses the engine name.
MODEL = REQUEST_MODEL
RESPONSE_MODEL = 'glide'
RESPONSE_MODELS = ('glide', 'glide_v2')
PROVIDER_SCHEMA = 'fastino-systemone-2026-10-13-conditional-escalation-none'
CACHE_VERSION = '2'
MAX_BODY = 65536
CHOICES = dict(model=TIERS, specialist=SPECIALISTS, execution=MODES,
               escalation=ESCALATIONS)
ESCALATION_CRITERIA = {
    'none': 'The task is clear, authorized and ready, with no prior failure or unresolved blocker; no escalation is needed.',
    'retry_new_evidence': 'A prior attempt failed and genuinely new failure evidence supports another bounded attempt.',
    'upgrade_model': 'A prior capability failure warrants a stronger available model; require a higher tier and different model.',
    'clarify': 'Necessary information or authorization is missing or ambiguous; obtain clarification before starting.',
    'stop': 'A real blocker prevents starting or the bounded attempt budget is exhausted.',
}
ACCOUNTING_FIELDS = ('usage', 'token_usage', 'usage_presence', 'usage_type',
                     'usage_extra_fields', 'derived_token_usage', 'decision_valid',
                     'usage_valid', 'usage_warning', 'cost_verified', 'cost_usd')
PROVENANCE_FIELDS = ('source', 'provider', 'model', 'attempts',
                     'latency_ms', 'response_sha256', 'schema_version') + ACCOUNTING_FIELDS


class ProviderError(ValueError):
    """Fixed diagnostics only: never retain exceptions, response bodies or keys."""
    def __init__(self, reason, attempts=0, rejection=False, status=None,
                 diagnostic=None, request_id=None):
        self.reason = reason
        self.attempts = attempts
        self.rejection = rejection
        self.status = status
        self.diagnostic = diagnostic
        self.request_id = request_id
        super().__init__('Fastino recommendation unavailable: ' + reason)


_MISSING = object()


class _ResponseError(ContractError):
    """Only fixed paths/constraints and redacted or allowlisted values survive."""
    def __init__(self, path, expected, value):
        types = {str: 'string', int: 'integer', float: 'number', bool: 'boolean',
                 dict: 'object', list: 'array', type(None): 'null', bytes: 'bytes'}
        actual_type = 'missing' if value is _MISSING else types.get(type(value), 'unknown')
        actual = '[REDACTED]'
        if type(value) is str and value in RESPONSE_MODELS:
            actual = value
        elif type(value) in (int, float) and abs(value) <= 10**9 and math.isfinite(value):
            actual = value
        secret = os.environ.get('FASTINO_API_KEY')
        if secret and secret in str(actual):
            actual = '[REDACTED]'
        self.diagnostic = dict(path=path, expected=expected, actual_type=actual_type,
                               actual=actual, schema_version=PROVIDER_SCHEMA)
        super().__init__('Invalid provider response field')


def _response_exact(value, fields, path, optional=()):
    # Paths contain only our known field names, never untrusted response keys.
    if not isinstance(value, dict):
        raise _ResponseError(path, 'object with exact required fields', value)
    for field in fields:
        if field not in value:
            raise _ResponseError(path + '.' + field, 'required field', _MISSING)
    if set(value) - set(fields) - set(optional):
        raise _ResponseError(path, 'object with exact required fields; no extra fields', value)


def _request_id(headers):
    for key, value in headers.items():
        if (isinstance(key, str) and key.lower() in
                ('requestid', 'request-id', 'x-request-id', 'x-correlation-id')
                and isinstance(value, str) and len(value) <= 64
                and re.fullmatch(r'(?:[0-9a-fA-F]{32}|[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})', value)):
            secret = os.environ.get('FASTINO_API_KEY')
            if secret and (secret in value or value in secret):
                return None
            try:
                return safe_text(value, 64)
            except ContractError:
                return None
    return None


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def _pairs(items):
    result = {}
    for k, v in items:
        if k in result:
            raise ContractError('Duplicate JSON fields')
        result[k] = v
    return result


def _decode(body):
    if not isinstance(body, bytes) or len(body) > MAX_BODY:
        raise ContractError('Invalid bounded JSON response')
    return json.loads(body, object_pairs_hook=_pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(
                          ContractError('Nonfinite JSON value')))


def _probability(v, path):
    if type(v) not in (int, float) or not 0 <= v <= 1 or not math.isfinite(v):
        raise _ResponseError(path, 'finite nonboolean number in [0, 1]', v)


def _usage(d):
    _response_exact(d, ('input_tokens', 'output_tokens'), '$.usage')
    for field, value in d.items():
        if type(value) is not int or value < 0:
            raise _ResponseError('$.usage.' + field, 'nonnegative nonboolean integer', value)
    return dict(d)


_VALUE_TYPES = {str: 'string', int: 'integer', float: 'number', bool: 'boolean',
                dict: 'object', list: 'array', type(None): 'null'}


def _accounting_value(value):
    """Preserve numeric telemetry; raw invalid strings/containers stay private.

    Cache/log metadata keeps only fixed type tags and a redaction marker for
    invalid untrusted strings/containers, never their contents or field names.
    Presence separately distinguishes missing fields from reported JSON null.
    """
    if type(value) in (int, float, bool, type(None)):
        secret = os.environ.get('FASTINO_API_KEY')
        if ((type(value) is not float or math.isfinite(value))
                and (not secret or secret not in str(value))):
            return value
    return dict(actual_type=_VALUE_TYPES.get(type(value), 'unknown'), actual='[REDACTED]')


def _accounting_values(usage, total, presence, usage_type, extra_fields):
    exact(usage, ('input_tokens', 'output_tokens'))
    exact(presence, ('usage', 'input_tokens', 'output_tokens', 'token_usage'))
    if (any(type(v) is not bool for v in presence.values())
            or type(extra_fields) is not bool
            or usage_type not in ('missing', *_VALUE_TYPES.values(), 'unknown')):
        raise ContractError('Invalid accounting metadata shape')
    if (presence['usage'] != (usage_type != 'missing')
            or (usage_type != 'object' and (extra_fields or presence['input_tokens'] or presence['output_tokens']))):
        raise ContractError('Inconsistent accounting presence')
    for field, value in (*usage.items(), ('token_usage', total)):
        if not presence[field] and value is not None:
            raise ContractError('Absent accounting fields require null')
        if type(value) in (int, float, bool, type(None)):
            if type(value) is float and not math.isfinite(value):
                raise ContractError('Nonfinite accounting metadata')
            if presence[field] and _accounting_value(value) != value:
                raise ContractError('Sensitive accounting metadata')
        else:
            exact(value, ('actual_type', 'actual'))
            if value['actual_type'] not in (*_VALUE_TYPES.values(), 'unknown') or value['actual'] != '[REDACTED]':
                raise ContractError('Invalid redacted accounting value')
    valid_count = lambda value: type(value) is int and value >= 0
    counts_valid = (presence['input_tokens'] and presence['output_tokens']
                    and all(valid_count(value) for value in usage.values()))
    derived = sum(usage.values()) if counts_valid else None
    if not presence['usage']:warning = 'missing_usage'
    elif usage_type != 'object':warning = 'malformed_usage'
    elif extra_fields:warning = 'unknown_usage_fields'
    elif not presence['input_tokens'] or not presence['output_tokens']:warning = 'missing_usage_fields'
    elif not counts_valid:warning = 'invalid_usage_counts'
    elif not presence['token_usage']:warning = 'missing_token_usage'
    elif not valid_count(total):warning = 'invalid_token_usage'
    elif total != derived:warning = 'inconsistent_token_usage'
    else:warning = None
    return dict(usage=usage, token_usage=total, usage_presence=presence,
                usage_type=usage_type, usage_extra_fields=extra_fields,
                derived_token_usage=derived, decision_valid=True,
                usage_valid=warning is None, usage_warning=warning,
                cost_verified=False, cost_usd=None)


def _accounting(response):
    reported = response.get('usage')
    usage_type = _VALUE_TYPES.get(type(reported), 'unknown') if 'usage' in response else 'missing'
    presence = dict(usage='usage' in response, input_tokens=False,
                    output_tokens=False, token_usage='token_usage' in response)
    usage = dict(input_tokens=None, output_tokens=None)
    if type(reported) is dict:
        for field in usage:
            presence[field] = field in reported
            if presence[field]:usage[field] = _accounting_value(reported[field])
    extra_fields = type(reported) is dict and bool(set(reported) - set(usage))
    total = _accounting_value(response['token_usage']) if presence['token_usage'] else None
    return _accounting_values(usage, total, presence, usage_type, extra_fields)


def _response(d):
    _response_exact(d, ('model', 'answers'), '$', optional=('usage', 'token_usage'))
    if type(d['model']) is not str or d['model'] not in RESPONSE_MODELS:
        raise _ResponseError('$.model', 'exact engine allowlist: glide, glide_v2', d['model'])
    _response_exact(d['answers'], CHOICES, '$.answers')
    choices, confidence = {}, {}
    for name, options in CHOICES.items():
        answer = d['answers'][name]
        path = '$.answers.' + name
        _response_exact(answer, ('type', 'choice', 'confidence', 'probabilities'), path)
        if answer['type'] != 'choice':
            raise _ResponseError(path + '.type', 'exact string: choice', answer['type'])
        if type(answer['choice']) is not str or answer['choice'] not in options:
            raise _ResponseError(path + '.choice', 'allowlisted choice for this question', answer['choice'])
        _probability(answer['confidence'], path + '.confidence')
        probabilities = answer['probabilities']
        _response_exact(probabilities, options, path + '.probabilities')
        for option, value in probabilities.items():
            _probability(value, path + '.probabilities.' + option)
        if not math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-5):
            raise _ResponseError(path + '.probabilities', 'probabilities sum to 1 within 1e-5', probabilities)
        ordered = sorted(probabilities.values(), reverse=True)
        if not math.isclose(probabilities[answer['choice']], ordered[0], abs_tol=1e-5):
            raise _ResponseError(path + '.choice', 'choice has maximum probability within 1e-5', answer['choice'])
        if not math.isclose(answer['confidence'], ordered[0] - ordered[1], abs_tol=1e-5):
            raise _ResponseError(path + '.confidence', 'top two probability margin within 1e-5', answer['confidence'])
        choices[name] = answer['choice']
        confidence[name] = answer['confidence']
    # Accounting is telemetry, not permission to execute or decision validity.
    return Decision.parse(dict(choices, confidence=confidence)), _accounting(d)['usage']


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward the Authorization header to a redirected location.
        return None


def _transport(request, timeout):
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, response.read(MAX_BODY + 1), dict(response.headers)
    except urllib.error.HTTPError as error:
        status, headers = error.code, dict(error.headers or {})
        error.close()
        return status, b'', headers


def _retry_delay(headers, attempt):
    value = next((v for k, v in headers.items() if k.lower() == 'retry-after'), None)
    if value is None:
        return min(0.1 * 2 ** (attempt - 1), 1.0)
    try:
        delay = float(value)
    except (ValueError, TypeError):
        try:
            delay = email.utils.parsedate_to_datetime(value).timestamp() - time.time()
        except (ValueError, TypeError, OverflowError):
            return None
    # Refuse to retry if respecting the server delay would exceed our budget.
    return max(0.0, delay) if math.isfinite(delay) and delay <= 2 else None


class FastinoProvider:
    """Injected transport(request, timeout) -> (status, body bytes, headers)."""
    def __init__(self, timeout=10, max_attempts=2, transport=None):
        if (type(timeout) not in (int, float) or not math.isfinite(timeout)
                or not 0 < timeout <= 30 or type(max_attempts) is not int
                or not 1 <= max_attempts <= 2):
            raise ContractError('Provider budgets must be bounded')
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.transport = transport or _transport

    def recommend(self, task, authorized=False):
        if authorized is not True:
            raise ProviderError('not_authorized', rejection=True)
        # Dataclass construction is not a substitute for strict contract parsing.
        task = Task.parse(task.to_dict()) if isinstance(task, Task) else Task.parse(task)
        api_key = os.environ.get('FASTINO_API_KEY')
        if not api_key:
            raise ProviderError('no_key', rejection=True)
        if len(api_key) > 8192 or any(c.isspace() for c in api_key):
            raise ProviderError('invalid_key', rejection=True)
        state = task.to_dict()
        state.pop('worktree')
        questions = {}
        instructions = {
            'model': 'Select the least expensive model tier sufficient for correctness and independent QA.',
            'specialist': 'Select the architecture specialist responsible for this bounded task.',
            'execution': 'Select execution mode; parallel needs independent tasks, isolated worktrees and capacity.',
            'escalation': 'Select escalation conditionally from the current task and failure state. Use none for a clear authorized ready task with no failure. Do not invent a failure, retry unchanged evidence, or alter permissions.',
        }
        for name, options in CHOICES.items():
            questions[name] = dict(type='choice', instructions=instructions[name],
                                   criteria=(dict(ESCALATION_CRITERIA) if name == 'escalation' else
                                             {option: option.replace('_', ' ') for option in options}))
        body = _json_bytes(dict(model=REQUEST_MODEL, state=state, questions=questions))
        if len(body) > 16000:
            raise ProviderError('invalid_task', rejection=True)
        request = urllib.request.Request(ENDPOINT, data=body, method='POST', headers={
            'Authorization': 'Bearer ' + api_key,
            'Content-Type': 'application/json', 'Accept': 'application/json'})
        started = time.monotonic()
        for attempt in range(1, self.max_attempts + 1):
            transport_failed = False
            try:
                status, raw, headers = self.transport(request, self.timeout)
            except (TimeoutError, socket.timeout):
                reason, status, headers = 'timeout', None, {}
            except urllib.error.URLError:
                reason, status, headers = 'transport_error', None, {}
            except Exception:
                transport_failed = True
            else:
                if type(status) is not int or not isinstance(headers, dict):
                    raise ProviderError('transport_error', attempt) from None
                if status == 200:
                    diagnostic = None
                    response = None
                    try:
                        response = _decode(raw)
                        decision, usage = _response(response)
                    except _ResponseError as error:
                        diagnostic = error.diagnostic
                    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
                        diagnostic = _ResponseError('$', 'bounded unique-field finite JSON response', _MISSING).diagnostic
                    # Raise outside the exception handler so decoder exceptions
                    # retaining raw JSON are not attached as exception context.
                    if diagnostic is not None:
                        del raw, response
                        raise ProviderError('invalid_schema', attempt, True, status,
                                            diagnostic=diagnostic, request_id=_request_id(headers))
                    return decision, dict(source='glide', provider='fastino', model=response['model'],
                        attempts=attempt, **_accounting(response),
                        latency_ms=round((time.monotonic() - started) * 1000, 3),
                        response_sha256=hashlib.sha256(raw).hexdigest(), schema_version=PROVIDER_SCHEMA)
                if status not in (425, 429, 503):
                    raise ProviderError('authentication' if status in (401, 403) else 'http_error',
                                        attempt, True, status, request_id=_request_id(headers))
                reason = 'transient_http'
            if transport_failed:
                raise ProviderError('transport_error', attempt)
            if attempt == self.max_attempts:
                raise ProviderError(reason, attempt, False, status, request_id=_request_id(headers)) from None
            delay = _retry_delay(headers, attempt)
            if delay is None:
                raise ProviderError('retry_budget', attempt, False, status, request_id=_request_id(headers)) from None
            time.sleep(delay)


def _provenance(d):
    if not isinstance(d, dict) or set(d) - set(PROVENANCE_FIELDS):
        raise ContractError('Invalid cache provenance fields')
    result = {}
    if set(d) & set(ACCOUNTING_FIELDS):
        if set(ACCOUNTING_FIELDS) - set(d):
            raise ContractError('Incomplete accounting provenance')
        accounting = _accounting_values(d['usage'], d['token_usage'],
            d['usage_presence'], d['usage_type'], d['usage_extra_fields'])
        if _json_bytes(accounting) != _json_bytes({key:d[key] for key in ACCOUNTING_FIELDS}):
            raise ContractError('Inconsistent accounting provenance flags')
        result.update(accounting)
    for key, value in d.items():
        if key in ACCOUNTING_FIELDS:
            continue
        elif key == 'attempts':
            if type(value) is not int or value < 0:
                raise ContractError('Invalid provenance count')
            result[key] = value
        elif key == 'latency_ms':
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ContractError('Invalid provenance timing')
            result[key] = value
        else:
            result[key] = safe_text(value, 160)
    return result


def _timestamp(now):
    now = time.time() if now is None else now
    if type(now) not in (int, float) or not math.isfinite(now) or now < 0:
        raise ContractError('Invalid cache clock')
    return now


def _private_read(path, maximum):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.getuid():
            raise ContractError('Cache files must be private regular files')
        data = handle.read(maximum + 1)
        if len(data) > maximum:
            raise ContractError('Cache file exceeds budget')
        return data


class DecisionCache:
    """Directory of atomic signed records; get returns (Decision, provenance)."""
    def __init__(self, path, ttl_seconds=86400):
        if (type(ttl_seconds) not in (int, float) or not math.isfinite(ttl_seconds)
                or not 0 < ttl_seconds <= 86400 * 30):
            raise ContractError('Cache TTL must be bounded')
        self.path = Path(path).absolute()
        if any(p.is_symlink() for p in (self.path, *self.path.parents)):
            raise ContractError('Cache path must not contain symlinks')
        self.path.mkdir(parents=True, exist_ok=True, mode=0o700)
        info = self.path.stat()
        if info.st_mode & 0o077 or info.st_uid != os.getuid():
            raise ContractError('Cache directory must be private')
        self.ttl_seconds = ttl_seconds
        self.key_path = self.path / '.hmac-key'
        fd = os.open(self.path / '.key-lock', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'wb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not self.key_path.exists():
                self._atomic(self.key_path, os.urandom(32))
            self._key = _private_read(self.key_path, 32)
            if len(self._key) != 32:
                raise ContractError('Invalid private cache signing key')

    def _atomic(self, path, data):
        fd, temporary = tempfile.mkstemp(prefix='.write-', dir=self.path)
        try:
            with os.fdopen(fd, 'wb') as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _record_path(self, key):
        if not isinstance(key, str) or not re.fullmatch('[0-9a-f]{64}', key):
            raise ContractError('Cache requires a context SHA256 fingerprint')
        return self.path / (key + '.json')

    def put(self, key, decision, provenance, now=None):
        destination = self._record_path(key)
        decision = Decision.parse(decision.to_dict()) if isinstance(decision, Decision) else Decision.parse(decision)
        provenance = _provenance(provenance)
        now = _timestamp(now)
        record = dict(cache_version=CACHE_VERSION, contract_version=SCHEMA_VERSION,
                      provider_schema=PROVIDER_SCHEMA, context_key=key,
                      created_at=now, expires_at=now + self.ttl_seconds,
                      decision=decision.to_dict(), provenance=provenance)
        signature = hmac.new(self._key, _json_bytes(record), hashlib.sha256).hexdigest()
        self._atomic(destination, _json_bytes(dict(record=record, signature=signature)))

    def get(self, key, now=None):
        destination = self._record_path(key)
        now = _timestamp(now)
        try:
            envelope = _decode(_private_read(destination, MAX_BODY))
            exact(envelope, ('record', 'signature'))
            record = envelope['record']
            signature = envelope['signature']
            if not isinstance(signature, str) or not hmac.compare_digest(
                    signature, hmac.new(self._key, _json_bytes(record), hashlib.sha256).hexdigest()):
                return None
            exact(record, ('cache_version', 'contract_version', 'provider_schema', 'context_key',
                           'created_at', 'expires_at', 'decision', 'provenance'))
            created, expiry = _timestamp(record['created_at']), _timestamp(record['expires_at'])
            if (record['cache_version'] != CACHE_VERSION or record['contract_version'] != SCHEMA_VERSION
                    or record['provider_schema'] != PROVIDER_SCHEMA or record['context_key'] != key
                    or not created <= now < expiry or expiry - created > self.ttl_seconds):
                return None
            return Decision.parse(record['decision']), _provenance(record['provenance'])
        except (OSError, ValueError, TypeError, UnicodeError, RecursionError):
            # A cache miss never acquires authority. Malformed/tampered records
            # remain unusable until an authorized writer atomically replaces them.
            return None
