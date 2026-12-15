"""Strict, dependency-free task-boundary routing contracts (overseer-owned)."""
from dataclasses import dataclass, field, asdict
import hashlib
import json
import math
import os
from pathlib import PurePosixPath
import re

TIERS = ('economical', 'standard', 'advanced')
RISKS = ('low', 'medium', 'high', 'critical')
SPECIALISTS = ('data', 'baselines', 'model', 'systems', 'qa', 'decision')
MODES = ('single', 'parallel', 'sequential')
ESCALATIONS = ('none', 'retry_new_evidence', 'upgrade_model', 'clarify', 'stop')
HAZARDS = ('temporal_leakage', 'label_availability', 'data_integrity', 'missingness',
           'provenance', 'final_holdout', 'loss_calibration', 'gradient_path',
           'frozen_weights', 'gpu_lock', 'orphan_processes', 'credentials',
           'authorization', 'paid_service', 'portfolio_accounting', 'execution_assumptions')
SOURCES = ('glide', 'cache', 'fallback:no_key', 'fallback:live_disabled', 'fallback:api_error', 'manual')
SCHEMA_VERSION = '2'

class ContractError(ValueError):
    """Invalid data; messages never echo rejected payloads or secrets."""

class RouteBlocked(ValueError):
    """The required safe route cannot be fulfilled."""


def safe_text(value, limit=512):
    if not isinstance(value, str) or not value.strip() or len(value)>limit:
        raise ContractError('Expected bounded nonempty text')
    secret = os.environ.get('FASTINO_API_KEY')
    if (secret and secret in value) or re.search(r'(?i)(bearer\s+\S+|(?:api[_-]?key|password|secret)\s*[:=]\s*\S+)', value):
        raise ContractError('Sensitive metadata is not permitted')
    if re.search(r'[\x00-\x1f\x7f]', value):
        raise ContractError('Control bytes are not permitted')
    return value


def redact(value):
    """Redact diagnostics, not task content; never serialize provider bodies."""
    text = str(value)
    key = os.environ.get('FASTINO_API_KEY')
    if key:
        text = text.replace(key, '[REDACTED]')
    text = re.sub(r'(?i)bearer\s+\S+', 'Bearer [REDACTED]', text)
    return re.sub(r'(?i)((?:api[_-]?key|password|secret)\s*[:=]\s*)\S+', r'\1[REDACTED]', text)[:512]


def enum(value, choices):
    if not isinstance(value,str) or value not in choices:
        raise ContractError('Unknown enum value')
    return value


def exact(mapping, required, optional=()):
    if not isinstance(mapping, dict) or set(mapping)-set(required)-set(optional) or set(required)-set(mapping):
        raise ContractError('Missing or unknown fields')


def paths(values):
    if not isinstance(values,(list,tuple)) or len(values)>32:
        raise ContractError('Expected bounded path list')
    result=[]
    for p in values:
        safe_text(p,180)
        q=PurePosixPath(p)
        if q.is_absolute() or '..' in q.parts or p != q.as_posix() or not q.parts or any(c in p for c in '*?[]'):
            raise ContractError('Paths must be canonical project-relative paths')
        if q.parts[0] in ('.git','data','weights','runs','.venv','.venv-gpu','.venv-backbone') or q.name=='.env':
            raise ContractError('Protected artifact or secret path')
        result.append(p)
    if len(set(result))!=len(result):
        raise ContractError('Duplicate paths')
    return tuple(sorted(result))


def strings(values, limit=512, maximum=12):
    if not isinstance(values,(list,tuple)) or len(values)>maximum:
        raise ContractError('Expected bounded list')
    return tuple(safe_text(v,limit) for v in values)

@dataclass(frozen=True)
class Failure:
    attempts: int = 0
    evidence: tuple = ()
    new_evidence: bool = False
    ambiguous: bool = False

    @classmethod
    def parse(cls,d):
        exact(d,('attempts','evidence','new_evidence','ambiguous'))
        if type(d['attempts']) is not int or not 0<=d['attempts']<=20 or type(d['new_evidence']) is not bool or type(d['ambiguous']) is not bool:
            raise ContractError('Invalid failure state')
        return cls(d['attempts'],strings(d['evidence'],240,4),d['new_evidence'],d['ambiguous'])

@dataclass(frozen=True)
class Subtask:
    task_id: str
    owner: str
    files: tuple
    dependencies: tuple = ()
    gpu: bool = False

    @classmethod
    def parse(cls,d):
        exact(d,('task_id','owner','files','dependencies','gpu'))
        if type(d['gpu']) is not bool:raise ContractError('Invalid GPU resource flag')
        return cls(safe_text(d['task_id'],80),enum(d['owner'],SPECIALISTS),paths(d['files']),strings(d['dependencies'],80),d['gpu'])

@dataclass(frozen=True)
class Operation:
    """A fixed capability request, never commands, code or caller-granted tools."""
    type: str
    hostname: str

    @classmethod
    def parse(cls, value):
        exact(value, ('type', 'hostname'))
        if value['type'] != 'inspect_dns':
            raise ContractError('Only inspect_dns has a diagnostic implementation')
        host = safe_text(value['hostname'], 253)
        labels = host.split('.')
        if (len(labels) < 2 or any(not re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?', label) for label in labels)
                or re.fullmatch(r'[0-9.]+', host)):
            raise ContractError('DNS resource must be a canonical hostname, not a path, address or code')
        return cls('inspect_dns', host.lower())

@dataclass(frozen=True)
class Task:
    task_id: str
    task_type: str
    objective: str
    acceptance: tuple
    components: tuple
    owner: str
    worktree: str
    risk: str
    hazards: tuple
    complexity: str
    testability: str
    dependencies: tuple = ()
    subtasks: tuple = ()
    gpu: bool = False
    review_of: str | None = None
    failure: Failure = field(default_factory=Failure)
    operation: Operation | None = None

    @classmethod
    def parse(cls,d):
        required=('task_id','task_type','objective','acceptance','components','owner','worktree',
                  'risk','hazards','complexity','testability')
        optional=('dependencies','subtasks','gpu','review_of','failure','operation')
        exact(d,required,optional)
        task_id=safe_text(d['task_id'],80)
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}',task_id):raise ContractError('Invalid task ID')
        gpu=d.get('gpu',False)
        if type(gpu) is not bool:raise ContractError('Invalid GPU resource flag')
        hazards=strings(d['hazards'],40)
        for h in hazards:enum(h,HAZARDS)
        if len(set(hazards))!=len(hazards):raise ContractError('Duplicate hazards')
        subs=d.get('subtasks',[])
        if not isinstance(subs,(list,tuple)) or len(subs)>4:raise ContractError('Invalid subtask list')
        acceptance=strings(d['acceptance'],240)
        if not acceptance:raise ContractError('Acceptance criteria required')
        review=d.get('review_of')
        if review is not None:safe_text(review,80)
        owner=enum(d['owner'],SPECIALISTS)
        if (owner=='qa') != (review is not None):raise ContractError('QA must be a separate linked task')
        t=cls(task_id,safe_text(d['task_type'],80),safe_text(d['objective'],1000),acceptance,
              paths(d['components']),owner,safe_text(d['worktree'],240),enum(d['risk'],RISKS),hazards,
              enum(d['complexity'],('simple','ordinary','complex','ambiguous')),
              enum(d['testability'],('mechanical','mixed','judgment')),
              strings(d.get('dependencies',[]),80),tuple(Subtask.parse(x) for x in subs),gpu,review,
              Failure.parse(d.get('failure',asdict(Failure()))),
              Operation.parse(d['operation']) if d.get('operation') is not None else None)
        if len(json.dumps(t.to_dict()))>7000:raise ContractError('Task metadata exceeds compact budget')
        return t

    def to_dict(self):
        value = asdict(self)
        if self.operation is None:
            value.pop('operation')
        return value

@dataclass(frozen=True)
class Decision:
    model: str
    specialist: str
    execution: str
    escalation: str
    reason: str | None = None
    confidence: dict | None = None

    @classmethod
    def parse(cls,d):
        exact(d,('model','specialist','execution','escalation'),('reason','confidence'))
        reason=d.get('reason')
        if reason is not None:reason=safe_text(reason,240)
        confidence=d.get('confidence')
        if confidence is not None:
            exact(confidence,('model','specialist','execution','escalation'))
            for v in confidence.values():
                if type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1:raise ContractError('Invalid provider confidence')
        return cls(enum(d['model'],TIERS),enum(d['specialist'],SPECIALISTS),enum(d['execution'],MODES),
                   enum(d['escalation'],ESCALATIONS),reason,confidence)

    def to_dict(self):return asdict(self)


def normalized_task(task, policy_version, model_map_version):
    """Exclude identity/location; include every material constraint/failure."""
    d=task.to_dict();d.pop('task_id');d.pop('worktree')
    d['policy_version']=policy_version;d['model_map_version']=model_map_version
    return d


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
