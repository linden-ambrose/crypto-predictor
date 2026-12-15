"""Local admission policy for development tasks, never market forecasts.

Provider, cached, manual and fallback decisions all pass through ``enforce``.
The caller supplies trusted, current overseer context under its reservation lock;
this module neither launches workers nor changes their permissions.
"""
import hashlib
import json
from pathlib import Path
import re

from .routing_contracts import (
    ContractError, Decision, HAZARDS, RISKS, RouteBlocked, SPECIALISTS, TIERS,
    Task, exact, paths, safe_text,
)


_EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max', 'ultra')
_HAZARD_RISK = {
    'temporal_leakage': 'high', 'label_availability': 'high',
    'data_integrity': 'high', 'missingness': 'medium', 'provenance': 'medium',
    'final_holdout': 'critical', 'loss_calibration': 'high',
    'gradient_path': 'high', 'frozen_weights': 'high', 'gpu_lock': 'high',
    'orphan_processes': 'high', 'credentials': 'critical',
    'authorization': 'critical', 'paid_service': 'high',
    'portfolio_accounting': 'high', 'execution_assumptions': 'high',
}
_SEMANTIC_HAZARDS = {
    'temporal_leakage': r'\b(leakage|causal(?:ity)?|look.?ahead|chronological|time.?split|temporal split)\b',
    'label_availability': r'\b(labels?|target endpoints?|matur(?:e|ed|ity)|availability timestamps?)\b',
    'data_integrity': r'\b(ingestion|data integrity|duplicate bars?|data pipeline|candle validation)\b',
    'missingness': r'\b(missingness|missing (?:bars?|values?|observations?)|validity masks?)\b',
    'provenance': r'\b(provenance|dataset hashes?|data versions?)\b',
    'final_holdout': r'\b(final holdout|final evaluation|untouched (?:test|holdout)|holdout access)\b',
    'loss_calibration': r'\b(loss(?:es)?|calibration|quantile|interval coverage)\b',
    'gradient_path': r'\b(gradients?|backprop(?:agation)?|backward pass|detach|no_grad)\b',
    'frozen_weights': r'\b(frozen (?:weights?|parameters?|backbone)|freeze|unfreeze)\b',
    'gpu_lock': r'\b(gpu lock|gpu_job|gpu launcher|gpu queue|cuda launch)\b',
    'orphan_processes': r'\b(orphan(?:ed)? processes|process cleanup|kill (?:a |the )?process)\b',
    'credentials': r'\b(credentials?|api[_ -]?keys?|passwords?|secrets?|bearer tokens?)\b',
    'authorization': r'\b(authorization|permissions?|sandbox|privilege|escalat(?:e|ed|ion) access)\b',
    'paid_service': r'\b(paid (?:service|request|api)|billable|billing|fastino|glide api)\b',
    'portfolio_accounting': r'\b(portfolio|accounting|positions?|pnl|cash balance|turnover)\b',
    'execution_assumptions': r'\b(backtest|fills?|slippage|execution (?:price|timing|assumptions)|trade timing)\b',
}
_COMPONENT_HAZARDS = (
    (r'(?:^|/)(?:routing_contracts|routing_policy|routing_provider|task_router)(?:\.py|\.json)$',
     ('authorization',)),
    (r'(?:^|/)AGENTS\.md$', ('authorization',)),
    (r'(?:^|/)(?:data|coinbase|real_features|features|learned_data|splits?|labels?)(?:[_.]|/|$)',
     ('temporal_leakage', 'label_availability', 'data_integrity')),
    (r'(?:^|/)(?:model|phi4_model|learned_model|loss(?:es)?|calibration)(?:[_.]|/|$)',
     ('gradient_path', 'loss_calibration')),
    (r'(?:^|/)(?:gpu_job|gpu_lock|systems)(?:[_.]|/|$)', ('gpu_lock',)),
    (r'(?:^|/)(?:backtest|portfolio|execution|decision)(?:[_.]|/|$)',
     ('portfolio_accounting', 'execution_assumptions')),
    (r'(?:^|/)(?:auth|credentials|permissions)(?:[_.]|/|$)',
     ('authorization', 'credentials')),
)


def _bounded_number(value, low, high, *, integer=False):
    allowed = (int,) if integer else (int, float)
    if type(value) not in allowed or not low <= value <= high:
        raise ContractError('Configuration number outside supported bounds')


def validate_config(config):
    """Validate every field, including unused tiers, without assuming availability."""
    exact(config, ('policy_version', 'model_map_version', 'max_workers',
                   'max_task_attempts', 'cache_ttl_seconds',
                   'provider_timeout_seconds', 'provider_max_attempts', 'tiers', 'models'),
          ('operation_capabilities',))
    for name in ('policy_version', 'model_map_version'):
        safe_text(config[name], 80)
    _bounded_number(config['max_workers'], 1, 4, integer=True)
    _bounded_number(config['max_task_attempts'], 1, 2, integer=True)
    _bounded_number(config['cache_ttl_seconds'], 1, 604800, integer=True)
    _bounded_number(config['provider_timeout_seconds'], 0.1, 30)
    _bounded_number(config['provider_max_attempts'], 1, 2, integer=True)
    models = config['models']
    if not isinstance(models, dict) or not 1 <= len(models) <= 64:
        raise ContractError('Expected bounded model inventory')
    for model, entry in models.items():
        safe_text(model, 100)
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', model):
            raise ContractError('Invalid model identifier')
        exact(entry, ('available', 'efforts', 'availability_source'))
        if type(entry['available']) is not bool:
            raise ContractError('Invalid model availability')
        safe_text(entry['availability_source'], 240)
        efforts = entry['efforts']
        if (not isinstance(efforts, list) or not efforts
                or any(not isinstance(e, str) or e not in _EFFORTS for e in efforts)
                or len(efforts) != len(set(efforts))):
            raise ContractError('Invalid model effort inventory')
    exact(config['tiers'], TIERS)
    for entry in config['tiers'].values():
        exact(entry, ('model', 'reasoning_effort'))
        if not isinstance(entry['model'], str) or entry['model'] not in models:
            raise ContractError('Tier model absent from configured inventory')
        if entry['reasoning_effort'] not in models[entry['model']]['efforts']:
            raise ContractError('Tier effort not supported by model')
    if 'operation_capabilities' in config:
        exact(config['operation_capabilities'], (), ('inspect_dns',))
        for capability in config['operation_capabilities'].values():
            exact(capability, ('sha256',))
            if not isinstance(capability['sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', capability['sha256']):
                raise ContractError('Invalid audited operation digest')
    return config


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractError('Duplicate configuration key')
        result[key] = value
    return result


def load_config(path):
    try:
        content = Path(path).read_text(encoding='utf-8')
        if len(content) > 65536:
            raise ContractError('Configuration exceeds size budget')
        config = json.loads(content, object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise ContractError('Cannot read valid router configuration') from None
    return validate_config(config)


def _task(task):
    # Re-parse even dataclasses: direct construction is not a validation boundary.
    data = task.to_dict() if isinstance(task, Task) else task
    if isinstance(data, dict):
        data = dict(data)
        if isinstance(data.get('subtasks'), tuple):
            data['subtasks'] = list(data['subtasks'])
    return Task.parse(data)


def operation_executor(task, config):
    """Fail closed unless the complete fixed operation and audited file match."""
    if (task.operation is None or task.operation.type != 'inspect_dns'
            or task.owner != 'systems' or task.components or task.gpu
            or task.subtasks or task.review_of is not None):
        raise RouteBlocked('Operation must be a standalone systems DNS inspection without writes')
    capability = config.get('operation_capabilities', {}).get('inspect_dns')
    if not capability:
        raise RouteBlocked('DNS operation has no configured audited capability')
    executor = Path(__file__).absolute().with_name('diagnostic_operations.py')
    if executor.is_symlink() or executor.resolve() != executor:
        raise RouteBlocked('Diagnostic executor must be the canonical audited file')
    try:
        source = executor.read_bytes()
        digest = hashlib.sha256(source).hexdigest()
    except OSError:
        raise RouteBlocked('Audited diagnostic executor unavailable') from None
    if digest != capability['sha256']:
        raise RouteBlocked('Diagnostic executor differs from its audited digest')
    try:
        return source.decode('utf-8')
    except UnicodeError:
        raise RouteBlocked('Invalid audited diagnostic encoding') from None


def _risk(task):
    hazards = set(task.hazards)
    text = ' '.join((task.task_type, task.objective, *task.acceptance)).lower()
    text = text.replace('-', ' ')
    # Fixed capabilities cannot execute prose; ordinary tasks retain conservative inference.
    if task.operation is None:
        for hazard, pattern in _SEMANTIC_HAZARDS.items():
            if re.search(pattern, text):
                hazards.add(hazard)
    for component in task.components:
        # A documentation filename does not imply it implements that subsystem.
        if Path(component).name.lower() == 'agents.md':
            hazards.add('authorization')
        if component.endswith(('.md', '.rst', '.txt')):
            continue
        for pattern, inferred in _COMPONENT_HAZARDS:
            if re.search(pattern, component.lower()):
                hazards.update(inferred)
    if task.gpu or any(s.gpu for s in task.subtasks):
        hazards.add('gpu_lock')
    level = max([RISKS.index(task.risk)] + [RISKS.index(_HAZARD_RISK[h]) for h in hazards])
    risk = RISKS[level]
    hard = (task.complexity in ('complex', 'ambiguous') or task.failure.ambiguous
            or task.failure.attempts > 0 or bool(task.failure.evidence)
            or any(_HAZARD_RISK[h] in ('high', 'critical') for h in hazards))
    floor = ('advanced' if risk == 'critical' or (risk == 'high' and hard)
             else 'standard' if risk in ('medium', 'high') else 'economical')
    # Execution capability is distinct from consequence risk and reviewer minimum.
    # Only genuinely low-risk simple mechanical work is economical.
    execution = 'economical' if risk == 'low' else 'standard'
    if task.complexity in ('complex', 'ambiguous') or task.failure.ambiguous:
        execution = 'advanced'
    elif task.complexity != 'simple' or task.testability != 'mechanical' or task.failure.attempts:
        execution = TIERS[max(TIERS.index(execution), TIERS.index('standard'))]
    return risk, tuple(h for h in HAZARDS if h in hazards), floor, execution


def fallback(task, *, attempt_limit=2):
    """Deterministic conservative recommendation; it still requires enforcement."""
    task = _task(task)
    _, _, qa_floor, tier = _risk(task)
    if task.owner == 'qa':
        tier = TIERS[max(TIERS.index(tier), TIERS.index(qa_floor))]
    escalation = ('stop' if task.failure.attempts >= attempt_limit else
                  'clarify' if task.failure.ambiguous else
                  'retry_new_evidence' if task.failure.attempts and task.failure.new_evidence
                  and task.failure.evidence else
                  'upgrade_model' if task.failure.attempts else
                  'clarify' if task.failure.evidence or task.failure.new_evidence else 'none')
    return Decision(tier, task.owner, 'sequential' if task.dependencies else 'single',
                    escalation, 'Deterministic local consequence and complexity policy')


def _resolved(value):
    if not isinstance(value, str) or not value or not Path(value).is_absolute():
        raise RouteBlocked('Context and worktree paths must be absolute')
    try:
        return Path(value).resolve()
    except (OSError, RuntimeError, ValueError):
        raise RouteBlocked('Cannot resolve routing path safely') from None


def _inside(path, directory):
    return path != directory and path.is_relative_to(directory)


def _overlap(left, right):
    return left == right or left.is_relative_to(right) or right.is_relative_to(left)


def _owned_files(components, worktree, root):
    """Compare logical project paths and forbid aliases or symlink escapes."""
    checked = paths(components)
    result = []
    for component in checked:
        relative = Path(component)
        if (relative.parts[0] in ('.git', '.worktrees', '.codex', '.agents', '.aws')
                or relative.parts[0].startswith('.venv')):
            raise RouteBlocked('Protected internal path cannot be assigned')
        if any(part.startswith('.env') or part == '.gpu.lock' for part in relative.parts):
            raise RouteBlocked('Protected runtime path cannot be assigned')
        for base in (root, worktree):
            target = base / relative
            try:
                resolved = target.resolve()
            except (OSError, RuntimeError, ValueError):
                raise RouteBlocked('Cannot resolve owned path safely') from None
            if not _inside(resolved, base) or resolved != target:
                raise RouteBlocked('Owned path aliases or escapes the assigned tree')
        result.append(relative)
    return result


def _context(context):
    if not isinstance(context, dict):
        raise RouteBlocked('Trusted overseer context is required')
    required = ('project_root', 'registered_worktrees', 'active_assignments', 'completed_tasks',
                'available_models', 'available_model_efforts', 'max_workers',
                'gpu_busy', 'gpu_launcher_approved')
    if any(k not in context for k in required):
        raise RouteBlocked('Incomplete trusted overseer context')
    for key in ('registered_worktrees', 'active_assignments', 'completed_tasks', 'available_models'):
        if not isinstance(context[key], (list, tuple)):
            raise RouteBlocked('Invalid overseer inventory')
    for key in ('completed_tasks', 'available_models'):
        if any(not isinstance(v, str) or not v for v in context[key]):
            raise RouteBlocked('Invalid overseer inventory entry')
    inventory = context['available_model_efforts']
    if not isinstance(inventory, dict):
        raise RouteBlocked('Actual model effort inventory is required')
    for model in context['available_models']:
        efforts = inventory.get(model)
        if (not isinstance(efforts, (list, tuple)) or not efforts
                or any(not isinstance(e, str) or e not in _EFFORTS for e in efforts)
                or len(efforts) != len(set(efforts))):
            raise RouteBlocked('Invalid actual model effort inventory')
    if (type(context['max_workers']) is not int or context['max_workers'] < 1
            or type(context['gpu_busy']) is not bool
            or type(context['gpu_launcher_approved']) is not bool):
        raise RouteBlocked('Invalid runtime resource limits')
    root = _resolved(context['project_root'])
    if not root.is_dir():
        raise RouteBlocked('Project root does not exist')
    parent = root / '.worktrees'
    if parent.resolve() != parent:
        raise RouteBlocked('Worktree registry directory must not be an alias')
    registered = set()
    for value in context['registered_worktrees']:
        worktree = _resolved(value)
        if (not _inside(worktree, parent) or str(worktree) != value
                or not worktree.is_dir()):
            raise RouteBlocked('Registered worktree is not isolated under project .worktrees')
        registered.add(worktree)
    return root, registered


def _select(tier, config, context, reasons):
    for candidate in TIERS[TIERS.index(tier):]:
        setting = config['tiers'][candidate]
        model = setting['model']
        if config['models'][model]['available'] and model in context['available_models']:
            if setting['reasoning_effort'] not in context['available_model_efforts'][model]:
                raise RouteBlocked('Configured effort unsupported by actual account inventory')
            if candidate != tier:
                reasons.append('Requested tier unavailable; explicit upgrade to ' + candidate)
            return candidate, setting
    raise RouteBlocked('Required model tier unavailable; downgrade is forbidden')


def enforce(task, decision, config, context):
    """Admit a recommendation using trusted resources and local policy.

    Returned fields describe a permitted handoff, not proof of a worker's actual
    model identity. The overseer must record invocation and runtime evidence.
    Non-QA tasks carry a QA floor only; their future QA task is routed separately.
    """
    try:
        return _enforce(task, decision, config, context)
    except ContractError:
        raise RouteBlocked('Invalid task, decision, ownership or router configuration') from None


def _enforce(task, decision, config, context):
    task = _task(task)
    decision = Decision.parse(decision.to_dict() if isinstance(decision, Decision) else decision)
    validate_config(config)
    if task.operation is not None:
        operation_executor(task, config)
    root, registered = _context(context)
    reasons = []
    intent = (task.task_type + ' ' + task.objective).lower().replace('-', ' ')
    if re.search(r'\b(?:place|submit|send|execute)\s+(?:real |live )+(?:orders?|trades?)\b', intent):
        raise RouteBlocked('Live order execution is outside this research project')
    if (not task.gpu and re.search(
            r'\b(?:run|launch|execute|start)\s+(?:(?:a|the|new|local|short|bounded)\s+)*'
            r'(?:gpu|cuda)\b', intent)):
        raise RouteBlocked('GPU launch must be explicitly declared and routed to systems')
    worktree = _resolved(task.worktree)
    if worktree not in registered or str(worktree) != task.worktree:
        raise RouteBlocked('Task requires its registered isolated worktree')
    owned = _owned_files(task.components, worktree, root)
    if task.task_id in task.dependencies or (task.review_of and task.review_of == task.task_id):
        raise RouteBlocked('Task cannot depend on or review itself')
    completed = set(context['completed_tasks'])
    if any(d not in completed for d in task.dependencies):
        raise RouteBlocked('Dependency incomplete; task must not start')
    limit = context.get('task_attempt_limit', config['max_task_attempts'])
    if type(limit) is not int or limit not in (config['max_task_attempts'], config['max_task_attempts'] + 1):
        raise RouteBlocked('Invalid trusted attempt allowance')
    if task.failure.attempts >= limit:
        raise RouteBlocked('Bounded task attempt budget exhausted')
    if (decision.escalation == 'retry_new_evidence'
            and not (task.failure.attempts > 0 and task.failure.new_evidence and task.failure.evidence)):
        raise RouteBlocked('Retry requires a prior failure and explicitly new failure evidence')
    if decision.escalation == 'upgrade_model' and not task.failure.attempts:
        raise RouteBlocked('Model upgrade requires a prior failed attempt')
    if decision.escalation == 'none' and (task.failure.attempts or task.failure.evidence
                                         or task.failure.new_evidence or task.failure.ambiguous):
        raise RouteBlocked('Unresolved failure requires an explicit failure action')
    if decision.escalation in ('stop', 'clarify'):
        raise RouteBlocked('Recommendation requires ' + decision.escalation + ' before starting')

    active = context['active_assignments']
    seen = set()
    active_gpu = 0
    other_count = 0
    for assignment in active:
        exact(assignment, ('task_id', 'owner', 'worktree', 'components', 'gpu'))
        if (not isinstance(assignment['task_id'], str) or not assignment['task_id']
                or assignment['task_id'] in seen or assignment['owner'] not in SPECIALISTS
                or type(assignment['gpu']) is not bool):
            raise RouteBlocked('Invalid active assignment registry')
        seen.add(assignment['task_id'])
        existing_tree = _resolved(assignment['worktree'])
        if existing_tree not in registered or str(existing_tree) != assignment['worktree']:
            raise RouteBlocked('Active assignment is not in a registered worktree')
        existing_files = _owned_files(assignment['components'], existing_tree, root)
        if assignment['task_id'] == task.task_id:
            if (assignment['owner'] != task.owner or existing_tree != worktree
                    or set(existing_files) != set(owned) or assignment['gpu'] != task.gpu):
                raise RouteBlocked('Existing task ownership or resources cannot change')
            continue
        other_count += 1
        active_gpu += int(assignment['gpu'])
        if existing_tree == worktree:
            raise RouteBlocked('Active workers require separate worktrees')
        if any(_overlap(a, b) for a in owned for b in existing_files):
            raise RouteBlocked('Write ownership overlaps an active task')
    capacity = min(4, config['max_workers'], context['max_workers'])
    if other_count + 1 > capacity:
        raise RouteBlocked('Active worker limit reached')

    if decision.specialist != task.owner:
        reasons.append('Specialist recommendation overridden to preserve existing owner')
    risk, hazards, qa_floor, exec_floor = _risk(task)
    if risk != task.risk:
        reasons.append('Locally inferred consequence hazards elevate risk to ' + risk)
    if set(hazards) != set(task.hazards):
        reasons.append('Local component and task semantics add consequence hazards')
    if task.owner == 'qa':
        exec_floor = TIERS[max(TIERS.index(exec_floor), TIERS.index(qa_floor))]
    tier = TIERS[max(TIERS.index(decision.model), TIERS.index(exec_floor))]
    if tier != decision.model:
        reasons.append('Local execution or QA floor requires ' + tier)
    tier, setting = _select(tier, config, context, reasons)
    # Even before QA is assigned, an unavailable required floor cannot be waived.
    _select(qa_floor, config, context, [])

    subtasks = task.subtasks
    ids = [s.task_id for s in subtasks]
    if len(set(ids)) != len(ids) or task.task_id in ids:
        raise RouteBlocked('Subtasks require unique independent identities')
    subfiles = []
    subgpu = 0
    for subtask in subtasks:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', subtask.task_id):
            raise RouteBlocked('Invalid subtask identity')
        files = _owned_files(subtask.files, worktree, root)
        if any(not any(f == p or f.is_relative_to(p) for p in owned) for f in files):
            raise RouteBlocked('Subtask writes fall outside assigned ownership')
        if subtask.gpu and subtask.owner != 'systems':
            raise RouteBlocked('Only the systems specialist may launch GPU work')
        if any(d not in completed for d in subtask.dependencies):
            raise RouteBlocked('Subtask dependency incomplete; do not start')
        subfiles.append(files)
        subgpu += int(subtask.gpu)

    gpu = task.gpu or subgpu > 0
    if gpu:
        if task.gpu and task.owner != 'systems':
            raise RouteBlocked('Only the systems specialist may launch GPU work')
        if not context['gpu_launcher_approved']:
            raise RouteBlocked('GPU requires approval of the existing shared-lock launcher')
        lock = root / '.gpu.lock'
        if lock.resolve() != lock:
            raise RouteBlocked('GPU lock must be the canonical shared project lock')
        if context['gpu_busy'] or active_gpu:
            raise RouteBlocked('A competing GPU task already owns the shared resource')

    execution = decision.execution
    if execution == 'parallel':
        overlap = any(_overlap(a, b) for i, group in enumerate(subfiles)
                      for other in subfiles[i + 1:] for a in group for b in other)
        dependent = any(s.dependencies for s in subtasks) or bool(task.dependencies)
        if (len(subtasks) < 2 or overlap or dependent or subgpu > 1
                or other_count + len(subtasks) > capacity):
            execution = 'sequential' if subtasks or task.dependencies else 'single'
            reasons.append('Parallel recommendation lacks independent owned tasks or available resources')
    elif task.dependencies and execution == 'single':
        execution = 'sequential'
        reasons.append('Dependencies require explicit sequential execution')

    return {
        'task_id': task.task_id, 'task_type': task.task_type, 'risk': risk,
        'hazards': list(hazards), 'suggested_execution_tier': decision.model,
        'effective_execution_tier': tier,
        'suggested_qa_tier': decision.model if task.owner == 'qa' else None,
        'minimum_qa_tier': qa_floor,
        'effective_qa_tier': tier if task.owner == 'qa' else None,
        'model': setting['model'], 'reasoning_effort': setting['reasoning_effort'],
        'execution': execution, 'specialist': task.owner,
        'escalation': decision.escalation, 'override_reasons': reasons,
        'permissions': 'unchanged',
        'gpu_lock': str(root / '.gpu.lock') if gpu else None,
    }
