"""Overseer helper: agent handoffs and one audited, fixed DNS diagnostic.

Approved handoffs are consumed by the existing collaboration tool. Permission
and host approvals remain external enforcement; this module cannot grant them.
"""
import argparse
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import fcntl
import hashlib
import hmac
import ipaddress
import json
import os
import re
from pathlib import Path
import secrets
import subprocess
import sys
import time
import tomllib

from .routing_contracts import (ContractError, Decision, Failure, RouteBlocked,
    Task, TIERS, fingerprint, normalized_task, redact, safe_text)
from .routing_policy import enforce, fallback, load_config, operation_executor, validate_config
from .systems import project_root, gpu_lock_path

ACTIVE = ('prepared', 'invoked')
STATE_MAX_BYTES = 16 * 1024 * 1024


def _load(path, maximum=1048576, raw=None):
    def pairs(items):
        d={}
        for k,v in items:
            if k in d:raise ContractError('Duplicate JSON field')
            d[k]=v
        return d
    try:
        if raw is None:
            path=Path(path)
            if path.stat().st_size>maximum:raise ContractError('JSON input exceeds budget')
            with path.open('rb') as stream:
                if os.fstat(stream.fileno()).st_size>maximum:raise ContractError('JSON input exceeds budget')
                raw=stream.read(maximum+1)
        if len(raw)>maximum:raise ContractError('JSON input exceeds budget')
        return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _: (_ for _ in ()).throw(ContractError('Nonfinite JSON')))
    except (OSError,ValueError,UnicodeError) as e:
        if isinstance(e,ContractError):raise
        raise ContractError('Cannot load valid JSON') from None


def _write(path,data,maximum=None):
    path=Path(path)
    if path.is_symlink():raise RouteBlocked('State symlink is not permitted')
    temp=path.with_name(path.name+'.'+secrets.token_hex(8))
    fd=os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    try:
        with os.fdopen(fd,'w') as f:
            size=1  # Include the trailing newline in the on-disk byte budget.
            for chunk in json.JSONEncoder(sort_keys=True,allow_nan=False).iterencode(data):
                size+=len(chunk.encode('utf-8'))
                if maximum is not None and size>maximum:raise ContractError('JSON input exceeds budget')
                f.write(chunk)
            f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()


def _private_key(directory):
    p=directory/'ledger.key'
    if p.is_symlink():raise RouteBlocked('State key symlink is not permitted')
    try:
        fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as f:f.write(secrets.token_bytes(32))
    except FileExistsError:pass
    if p.stat().st_mode&0o077:raise RouteBlocked('State key must be private')
    key=p.read_bytes()
    if len(key)!=32:raise RouteBlocked('Invalid state key')
    return key


def _fresh_inventory_stamp(value):
    if not isinstance(value,str):raise RouteBlocked('Invalid inventory timestamp')
    stamp=datetime.fromisoformat(value.replace('Z','+00:00'))
    if stamp.tzinfo is None or stamp.utcoffset().total_seconds()!=0 or not 0<=time.time()-stamp.timestamp()<=86400:
        raise RouteBlocked('Inventory evidence stale or future dated')
    return stamp.timestamp()


def _inventory_pairs(models):
    if not isinstance(models,dict) or not models:raise RouteBlocked('Incomplete model inventory')
    for model,efforts in models.items():
        safe_text(model,180)
        if not isinstance(efforts,list) or not efforts or len(set(efforts))!=len(efforts):
            raise RouteBlocked('Incomplete model/effort inventory')
        if any(e not in ('none','minimal','low','medium','high','xhigh','max','ultra') for e in efforts):
            raise RouteBlocked('Invalid inventory reasoning effort')
    return models


def inventory_evidence(path=None,observed_path=None):
    """Capture supported pairs and provenance; neither source proves quota."""
    from .runtime_capabilities import client_version
    try:version=client_version()
    except ValueError as exc:raise RouteBlocked(str(exc)) from None
    p=Path(path) if path else Path.home()/'.codex/models_cache.json'
    try:
        raw=p.read_bytes();d=_load(p,raw=raw)
        _fresh_inventory_stamp(d['fetched_at'])
        if d['client_version']!=version:raise RouteBlocked('Account inventory client mismatch')
        if not isinstance(d['models'],list):raise RouteBlocked('Invalid model catalog')
        models={}
        for m in d['models']:
            if m.get('visibility')!='list':continue
            if m['slug'] in models:raise RouteBlocked('Duplicate inventory model')
            models[m['slug']]=[x['effort'] for x in m['supported_reasoning_levels']]
        _inventory_pairs(models)
        source='matching_client_cache';stamps=[d['fetched_at']];proofs=[]
    except (OSError,ContractError,RouteBlocked,KeyError,TypeError,ValueError,AttributeError):
        if path is not None:raise RouteBlocked('Account model inventory unavailable') from None
        p=Path(observed_path) if observed_path else project_root()/'runs/task-routing-bootstrap/current-model-inventory.json'
        try:
            raw=p.read_bytes();d=_load(p,raw=raw)
            if d['client_version']!=version:raise RouteBlocked('Runtime inventory client mismatch')
            if not isinstance(d['proofs'],list) or not d['proofs']:raise RouteBlocked('Incomplete runtime inventory')
            models={};stamps=[];proofs=[]
            for proof in d['proofs']:
                _fresh_inventory_stamp(proof['observed_at'])
                if proof['cli_version']!=version:raise RouteBlocked('Runtime proof client mismatch')
                obs=runtime_observation(proof['metadata_file'],proof['canonical_task'],proof['observed_at'])
                if (obs['runtime_client_version']!=version or obs['runtime_session_id']!=proof['session_id'] or
                    obs['actual_model']!=proof['model'] or obs['actual_reasoning_effort']!=proof['effort']):
                    raise RouteBlocked('Runtime inventory proof mismatch')
                models.setdefault(proof['model'],[])
                if proof['effort'] not in models[proof['model']]:models[proof['model']].append(proof['effort'])
                stamps.append(proof['observed_at']);proofs.append({**proof,'evidence_sha256':obs['runtime_evidence_sha256']})
            _inventory_pairs(models);source='partial_observed_pairs'
        except (OSError,ContractError,RouteBlocked,KeyError,TypeError,ValueError,AttributeError):
            raise RouteBlocked('Account model inventory unavailable; refresh observed evidence') from None
    return {'schema_version':1,'client_version':version,'captured_at_utc':datetime.fromtimestamp(time.time(),timezone.utc).isoformat(),
        'source':source,'source_path':str(p.resolve()),'source_sha256':hashlib.sha256(raw).hexdigest(),
        'source_timestamps':stamps,'models':models,'proofs':proofs,'quota':'unknown'}


def inventory(path=None,observed_path=None):
    return inventory_evidence(path,observed_path)['models']


def revision_snapshot(worktree,components):
    """Hash exact owned files/directories; edits invalidate affected approval."""
    root=Path(worktree).resolve();result={}
    for component in components:
        p=root/component
        if not p.resolve().is_relative_to(root) or p.is_symlink():raise RouteBlocked('Snapshot path escapes worktree')
        files=sorted(p.rglob('*')) if p.is_dir() else [p]
        for f in files:
            if f.is_symlink() or not f.resolve().is_relative_to(root):raise RouteBlocked('Snapshot symlink is not permitted')
            if f.is_file():result[str(f.relative_to(root))]=hashlib.sha256(f.read_bytes()).hexdigest()
            elif not f.exists():result[str(f.relative_to(root))]=None
    return result


def worktree_snapshot(worktree):
    """Track changed Git-visible output paths without reading ignored artifacts."""
    root=Path(worktree).resolve()
    names=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=root).decode().split('\0')
    result={}
    for name in names:
        if not name:continue
        p=root/name
        if p.is_symlink() or not p.resolve().is_relative_to(root):
            result[name]='symlink'
        elif p.is_file():result[name]=hashlib.sha256(p.read_bytes()).hexdigest()
        else:result[name]=None
    return result


def changed_files(before,after):
    return sorted(name for name in set(before)|set(after) if before.get(name)!=after.get(name))


def _agent_id(value,client=None):
    safe_text(value,180)
    if client=='claude_code':
        from .claude_runtime import parse_actor
        parse_actor(value);return value
    if not re.fullmatch(r'/root(?:/[a-z0-9_]+)*',value):raise ContractError('Expected canonical existing agent path')
    return value


def _task_name(task_id):
    return re.sub('[^a-z0-9_]','_',task_id.lower())[:60]+'_'+hashlib.sha256(task_id.encode()).hexdigest()[:8]


def runtime_observation(path,agent_id,observed_at=None):
    """Extract runtime identity only; never return prompts or raw event bodies."""
    _agent_id(agent_id)
    path=Path(path).resolve();base=(Path.home()/'.codex/sessions').resolve()
    if not path.is_relative_to(base):raise RouteBlocked('Observation must come from Codex session metadata')
    meta=None;turn=None;turn_stamp=None
    with path.open() as f:
        for line in f:
            if not any(marker in line[:200] for marker in ('\"type\": \"session_meta\"','\"type\":\"session_meta\"','\"type\": \"turn_context\"','\"type\":\"turn_context\"')):continue
            row=json.loads(line)
            if row.get('type')=='session_meta':meta=row['payload']
            elif row.get('type')=='turn_context' and (observed_at is None or row.get('timestamp')==observed_at):
                if observed_at is not None and turn is not None:raise RouteBlocked('Ambiguous runtime turn evidence')
                turn=row['payload'];turn_stamp=row.get('timestamp')
    if not meta or not turn:raise RouteBlocked('No runtime identity evidence')
    # Current runtime metadata uses agent_path; accept no prompt-derived identity.
    identity=meta.get('agent_path') or meta.get('agent',{}).get('path')
    if identity!=agent_id:raise RouteBlocked('Runtime agent identity does not match invocation')
    return {'actual_model':turn.get('model'),'actual_reasoning_effort':turn.get('effort',turn.get('reasoning_effort')),
            'runtime_client_version':meta.get('cli_version'),'runtime_session_id':meta.get('id'),'runtime_observed_at':turn_stamp,'runtime_evidence_path':str(path),
            'runtime_evidence_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def _operation_result(child):
    """Accept only the fixed child's bounded public result; never echo raw output."""
    invalid = {'ok': False, 'error': 'invalid_resolver_result', 'errno': None}
    if child.returncode != 0 or len(child.stdout) > 65536 or child.stderr:
        return invalid
    try:
        result = json.loads(child.stdout)
        if not isinstance(result, dict) or type(result.get('ok')) is not bool:
            return invalid
        if result['ok']:
            if set(result) != {'ok', 'addresses'}:
                return invalid
            addresses = result['addresses']
            if not isinstance(addresses, list) or len(addresses) > 128:
                return invalid
            if any(not isinstance(address, str) or len(address) > 64 for address in addresses):
                return invalid
            for address in addresses:
                ipaddress.ip_address(address)
        elif (set(result) != {'ok', 'error', 'errno'}
              or result['error'] not in ('dns_resolution_failed', 'resolver_os_error', 'resolver_result_limit')
              or (result['errno'] is not None and type(result['errno']) is not int)):
            return invalid
        return result
    except (ValueError, TypeError):
        return invalid


class Router:
    def __init__(self,root=None,config=None,state_dir=None,model_inventory=None,client=None,session_id=None,claude_config=None,home=None):
        self.root=project_root(root)
        if client=='auto':
            from .claude_runtime import detect_client
            client,session_id=detect_client()
        if client not in (None,'codex','claude_code'):raise RouteBlocked('Unknown client')
        if client=='claude_code':
            from .claude_runtime import bind_session
            session_id=bind_session(session_id)  # never unbound: explicit, else validated environment
        self.client=client;self.session_id=session_id;self.home=Path(home) if home else Path.home()
        self._claude_source=claude_config;self._claude_merged=None
        self.config=validate_config(config) if config is not None else load_config(self.root/'config/task_router.json')
        self.state_dir=Path(state_dir) if state_dir else self.root/'runs/task-router'
        if not self.state_dir.resolve().is_relative_to(self.root/'runs') or self.state_dir.is_symlink():
            raise RouteBlocked('Router state must stay in ignored project runs')
        self.state_dir.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.key=_private_key(self.state_dir)
        self.model_inventory=model_inventory  # trusted injection for offline tests only
        self.base_config=self.config
        if client=='claude_code':self.config=self._config_for('claude_code')

    def _config_for(self,client):
        """Legacy records (no client) evaluate against the base Codex config."""
        if client not in (None,'codex','claude_code'):raise RouteBlocked('Unknown record client')
        if client=='claude_code':
            if self._claude_merged is None:
                from .claude_runtime import load_overlay,merge_config
                overlay=self._claude_source if self._claude_source is not None else load_overlay(self.root/'config/task_router_claude.json')
                self._claude_merged=merge_config(self.base_config,overlay)
            return self._claude_merged
        return self.config if self.client in (None,'codex') else self.base_config

    def _client_fields(self):
        return {} if self.client is None else {'client':self.client}

    def _same_client(self,record):
        return (record.get('client') or 'codex')==(self.client or 'codex')

    def _mac(self,payload):return hmac.new(self.key,json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),hashlib.sha256).hexdigest()

    @contextmanager
    def _transaction(self):
        path=self.state_dir/'reservations.lock'
        if path.is_symlink():raise RouteBlocked('Reservation lock symlink is not permitted')
        with path.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            self._hold_cache=None  # re-read the signed hold list in every transaction
            state_path=self.state_dir/'state.json'
            if state_path.exists():
                envelope=_load(state_path,maximum=STATE_MAX_BYTES)
                if set(envelope)!= {'payload','hmac'} or not hmac.compare_digest(envelope['hmac'],self._mac(envelope['payload'])):
                    raise RouteBlocked('Router state integrity failed')
                state=envelope['payload']
            else:state={'version':1,'tasks':{}}
            yield state
            _write(state_path,{'payload':state,'hmac':self._mac(state)},maximum=STATE_MAX_BYTES)

    def _held_ids(self):
        """Signed hold list outside config; missing/invalid fails closed and is never created here."""
        cached=getattr(self,'_hold_cache',None)
        if cached is not None:return cached
        path=self.state_dir/'holds.json'
        try:
            if path.is_symlink() or not path.is_file():raise RouteBlocked('missing')
            envelope=_load(path,maximum=65536)
            if (not isinstance(envelope,dict) or set(envelope)!={'payload','hmac'} or not isinstance(envelope['hmac'],str)
                    or not hmac.compare_digest(envelope['hmac'],self._mac(envelope['payload']))):raise RouteBlocked('unsigned')
            payload=envelope['payload']
            if (not isinstance(payload,dict) or set(payload)!={'version','holds'} or type(payload['version']) is not int
                    or payload['version']!=1 or not isinstance(payload['holds'],list)):raise RouteBlocked('schema')
            ids=[]
            for hold in payload['holds']:
                if not isinstance(hold,dict) or set(hold)!={'task_id','reason'}:raise RouteBlocked('schema')
                ids.append(safe_text(hold['task_id'],80));safe_text(hold['reason'],600)
            if len(set(ids))!=len(ids):raise RouteBlocked('duplicate')
        except (ContractError,RouteBlocked,OSError,TypeError,ValueError):
            raise RouteBlocked('Signed hold list missing or invalid; mutating router calls are blocked') from None
        self._hold_cache=frozenset(ids);return self._hold_cache

    def _hold_check(self,state,task_id,review_of=None):
        e=state['tasks'].get(task_id)
        ids={task_id,review_of,e['task'].get('review_of') if e else None}
        if ids&self._held_ids():raise RouteBlocked('Task or reviewed producer is on the signed hold list')

    def _event(self,kind,data):
        path=self.state_dir/'events.jsonl'
        if path.is_symlink():raise RouteBlocked('Ledger symlink is not permitted')
        record={'event':kind,'time':datetime.now(timezone.utc).isoformat(),**data}
        line={'payload':record,'hmac':self._mac(record)}
        with path.open('a') as f:f.write(json.dumps(line,sort_keys=True,allow_nan=False)+'\n')

    def claude_inventory_evidence(self,observed_path=None):
        """Partial observed (model, effort) pairs, each re-verified by the Claude validator."""
        from .claude_runtime import observe
        p=Path(observed_path) if observed_path else self.root/'runs/task-routing-bootstrap/claude-model-inventory.json'
        try:
            raw=p.read_bytes();d=_load(p,raw=raw)
            if not isinstance(d['proofs'],list) or not d['proofs']:raise RouteBlocked('Incomplete Claude inventory')
            models={};stamps=[];proofs=[];versions=set()
            for proof in d['proofs']:
                if set(proof)!={'cli_version','observed_at','canonical_task','session_id','model','effort'}:raise RouteBlocked('Invalid Claude proof')
                _fresh_inventory_stamp(proof['observed_at'])
                obs=observe(self.root,proof['canonical_task'],home=self.home)
                if (obs['runtime_client_version']!=proof['cli_version'] or obs['runtime_session_id']!=proof['session_id'] or
                    obs['actual_model']!=proof['model'] or obs['actual_reasoning_effort']!=proof['effort'] or proof['effort'] is None):
                    raise RouteBlocked('Claude inventory proof mismatch')
                versions.add(proof['cli_version'])
                models.setdefault(proof['model'],[])
                if proof['effort'] not in models[proof['model']]:models[proof['model']].append(proof['effort'])
                stamps.append(proof['observed_at'])
                proofs.append({**proof,'metadata_file':obs['runtime_evidence_path'],'evidence_sha256':obs['runtime_evidence_sha256']})
            if len(versions)!=1:raise RouteBlocked('Ambiguous Claude client version in proofs')
            _inventory_pairs(models)
        except (OSError,ContractError,RouteBlocked,KeyError,TypeError,ValueError,AttributeError):
            raise RouteBlocked('Claude model inventory unavailable; refresh observed evidence') from None
        return {'schema_version':1,'client':'claude_code','client_version':versions.pop(),
            'captured_at_utc':datetime.fromtimestamp(time.time(),timezone.utc).isoformat(),
            'source':'partial_observed_pairs','source_path':str(p.resolve()),'source_sha256':hashlib.sha256(raw).hexdigest(),
            'source_timestamps':stamps,'models':models,'proofs':proofs,'quota':'unknown'}

    def _task_inventory_claude(self,task_id):
        path=self.state_dir/('claude-inventory-'+hashlib.sha256(task_id.encode()).hexdigest()+'.json')
        try:
            if path.is_symlink():raise RouteBlocked('Inventory snapshot symlink is not permitted')
            if path.exists():
                envelope=_load(path)
                if set(envelope)!={'payload','hmac'} or not hmac.compare_digest(envelope['hmac'],self._mac(envelope['payload'])):
                    raise RouteBlocked('Inventory snapshot integrity failed')
                data=envelope['payload']
            else:
                data={'task_id':task_id,**self.claude_inventory_evidence()}
                _write(path,{'payload':data,'hmac':self._mac(data)})
            expected={'task_id','schema_version','client','client_version','captured_at_utc','source','source_path','source_sha256','source_timestamps','models','proofs','quota'}
            if (set(data)!=expected or data['task_id']!=task_id or data['client']!='claude_code'
                    or type(data['schema_version']) is not int or data['schema_version']!=1
                    or data['source']!='partial_observed_pairs' or data['quota']!='unknown'):
                raise RouteBlocked('Invalid Claude task inventory schema')
            captured=_fresh_inventory_stamp(data['captured_at_utc'])
            from .claude_runtime import observe
            for proof in data['proofs'] if isinstance(data['proofs'],list) else ():
                # Reuse re-checks the pinned client version/identity against current evidence.
                obs=observe(self.root,proof['canonical_task'],home=self.home)
                if (obs['runtime_client_version']!=data['client_version'] or obs['actual_model']!=proof['model']
                        or obs['actual_reasoning_effort']!=proof['effort'] or obs['runtime_session_id']!=proof['session_id']):
                    raise RouteBlocked('Task inventory client mismatch')
            if not isinstance(data['source_timestamps'],list) or not data['source_timestamps'] or not isinstance(data['proofs'],list) or not data['proofs']:
                raise RouteBlocked('Missing inventory proofs')
            pairs={};stamps=[]
            for proof in data['proofs']:
                if set(proof)!={'cli_version','observed_at','metadata_file','canonical_task','session_id','model','effort','evidence_sha256'}:
                    raise RouteBlocked('Invalid pinned runtime proof')
                _agent_id(proof['canonical_task'],'claude_code')
                if proof['cli_version']!=data['client_version'] or not proof['effort'] or not re.fullmatch('[0-9a-f]{64}',proof['evidence_sha256']):
                    raise RouteBlocked('Invalid pinned runtime provenance')
                if _fresh_inventory_stamp(proof['observed_at'])>captured:raise RouteBlocked('Inventory source newer than capture')
                pairs.setdefault(proof['model'],[])
                if proof['effort'] not in pairs[proof['model']]:pairs[proof['model']].append(proof['effort'])
                stamps.append(proof['observed_at'])
            if pairs!=data['models'] or stamps!=data['source_timestamps']:raise RouteBlocked('Incomplete pinned runtime pairs')
            return _inventory_pairs(data['models'])
        except (ContractError,KeyError,TypeError,ValueError,AttributeError) as exc:
            raise RouteBlocked('Invalid task inventory snapshot; refresh at a new boundary') from exc

    def _task_inventory(self,task_id):
        if self.model_inventory is not None:return self.model_inventory
        if self.client=='claude_code':return self._task_inventory_claude(task_id)
        from .runtime_capabilities import client_version
        path=self.state_dir/('inventory-'+hashlib.sha256(task_id.encode()).hexdigest()+'.json')
        try:
            if path.is_symlink():raise RouteBlocked('Inventory snapshot symlink is not permitted')
            if path.exists():
                envelope=_load(path)
                if set(envelope)!={'payload','hmac'} or not hmac.compare_digest(envelope['hmac'],self._mac(envelope['payload'])):
                    raise RouteBlocked('Inventory snapshot integrity failed')
                data=envelope['payload']
            else:
                data={'task_id':task_id,**inventory_evidence()}
                _write(path,{'payload':data,'hmac':self._mac(data)})
            expected={'task_id','schema_version','client_version','captured_at_utc','source','source_path','source_sha256','source_timestamps','models','proofs','quota'}
            if set(data)!=expected or data['task_id']!=task_id or type(data['schema_version']) is not int or data['schema_version']!=1:
                raise RouteBlocked('Invalid task inventory schema')
            if data['client_version']!=client_version():raise RouteBlocked('Task inventory client mismatch')
            if data['source'] not in ('matching_client_cache','partial_observed_pairs') or data['quota']!='unknown':
                raise RouteBlocked('Invalid inventory provenance')
            if not isinstance(data['source_path'],str) or not Path(data['source_path']).is_absolute() or not re.fullmatch('[0-9a-f]{64}',data['source_sha256']):
                raise RouteBlocked('Invalid inventory source')
            _fresh_inventory_stamp(data['captured_at_utc'])
            if not isinstance(data['source_timestamps'],list) or not data['source_timestamps']:raise RouteBlocked('Missing inventory source timestamps')
            captured=_fresh_inventory_stamp(data['captured_at_utc'])
            for stamp in data['source_timestamps']:
                if _fresh_inventory_stamp(stamp)>captured:raise RouteBlocked('Inventory source newer than capture')
            if not isinstance(data['proofs'],list):raise RouteBlocked('Missing inventory proofs')
            if data['source']=='matching_client_cache':
                if data['proofs'] or len(data['source_timestamps'])!=1:raise RouteBlocked('Invalid catalog provenance')
            else:
                pairs={};stamps=[]
                for proof in data['proofs']:
                    if set(proof)!={'cli_version','observed_at','metadata_file','canonical_task','session_id','model','effort','evidence_sha256'}:
                        raise RouteBlocked('Invalid pinned runtime proof')
                    _agent_id(proof['canonical_task'])
                    if proof['cli_version']!=data['client_version'] or not proof['session_id'] or not Path(proof['metadata_file']).is_absolute() or not re.fullmatch('[0-9a-f]{64}',proof['evidence_sha256']):
                        raise RouteBlocked('Invalid pinned runtime provenance')
                    pairs.setdefault(proof['model'],[])
                    if proof['effort'] not in pairs[proof['model']]:pairs[proof['model']].append(proof['effort'])
                    stamps.append(proof['observed_at'])
                if pairs!=data['models'] or stamps!=data['source_timestamps']:raise RouteBlocked('Incomplete pinned runtime pairs')
            return _inventory_pairs(data['models'])
        except (ContractError,KeyError,TypeError,ValueError,AttributeError) as exc:
            raise RouteBlocked('Invalid task inventory snapshot; refresh at a new boundary') from exc

    @staticmethod
    def _attempt_binding(task):
        data=task.to_dict()
        data.pop('failure',None)
        return fingerprint(data)

    def _attempt_limit(self,state,task):
        """Only signed ledger grants supply additional trusted policy context."""
        entry=state['tasks'].get(task.task_id)
        grant=entry.get('attempt_extension') if entry else None
        base=self.config['max_task_attempts']
        if grant is None:return base
        required={'version','task_id','task_binding','config_digest','failure_count',
                  'failures_digest','prior_invocation','authorization_path','authorization_sha256',
                  'authorization','additional_attempts'}
        if isinstance(grant,dict) and 'client' in grant:required=required|{'client'}
        if not isinstance(grant,dict) or set(grant)!=required:
            raise RouteBlocked('Malformed attempt extension')
        failures=entry.get('failures',[])
        if (type(grant['version']) is not int or grant['version']!=1
                or type(grant['additional_attempts']) is not int or grant['additional_attempts']!=1
                or type(grant['failure_count']) is not int or grant['failure_count']!=base
                or grant['task_id']!=task.task_id
                or grant['task_binding']!=self._attempt_binding(task)
                or grant['config_digest']!=fingerprint(self._config_for(grant.get('client')))
                or len(failures)<base or len(failures)>base+1
                or grant['failures_digest']!=fingerprint(failures[:base])):
            raise RouteBlocked('Attempt extension no longer matches task, failures or policy')
        identity=grant['prior_invocation']
        if (not isinstance(identity,dict) or not identity.get('agent_id')
                or not identity.get('actual_model') or not identity.get('actual_reasoning_effort')
                or identity.get('actual_model')!=identity.get('requested_model')
                or identity.get('actual_reasoning_effort')!=identity.get('requested_reasoning_effort')):
            raise RouteBlocked('Attempt extension requires confirmed prior identity')
        path=Path(grant['authorization_path'])
        if not path.is_absolute() or path.is_symlink() or str(path.resolve())!=str(path):
            raise RouteBlocked('Invalid extension authorization path')
        with path.open('rb') as stream:raw=stream.read(10001)
        authorization=_load(path,10000,raw=raw)
        if (authorization!=grant['authorization']
                or hashlib.sha256(raw).hexdigest()!=grant['authorization_sha256']):
            raise RouteBlocked('Extension authorization changed')
        self._validate_attempt_authorization(authorization,grant)
        return base+1

    @staticmethod
    def _validate_attempt_authorization(authorization,grant):
        required={'version','task_id','task_binding','config_digest','failure_count',
                  'failures_digest','prior_invocation_digest','additional_attempts',
                  'explicit_consent','justification'}
        if not isinstance(authorization,dict) or set(authorization)!=required:
            raise RouteBlocked('Malformed bounded extension authorization')
        safe_text(authorization['justification'],1200)
        for field in ('version','task_id','task_binding','config_digest','failure_count',
                      'failures_digest','additional_attempts'):
            if type(authorization[field]) is not type(grant[field]) or authorization[field]!=grant[field]:
                raise RouteBlocked('Extension authorization binding mismatch')
        if (authorization['explicit_consent'] is not True
                or authorization['prior_invocation_digest']!=fingerprint(grant['prior_invocation'])):
            raise RouteBlocked('Explicit bounded consent and prior identity required')

    def grant_attempt_extension(self,task_id,authorization_path):
        """Record existing operator consent once; never authorize access or calls."""
        with self._transaction() as state:
            self._hold_check(state,task_id)
            entry=state['tasks'].get(task_id)
            if not entry or entry['status']!='failed' or 'attempt_extension' in entry:
                raise RouteBlocked('Extension requires an exhausted failed task without a prior grant')
            task=Task.parse(entry['task']);base=self.config['max_task_attempts']
            if len(entry.get('failures',[]))!=base or task.failure.attempts>base:
                raise RouteBlocked('Extension requires exactly the exhausted base failure history')
            path=Path(authorization_path).absolute()
            if path.is_symlink() or path.resolve()!=path:raise RouteBlocked('Authorization path must be canonical')
            with path.open('rb') as stream:raw=stream.read(10001)
            authorization=_load(path,10000,raw=raw)
            grant={'version':1,'task_id':task_id,'task_binding':self._attempt_binding(task),
                   'config_digest':fingerprint(self.config),'failure_count':base,**self._client_fields(),
                   'failures_digest':fingerprint(entry['failures']),
                   'prior_invocation':entry.get('invocation'),'additional_attempts':1,
                   'authorization_path':str(path),'authorization_sha256':hashlib.sha256(raw).hexdigest(),
                   'authorization':authorization}
            self._validate_attempt_authorization(authorization,grant)
            entry['attempt_extension']=grant
            self._attempt_limit(state,task)
            self._event('attempt_extension',{'task_id':task_id,'grant':grant})
            return grant

    def _context(self,state,task):
        text=subprocess.check_output(['git','worktree','list','--porcelain'],cwd=self.root,text=True)
        registered=[line[9:] for line in text.splitlines() if line.startswith('worktree ') and Path(line[9:]).resolve().is_relative_to(self.root/'.worktrees')]
        limit=4
        p=self.root/'.codex/config.toml'
        if p.exists():
            c=tomllib.loads(p.read_text()).get('agents',{})
            limit=min(limit,c.get('max_concurrent_threads_per_session',c.get('max_threads',4)))
            if c.get('enabled') is False:raise RouteBlocked('Existing subagents are disabled')
        available=self._task_inventory(task.task_id)
        assignments=[];completed=[]
        for tid,e in state['tasks'].items():
            if e['status'] in ACTIVE:
                t=e['task'];assignments.append({k:t[k] for k in ('task_id','owner','worktree','components','gpu')})
            if e['status']=='verified' and self._approved(e):completed.append(tid)
        if task.review_of:
            producer=state['tasks'].get(task.review_of)
            if not producer or producer['status']!='implemented':raise RouteBlocked('QA requires a completed implementation to review')
            completed.append(task.review_of)
        lock=gpu_lock_path(self.root)
        if lock.is_symlink():raise RouteBlocked('GPU lock must remain canonical')
        with lock.open('a') as fd:
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);busy=False;fcntl.flock(fd,fcntl.LOCK_UN)
            except BlockingIOError:busy=True
        return {'project_root':str(self.root),'registered_worktrees':registered,
                'active_assignments':assignments,'completed_tasks':completed,'available_models':list(available),
                'available_model_efforts':available,'max_workers':limit,'gpu_busy':busy,
                # Route preparation is not approval to launch a GPU job.
                'gpu_launcher_approved':False,'task_attempt_limit':self._attempt_limit(state,task)}

    def _approved(self,entry):
        try:
            # Held tasks, and QA of a held producer, never count as approved.
            if {entry['task']['task_id'],entry['task'].get('review_of')}&self._held_ids():return False
        except (RouteBlocked,KeyError,TypeError,AttributeError):return False
        try:self._attempt_limit({'tasks':{entry['task']['task_id']:entry}},Task.parse(entry['task']))
        except (RouteBlocked,ContractError,OSError,ValueError,TypeError,KeyError):return False
        approval=entry.get('approval')
        if not approval or approval['snapshot']!=revision_snapshot(entry['task']['worktree'],entry['task']['components']):return False
        if entry['task']['owner']=='qa':return True
        report=Path(approval['report_path'])
        cfg=self._config_for(approval.get('client'))
        return (approval['policy_config_digest']==fingerprint(cfg)
            and approval['policy_version']==cfg['policy_version']
            and approval['model_map_version']==cfg['model_map_version']
            and report.is_file() and not report.is_symlink()
            and hashlib.sha256(report.read_bytes()).hexdigest()==approval['report_sha256'])

    def _task(self,value,state):
        task=Task.parse(value.to_dict() if isinstance(value,Task) else value)
        if task.review_of:
            p=state['tasks'].get(task.review_of)
            if not p:raise RouteBlocked('Reviewed producer is unknown')
            if p['task']['owner']=='qa':raise RouteBlocked('QA cannot review a QA task')
            inherited=p['approved_route']
            from .routing_contracts import RISKS
            risk=RISKS[max(RISKS.index(task.risk),RISKS.index(inherited['risk']))]
            task=replace(task,risk=risk,hazards=tuple(sorted(set(task.hazards)|set(inherited['hazards']))))
        previous=state['tasks'].get(task.task_id)
        if previous and previous.get('failures'):
            failures=previous['failures']
            task=replace(task,failure=replace(task.failure,attempts=max(task.failure.attempts,len(failures))))
        return task

    def prepare(self,value,manual=None,authorize_live=False,smoke=False,live=False):
        with self._transaction() as state:
            return self._prepare(state,value,manual,authorize_live,smoke,live)

    def _prepare(self,state,value,manual,authorize_live,smoke,live,rebind=False):
        from .routing_provider import FastinoProvider,ProviderError,DecisionCache
        started=time.monotonic()
        task=self._task(value,state)
        self._hold_check(state,task.task_id,task.review_of)  # also blocks re-preparing a held id
        previous=state['tasks'].get(task.task_id)
        prior=previous.get('approved_route') if previous else None
        attempt_limit=self._attempt_limit(state,task)
        default=fallback(task,attempt_limit=attempt_limit)
        if task.failure.attempts and default.escalation=='upgrade_model':
            if not prior:raise RouteBlocked('Unknown prior tier cannot establish an upgrade; provide new evidence')
            minimum=TIERS.index(prior['effective_execution_tier'])+1
            if minimum>=len(TIERS):raise RouteBlocked('No higher tier available; clarify or provide new evidence')
            default=replace(default,model=TIERS[max(minimum,TIERS.index(default.model))])
        enforce(task,default,self.config,self._context(state,task))
        material=normalized_task(task,self.config['policy_version'],self.config['model_map_version'])
        if self.client=='claude_code':material['client']=self.client  # Codex keys stay legacy-identical
        if task.failure.attempts:material['prior_execution']={k:prior.get(k) for k in ('effective_execution_tier','model')} if prior else None
        if previous and previous.get('attempt_extension'):
            material['attempt_allowance_v1']={'limit':attempt_limit,'grant':fingerprint(previous['attempt_extension'])}
        key=fingerprint(material)
        cache=DecisionCache(self.state_dir/'cache',ttl_seconds=self.config['cache_ttl_seconds'])
        meta={'attempts':0};decision=None;source=None;rejection=None;provenance=None
        consent_reason=None
        if live and not authorize_live:
            authorize_live,consent_reason=self._glide_consent()
        if manual is not None:decision=Decision.parse(manual.to_dict() if isinstance(manual,Decision) else manual);source='manual'
        elif not smoke:
            cached=cache.get(key)
            if cached:decision,provenance=cached;source='cache'
        if decision is None:
            if not os.environ.get('FASTINO_API_KEY'):
                source='fallback:no_key';rejection='credential_unavailable';decision=default
            elif not authorize_live:
                source='fallback:live_disabled';rejection=consent_reason or 'live_not_authorized';decision=default
            else:
                provider=FastinoProvider(timeout=self.config['provider_timeout_seconds'],max_attempts=1 if smoke else self.config['provider_max_attempts'])
                try:
                    decision,meta=provider.recommend(task,authorized=True);source='glide'
                    # Eligible decisions are persisted only after local admission below.
                except ProviderError as e:
                    source='fallback:api_error';rejection=e.reason;meta={'attempts':e.attempts,'error_reason':e.reason};decision=default
        # Admission is checked under an exclusive state lock for every source.
        route=enforce(task,decision,self.config,self._context(state,task))
        if task.failure.attempts and decision.escalation=='upgrade_model':
            if not prior or TIERS.index(route['effective_execution_tier'])<=TIERS.index(prior['effective_execution_tier']) or route['model']==prior['model']:
                raise RouteBlocked('Upgrade requires a higher effective tier and different supported model')
        if source=='glide':cache.put(key,decision,meta)
        previous=state['tasks'].get(task.task_id)
        if previous and previous['status'] in ACTIVE and fingerprint(previous['task'])!=fingerprint(task.to_dict()):
            raise RouteBlocked('Material changes require completing the active assignment first')
        record={'task_id':task.task_id,'policy_version':self.config['policy_version'],
            'model_map_version':self.config['model_map_version'],'task_key':key,'source':source,**self._client_fields(),
            'provider_decisions':decision.to_dict(),'approved_route':route,'provider_metadata':meta,
            'rejection_reason':rejection,'cache_provenance':provenance,
            'actual_invocation':None,'actual_model':None,'actual_reasoning_effort':None,
            'routing_seconds':time.monotonic()-started,'confidence_kind':('provider_reported' if source in ('glide','cache') else 'unverified_manual') if decision.confidence is not None else None}
        group=bool(task.subtasks)
        brief={'task_id':task.task_id,'role':task.owner,
            'objective':task.objective,'worktree':task.worktree,'ownership':list(task.components),
            'interfaces':'Reuse existing APIs in owned components; exact symbols belong in objective/acceptance',
            'acceptance':list(task.acceptance),'hazards':route['hazards'],'prior_evidence':list(task.failure.evidence),
            'dependencies':list(task.dependencies),
            'route_summary':{k:route[k] for k in ('model','reasoning_effort','effective_execution_tier')},
            'current_status_pointer':'docs/STATUS.md (current milestone only)',
            'qa_fields':{'review_of':task.review_of,'report_paths':list(task.components) if task.owner=='qa' else [],'independent_review_required':True},
            # Project rules load automatically; this brief is the task specification.
            'instructions':['AGENTS.md','docs/ARCHITECTURE.md (on demand: owned-component sections for a concrete missing detail)',
                'docs/WORKFLOW.md'],
            'reading':'Targeted: follow links only for a concrete missing detail, conflict, dependency or required check; history is evidence, not instructions',
            'constraints':'Preserve point-in-time inputs, label maturation and untouched final holdout; Phi-4 choice unchanged. No live orders. Routing grants no installs, paid calls or access.',
            'result_format':['outcome: completed|blocked|failed','changes: paths and behavior',
                'verification: checks actually run and results/artifacts','remaining risks/blockers','integration if needed'],
            'permissions':'Existing sandbox/approval policy remains authoritative; GPU only systems via existing approved launcher.'}
        if task.review_of:
            producer=state['tasks'][task.review_of]
            brief['review_scope']={'review_of':task.review_of,'producer_worktree':producer['task']['worktree'],
                'readonly_components':producer['task']['components'],'frozen_snapshot':producer['snapshot']}
        record['handoff']=None if group or task.operation is not None else {'fork_turns':'none','model':route['model'],
            'reasoning_effort':route['reasoning_effort'],'task_name':_task_name(task.task_id),
            **self._client_fields(),'message':json.dumps(brief,separators=(',',':'))}
        if task.operation is not None:
            record['operation_execution']={'command':'execute-operation','task_id':task.task_id}
            record['operation_config_digest']=fingerprint(self.config)
        record['group_requires_separate_child_routes']=group
        if rebind:
            entry=state['tasks'][task.task_id]
            # Old record is preserved verbatim; failures, extension and baseline are untouched.
            entry.setdefault('superseded_routes',[]).append(entry['route_record'])
            entry['route_record']=record;entry['approved_route']=route
        elif not previous or previous['status'] not in ACTIVE:
            state['tasks'][task.task_id]={'task':task.to_dict(),'approved_route':route,'status':'planned' if group else 'prepared',
                 'route_record':record,'failures':previous.get('failures',[]) if previous else [],'invocation':None,'approval':None,
                 'baseline':worktree_snapshot(task.worktree),
                 **({'attempt_extension':previous['attempt_extension']} if previous and 'attempt_extension' in previous else {})}
        self._event('route',record)
        return record

    @staticmethod
    def _sync_invocation(entry):
        invocation=entry['invocation']
        entry['route_record'].update(actual_invocation=dict(invocation),actual_model=invocation['actual_model'],
            actual_reasoning_effort=invocation['actual_reasoning_effort'])

    def _glide_consent(self):
        """Verify the signed consent envelope with the ledger HMAC; never expose the key."""
        path=self.state_dir/'glide-consent.json'
        try:
            if path.is_symlink():return False,'consent_invalid'
            envelope=_load(path,maximum=20000)
            if set(envelope)!={'payload','hmac'} or not isinstance(envelope['hmac'],str) or not hmac.compare_digest(envelope['hmac'],self._mac(envelope['payload'])):
                return False,'consent_invalid'
            payload=envelope['payload']
            if not isinstance(payload,dict) or type(payload.get('schema_version')) is not int or payload['schema_version']!=1:return False,'consent_invalid'
            if payload.get('revoked') is not False:return False,'consent_revoked'
            if payload.get('authorized') is not True:return False,'consent_invalid'
            return True,None
        except (ContractError,RouteBlocked,OSError,TypeError,ValueError):return False,'consent_invalid'

    def rebind_client(self,task_id,live=False,reason='router client differs from the stored route client'):
        """Re-admit a prepared, never-invoked reservation under the current client."""
        safe_text(reason,300)
        with self._transaction() as state:
            self._hold_check(state,task_id)
            e=state['tasks'].get(task_id)
            if not e or e['status']!='prepared' or e.get('invocation') is not None:
                raise RouteBlocked('Rebind requires a prepared, never-invoked reservation')
            if Task.parse(e['task']).operation is not None:raise RouteBlocked('Fixed operations cannot be rebound')
            old=e['route_record']
            if self._same_client(old):raise RouteBlocked('Route already belongs to the current client')
            old_client=old.get('client') or 'codex';old_map=old['model_map_version']
            record=self._prepare(state,e['task'],None,False,False,live,rebind=True)
            self._event('client_rebind',{'task_id':task_id,'old_client':old_client,'new_client':self.client or 'codex',
                'old_model_map_version':old_map,'new_model_map_version':self.config['model_map_version'],'reason':reason})
            return record

    def _runtime(self,runtime_path,agent_id):
        if self.client=='claude_code':
            from .claude_runtime import observe,expected_path,parse_actor
            session,agent=parse_actor(agent_id)
            if self.session_id is None or session!=self.session_id:raise RouteBlocked('Actor session differs from the bound Claude session')
            if runtime_path is not None:
                sub,_=expected_path(self.root,session,agent,self.home)
                if Path(runtime_path).absolute()!=sub.absolute():raise RouteBlocked('Runtime path is not the one expected transcript')
            return observe(self.root,agent_id,home=self.home)
        obs=runtime_observation(runtime_path,agent_id)
        return {**self._client_fields(),**obs}

    def record_invocation(self,task_id,agent_id,runtime_path=None):
        _agent_id(agent_id,self.client)
        with self._transaction() as state:
            self._hold_check(state,task_id)
            e=state['tasks'][task_id]
            if Task.parse(e['task']).operation is not None:
                raise RouteBlocked('Fixed operations cannot be invoked as general agents')
            if any(tid!=task_id and entry['status'] in ACTIVE and entry.get('invocation',{}).get('agent_id')==agent_id for tid,entry in state['tasks'].items() if entry.get('invocation')):
                raise RouteBlocked('An existing worker already owns an active task')
            if e['status']!='prepared':raise RouteBlocked('Invocation requires a fresh prepared route')
            task=Task.parse(e['task']);fresh=enforce(task,Decision.parse(e['route_record']['provider_decisions']),self.config,self._context(state,task))
            if not self._same_client(e['route_record']):raise RouteBlocked('Route changed; prepare a new task boundary before invocation (client differs)')
            if fresh!=e['approved_route'] or e['route_record']['policy_version']!=self.config['policy_version'] or e['route_record']['model_map_version']!=self.config['model_map_version']:
                raise RouteBlocked('Route changed; prepare a new task boundary before invocation')
            evidence={**self._client_fields(),'agent_id':agent_id,'requested_model':e['approved_route']['model'],
                'requested_reasoning_effort':e['approved_route']['reasoning_effort'],'actual_model':None,'actual_reasoning_effort':None}
            if runtime_path or self.client=='claude_code':evidence.update(self._runtime(runtime_path,agent_id))
            if evidence['actual_model'] is not None and self._mismatch(evidence,evidence):
                raise RouteBlocked('Runtime model/effort differs from approved invocation')
            e['invocation']=evidence;self._sync_invocation(e);e['status']='invoked';self._event('invocation',{'task_id':task_id,**evidence});return evidence

    def _mismatch(self,obs,want):
        """Codex keeps exact equality; Claude unobserved effort stays unknown (it cannot satisfy a floor later)."""
        model=want.get('requested_model',want.get('actual_model'))
        effort=want.get('requested_reasoning_effort',want.get('actual_reasoning_effort'))
        if obs['actual_model']!=model:return True
        if self.client=='claude_code' and obs['actual_reasoning_effort'] is None:return False
        return obs['actual_reasoning_effort']!=effort

    def execute_operation(self, task_id):
        """Execute only the validated operation stored in the signed reservation."""
        with self._transaction() as state:
            self._hold_check(state, task_id)
            entry = state['tasks'][task_id]
            task = Task.parse(entry['task'])
            if task.operation is None or entry['status'] != 'prepared':
                raise RouteBlocked('Operation execution requires a fresh prepared operation')
            record = entry['route_record']
            fresh = enforce(task, Decision.parse(record['provider_decisions']),
                            self.config, self._context(state, task))
            if (fresh != entry['approved_route']
                    or record['policy_version'] != self.config['policy_version']
                    or record['model_map_version'] != self.config['model_map_version']
                    or record.get('operation_config_digest') != fingerprint(self.config)):
                raise RouteBlocked('Operation route changed; prepare a new task boundary')
            audited_source = operation_executor(task, self.config)
            executable = Path(sys.executable).absolute()
            # Execute the exact bytes just hashed, eliminating a child pathname race.
            # Isolated Python ignores startup hooks and PYTHON* variables. No secrets
            # are inherited; arguments are fixed apart from the validated hostname.
            try:
                child = subprocess.run(
                    [str(executable), '-I', '-S', '-c', audited_source, task.operation.hostname],
                    shell=False, cwd='/', env={}, capture_output=True, text=True, timeout=5)
                result = _operation_result(child)
            except subprocess.TimeoutExpired:
                result = {'ok': False, 'error': 'resolver_timeout', 'errno': None}
            except OSError as error:
                result = {'ok': False, 'error': 'resolver_launch_failed', 'errno': error.errno}
            entry['operation_result'] = result
            entry['status'] = 'operation_completed' if result['ok'] else 'failed'
            if not result['ok']:
                entry['failures'].append({'evidence': result['error'], 'time': time.time()})
            outcome = {'task_id': task_id, 'operation': task.operation.type,
                       'hostname': task.operation.hostname, 'result': result,
                       'status': entry['status'], 'independently_approved': False}
            self._event('operation_outcome', outcome)
            return outcome

    def observe(self,task_id,runtime_path):
        with self._transaction() as state:
            self._hold_check(state,task_id)
            e=state['tasks'][task_id]
            self._attempt_limit(state,Task.parse(e['task']))
            if not e['invocation']:raise RouteBlocked('No invocation to observe')
            if not self._same_client(e['route_record']):raise RouteBlocked('Observation client differs from route client')
            obs=self._runtime(runtime_path,e['invocation']['agent_id'])
            if self._mismatch(obs,e['invocation']):
                raise RouteBlocked('Observed runtime differs from approved invocation')
            e['invocation'].update(obs);self._sync_invocation(e);self._event('observation',{'task_id':task_id,**obs});return obs

    def finish(self,task_id,success,evidence=''):
        with self._transaction() as state:
            self._hold_check(state,task_id)
            e=state['tasks'][task_id]
            if Task.parse(e['task']).operation is not None:
                raise RouteBlocked('Fixed operations complete only through execute-operation')
            if e['status'] not in ACTIVE:raise RouteBlocked('No active assignment to complete')
            if success:self._attempt_limit(state,Task.parse(e['task']))
            changed=changed_files(e['baseline'],worktree_snapshot(e['task']['worktree']))
            unauthorized=[p for p in changed if not any(p==c or p.startswith(c+'/') for c in e['task']['components'])]
            if unauthorized and success:raise RouteBlocked('Output edits exceed exclusive file ownership')
            e['status']='implemented' if success else 'failed';e['snapshot']=revision_snapshot(e['task']['worktree'],e['task']['components'])
            if not success:e['failures'].append({'evidence':redact(evidence),'time':time.time()})
            self._event('outcome',{'task_id':task_id,'success':success,'evidence':redact(evidence),'independently_approved':False})
            return {'status':e['status'],'independently_approved':False}

    def record_review_exception(self,qa_id,justification):
        """Signed task-scoped bookkeeping only; never changes floor enforcement."""
        safe_text(justification,1200)
        with self._transaction() as state:
            self._hold_check(state,qa_id)
            q=state['tasks'][qa_id];task=Task.parse(q['task'])
            self._attempt_limit(state,task)
            if task.owner!='qa' or not task.review_of:raise RouteBlocked('Exception requires a linked QA task')
            p=state['tasks'][task.review_of]
            self._attempt_limit(state,Task.parse(p['task']))
            if p['status']!='implemented' or p['snapshot']!=revision_snapshot(p['task']['worktree'],p['task']['components']):
                raise RouteBlocked('Exception requires unchanged completed producer')
            note={'qa_task_id':qa_id,'producer_task_id':task.review_of,'producer_snapshot':p['snapshot'],
                'producer_identity':p['invocation'],'reviewer_identity':q['invocation'],
                'requested_review':q['approved_route'],'justification':justification,
                'recorded_at_utc':datetime.now(timezone.utc).isoformat(),'enforcement':'unchanged'}
            q['review_exception']=note;self._event('review_exception',note)
            return note

    def record_review(self,qa_id,passed,report):
        with self._transaction() as state:
            self._hold_check(state,qa_id)
            q=state['tasks'][qa_id];t=Task.parse(q['task'])
            if t.owner!='qa' or q['status'] not in ('invoked','implemented'):raise RouteBlocked('Review must be a separately invoked QA task')
            p=state['tasks'][t.review_of]
            self._attempt_limit(state,Task.parse(p['task']))
            if p['status']!='implemented':raise RouteBlocked('Producer is not ready for independent review')
            qi=q.get('invocation');pi=p.get('invocation')
            if not self._same_client(q['route_record']):raise RouteBlocked('Review route belongs to a different client')
            if not qi or not pi or qi['agent_id']==pi['agent_id']:raise RouteBlocked('Independent distinct invocation identities required')
            if qi['actual_model']!=q['approved_route']['model'] or qi['actual_reasoning_effort']!=q['approved_route']['reasoning_effort']:
                raise RouteBlocked('Reviewer runtime identity/floor has not been confirmed')
            reviewer_path=Path(t.worktree).resolve()/report
            if report not in t.components or reviewer_path.is_symlink() or not reviewer_path.is_file():raise RouteBlocked('Review report must be an owned QA artifact')
            if p['snapshot']!=revision_snapshot(p['task']['worktree'],p['task']['components']):raise RouteBlocked('Relevant edits invalidate this review; assign a new boundary')
            # Reapply the latest policy and inherited risk; no manual/cache QA downgrade.
            reviewed=self._task(t,state)
            fresh=enforce(reviewed,Decision.parse(q['route_record']['provider_decisions']),self.config,self._context(state,reviewed))
            if fresh!=q['approved_route'] or q['route_record']['policy_version']!=self.config['policy_version'] or q['route_record']['model_map_version']!=self.config['model_map_version']:
                raise RouteBlocked('Review route changed; a new QA boundary is required')
            changed=changed_files(q['baseline'],worktree_snapshot(t.worktree))
            if any(not any(name==c or name.startswith(c+'/') for c in t.components) for name in changed):
                raise RouteBlocked('QA output edits exceed exclusive report ownership')
            if passed:
                p['approval']={'reviewer_task':qa_id,'reviewer_agent':qi['agent_id'],'report_sha256':hashlib.sha256(reviewer_path.read_bytes()).hexdigest(),
                    'snapshot':p['snapshot'],'policy_version':self.config['policy_version'],'model_map_version':self.config['model_map_version'],
                    'policy_config_digest':fingerprint(self.config),**self._client_fields(),'report_path':str(reviewer_path)}
                p['status']='verified';q['status']='verified';q['approval']={'snapshot':revision_snapshot(t.worktree,t.components)}
            else:p['status']='failed';p['failures'].append({'evidence':'Independent QA rejected','time':time.time()});q['status']='failed'
            self._event('qa',{'task_id':t.review_of,'qa_task_id':qa_id,'passed':passed,'independently_approved':passed})
            return {'passed':passed,'independently_approved':passed}

    def status(self,task_id):
        with self._transaction() as state:
            e=state['tasks'][task_id]
            approved=e['status']=='verified' and self._approved(e)
            return {'task_id':task_id,'status':e['status'],'independently_approved':approved,
                    'approval_invalidated':e['status']=='verified' and not approved,'invocation':e['invocation']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root');p.add_argument('--config');p.add_argument('--state-dir');p.add_argument('--client',choices=('codex','claude_code','auto'),default='auto')
    subs=p.add_subparsers(dest='command',required=True)
    subs.add_parser('diagnostic')
    route=subs.add_parser('prepare');route.add_argument('--task',required=True);route.add_argument('--manual');route.add_argument('--live',action='store_true')
    rebind=subs.add_parser('rebind-client');rebind.add_argument('--task-id',required=True);rebind.add_argument('--live',action='store_true')
    smoke=subs.add_parser('live-smoke');smoke.add_argument('--task',required=True);smoke.add_argument('--authorize-paid-request',action='store_true')
    inv=subs.add_parser('invocation');inv.add_argument('--task-id',required=True);inv.add_argument('--agent-id',required=True);inv.add_argument('--runtime-path')
    operation=subs.add_parser('execute-operation');operation.add_argument('--task-id',required=True)
    obs=subs.add_parser('observe');obs.add_argument('--task-id',required=True);obs.add_argument('--runtime-path',required=True)
    done=subs.add_parser('finish');done.add_argument('--task-id',required=True);done.add_argument('--failed',action='store_true');done.add_argument('--evidence',default='')
    rev=subs.add_parser('review');rev.add_argument('--qa-id',required=True);rev.add_argument('--report',required=True);rev.add_argument('--failed',action='store_true')
    exception=subs.add_parser('review-exception');exception.add_argument('--qa-id',required=True);exception.add_argument('--justification',required=True)
    extension=subs.add_parser('grant-attempt-extension');extension.add_argument('--task-id',required=True);extension.add_argument('--authorization',required=True)
    status=subs.add_parser('status');status.add_argument('--task-id',required=True)
    a=p.parse_args()
    try:
        r=Router(a.root,load_config(a.config) if a.config else None,a.state_dir,client=a.client)
        if a.command=='diagnostic':result={'FASTINO_API_KEY_available':bool(os.environ.get('FASTINO_API_KEY')),'client':r.client,'available_models':list(inventory() if r.client!='claude_code' else r.claude_inventory_evidence()['models']),'max_workers':r.config['max_workers'],'live_verified':False,'automatic_spawn_interception':False}
        elif a.command in ('prepare','live-smoke'):
            if a.command=='live-smoke' and not a.authorize_paid_request:raise RouteBlocked('Explicit paid-request authorization required; zero requests sent')
            result=r.prepare(_load(a.task,10000),_load(a.manual) if getattr(a,'manual',None) else None,
                             authorize_live=a.command=='live-smoke',smoke=a.command=='live-smoke',live=bool(getattr(a,'live',False)))
        elif a.command=='rebind-client':result=r.rebind_client(a.task_id,live=a.live)
        elif a.command=='invocation':result=r.record_invocation(a.task_id,a.agent_id,a.runtime_path)
        elif a.command=='execute-operation':result=r.execute_operation(a.task_id)
        elif a.command=='observe':result=r.observe(a.task_id,a.runtime_path)
        elif a.command=='finish':result=r.finish(a.task_id,not a.failed,a.evidence)
        elif a.command=='grant-attempt-extension':result=r.grant_attempt_extension(a.task_id,a.authorization)
        elif a.command=='review-exception':result=r.record_review_exception(a.qa_id,a.justification)
        elif a.command=='review':result=r.record_review(a.qa_id,not a.failed,a.report)
        else:result=r.status(a.task_id)
        print(json.dumps(result,sort_keys=True,allow_nan=False))
    except (ContractError,RouteBlocked,OSError,KeyError,ValueError) as e:
        print(json.dumps({'blocked':True,'reason':redact(e)}));return 2
    return 0

if __name__=='__main__':raise SystemExit(main())
