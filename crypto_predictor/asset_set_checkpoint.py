"""Strict trainable-only checkpoints, exact metadata and complete resume state."""
import copy
import hashlib
import os
from pathlib import Path
import random
import tempfile
import numpy as np
import torch

_FORMAT='asset_set_position_free_v1'
_REQUIRED={'format','metadata','trainables','optimizer','rng','preprocessing','target_scales','progress','frozen_base_sha256'}


def frozen_base_fingerprint(model):
    """Full frozen parameter/buffer digest; custom adapters are outside backbone."""
    digest=hashlib.sha256()
    def add_tensor(name,tensor):
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape),str(tensor.dtype))).encode())
        flat=tensor.detach().reshape(-1)
        for start in range(0,flat.numel(),262144):
            chunk=flat[start:start+262144].to('cpu').contiguous().view(torch.uint8)
            digest.update(chunk.numpy().tobytes())
    for name,tensor in list(model.backbone.named_parameters())+list(model.backbone.named_buffers()):
        if tensor.requires_grad:
            raise ValueError('backbone contains trainable parameters')
        add_tensor(name,tensor)
        quant_state=getattr(tensor,'quant_state',None)
        if quant_state is not None:
            # NF4 storage alone does not identify the represented base weights.
            # Include nested scale/code tables and non-tensor quantization metadata.
            for key,value in sorted(quant_state.as_dict(packed=False).items()):
                if isinstance(value,torch.Tensor):
                    add_tensor(name+'.quant_state.'+key,value)
                else:
                    digest.update(repr((name,key,value)).encode())
    return digest.hexdigest()


def _trainables(model):
    result={}
    seen=set()
    for name,p in model.named_parameters(remove_duplicate=False):
        if p.requires_grad:
            if id(p) in seen:
                raise ValueError('aliased trainable parameter')
            seen.add(id(p))
            result[name]=p
    if not result:
        raise ValueError('no trainable state')
    return result


def _rng_state():
    result=dict(torch=torch.get_rng_state(),numpy=np.random.get_state(),python=random.getstate(),cuda=None)
    if torch.cuda.is_initialized():
        result['cuda']=torch.cuda.get_rng_state_all()
    return result


def _validate_components(model,preprocessing,target_scales,progress):
    if not isinstance(preprocessing,dict) or not preprocessing:
        raise ValueError('nonempty preprocessing metadata/state required')
    if not isinstance(target_scales,dict) or set(target_scales)!=set(model.registry.keys):
        raise ValueError('target scales required for every exact registry key')
    for scales in target_scales.values():
        value=torch.as_tensor(scales,dtype=torch.float32)
        if value.shape!=(len(model.config.horizons),) or not torch.isfinite(value).all() or (value<=0).any():
            raise ValueError('each asset requires positive finite per-horizon target scales')
    if not isinstance(progress,dict) or not progress or 'sampler' not in progress:
        raise ValueError('progress and explicit sampler state required')


def save_set_checkpoint(path,model,optimizer,*,preprocessing,target_scales,progress):
    _validate_components(model,preprocessing,target_scales,progress)
    trainables=_trainables(model)
    if any(not torch.isfinite(p).all() for p in trainables.values()):
        raise ValueError("nonfinite trainable state cannot be checkpointed")
    payload=dict(format=_FORMAT,metadata=copy.deepcopy(model.checkpoint_metadata()),
                 trainables={n:p.detach().cpu().clone() for n,p in trainables.items()},
                 optimizer=copy.deepcopy(optimizer.state_dict()),rng=_rng_state(),
                 preprocessing=copy.deepcopy(preprocessing),target_scales=copy.deepcopy(target_scales),
                 progress=copy.deepcopy(progress),frozen_base_sha256=frozen_base_fingerprint(model))
    destination=Path(path)
    destination.parent.mkdir(parents=True,exist_ok=True)
    # Hard-link publication is atomic and exclusive: existing checkpoints survive.
    fd,temporary=tempfile.mkstemp(prefix='.'+destination.name+'.',dir=destination.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            torch.save(payload,stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary,destination)
    finally:
        os.unlink(temporary)
    return payload


def _equal(a,b):
    if isinstance(a,torch.Tensor) or isinstance(b,torch.Tensor):
        return isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray) or isinstance(b,np.ndarray):
        return isinstance(a,np.ndarray) and isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(_equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)) and isinstance(b,type(a)):
        return len(a)==len(b) and all(_equal(x,y) for x,y in zip(a,b))
    return a==b


def load_set_checkpoint(path,model,optimizer,*,expected_preprocessing=None):
    # Trusted local research artifacts only: NumPy/Python RNG require pickle.
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if not isinstance(payload,dict) or set(payload)!=_REQUIRED or payload['format']!=_FORMAT:
        raise ValueError('incomplete or incompatible set checkpoint')
    if not _equal(payload['metadata'],model.checkpoint_metadata()):
        raise ValueError('registry/config/backbone provenance differs')
    _validate_components(model,payload['preprocessing'],payload['target_scales'],payload['progress'])
    if expected_preprocessing is not None and not _equal(payload['preprocessing'],expected_preprocessing):
        raise ValueError('preprocessing differs')
    if payload['frozen_base_sha256']!=frozen_base_fingerprint(model):
        raise ValueError('frozen backbone weights differ')
    wanted=_trainables(model)
    saved=payload['trainables']
    if not isinstance(saved,dict) or set(saved)!=set(wanted):
        raise ValueError('missing or additional trainable state')
    for name,p in wanted.items():
        value=saved[name]
        if not isinstance(value,torch.Tensor) or value.shape!=p.shape or value.dtype!=p.dtype or not torch.isfinite(value).all():
            raise ValueError('invalid trainable state: '+name)
    rng=payload['rng']
    if not isinstance(rng,dict) or set(rng)!={'torch','numpy','python','cuda'}:
        raise ValueError('missing RNG components')
    if rng['cuda'] is not None and (not torch.cuda.is_initialized() or len(rng['cuda'])!=torch.cuda.device_count()):
        raise ValueError('CUDA RNG topology unavailable/different')
    try:
        torch.Generator(device='cpu').set_state(rng['torch'])
        np.random.RandomState().set_state(rng['numpy'])
        random.Random().setstate(rng['python'])
        if rng['cuda'] is not None:
            for i,value in enumerate(rng['cuda']):
                torch.Generator(device='cuda:'+str(i)).set_state(value)
    except Exception as error:
        raise ValueError('invalid RNG state') from error
    # Validate backend and native structure before any model mutation.
    state=payload['optimizer']
    if not isinstance(state,dict) or set(state)!={'memory_backend','native','timings'} or state['memory_backend']!=optimizer.metadata():
        raise ValueError('incompatible/missing optimizer state')
    if not isinstance(state['native'],dict) or set(state['native'])!={'state','param_groups'}:
        raise ValueError('incomplete native optimizer state')
    if not isinstance(state['timings'],dict) or set(state['timings'])!=set(optimizer.timings):
        raise ValueError('missing optimizer timing/progress state')
    if any(not isinstance(v,(int,float)) or not np.isfinite(v) or v<0 for v in state['timings'].values()):
        raise ValueError('invalid optimizer timing/progress state')
    optimizer._validate_native(state['native']['param_groups'],saved=True)
    # Validate the full native AdamW moment state, allowing a truly fresh optimizer.
    param_ids=[p for g in state['native']['param_groups'] for p in g['params']]
    moments=state['native']['state']
    if (moments or state['timings']['microsteps']>0) and set(moments)!=set(param_ids):
        raise ValueError('partial optimizer moments')
    for param_id,(_,p,_) in zip(param_ids,optimizer.pairs):
        if param_id not in moments:
            continue
        entry=moments[param_id]
        if set(entry)!={'step','exp_avg','exp_avg_sq'}:
            raise ValueError('missing optimizer moment components')
        for key in ('exp_avg','exp_avg_sq'):
            value=entry[key]
            if not isinstance(value,torch.Tensor) or value.shape!=p.shape or value.dtype!=torch.float32 or not torch.isfinite(value).all():
                raise ValueError('invalid optimizer moment')
        if not isinstance(entry['step'],torch.Tensor) or entry['step'].numel()!=1 or not torch.isfinite(entry['step']).all():
            raise ValueError('invalid optimizer step')
        if entry['step'].item()<0 or entry['step'].item()!=int(entry['step'].item()) or (entry['exp_avg_sq']<0).any():
            raise ValueError('invalid AdamW step/second moment')
    with torch.no_grad():
        for name,p in wanted.items():
            p.copy_(saved[name])
    optimizer.load_state_dict(state)  # includes sync_from_model for CPU masters
    torch.set_rng_state(rng['torch'])
    np.random.set_state(rng['numpy'])
    random.setstate(rng['python'])
    if rng['cuda'] is not None:
        torch.cuda.set_rng_state_all(rng['cuda'])
    return payload
