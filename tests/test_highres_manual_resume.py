"""Synthetic CPU continuation only; no official weights, GPU, or dataset access."""
import copy
import hashlib
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from crypto_predictor import highres_full as core
from crypto_predictor import highres_manual_resume as manual
from tests.test_highres_constant_adamw import model, config
from tests.test_highres_full import store


@pytest.fixture
def legacy(tmp_path):
    path = tmp_path/'legacy'
    cfg = config(); data = store(); ident = {'test': 'immutable', 'scales': [1, 1, 1], 'attempt_limits': {'old': 1}}
    scores = iter([1., .5, .7])
    core.run_updates(model(), data, cfg, ident, path, np.ones(3),
        evaluator=lambda *args: dict(point=next(scores), origins=2, valid_cells=6))
    return path, cfg, data, ident


def continue_run(legacy, out, *, updates=None, epochs=None, resume=None, **kw):
    path, cfg, data, ident = legacy
    return manual.run_updates(model(), data, cfg, ident, out, np.ones(3),
        resume=resume or path/'latest.pt', additional_updates=updates, additional_epochs=epochs, **kw)


def payload(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def assert_nested_equal(left, right):
    if torch.is_tensor(left):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left: assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right): assert_nested_equal(a, b)
    else:
        assert left == right


def test_deterministic_split_resume_weights_moments_rng_and_selection(legacy, tmp_path):
    # Across epoch boundary plus a mid-epoch interruption, including partial tails.
    complete = continue_run(legacy, tmp_path/'complete', updates=7)
    first = continue_run(legacy, tmp_path/'first', updates=2)
    resumed = continue_run(legacy, tmp_path/'second', updates=5, resume=tmp_path/'first/latest.pt')
    left = payload(tmp_path/'complete/latest.pt'); right = payload(tmp_path/'second/latest.pt')
    assert_nested_equal(left['model'], right['model'])
    assert_nested_equal(left['optimizer']['native'], right['optimizer']['native'])
    assert_nested_equal(left['rng'], right['rng'])
    for key in ('epoch', 'offset', 'updates', 'examples', 'microsteps', 'valid_cells_completed',
                'permutation', 'dev_events', 'best_score', 'best_update', 'initial_point', 'pending_dev'):
        assert_nested_equal(left['state'][key], right['state'][key])
    assert right['state']['updates'] == 10
    assert right['state']['epoch'] == 3
    assert right['state']['offset'] == 2
    assert [e['origins'] for e in right['state']['update_events']] == [2, 2, 1]*3+[2]
    assert [e['update'] for e in right['state']['dev_events']] == [0, 1, 3, 4, 6, 7, 9, 10]
    assert len(right['state']['lineage']) == 2
    # Training has never accessed the validation or calibration partitions.
    assert not (tmp_path/'second/predictions.jsonl').exists()


def test_epoch_order_and_explicit_bounds():
    fit = np.arange(17)
    np.testing.assert_array_equal(manual.epoch_order(fit, 7, 0), np.random.default_rng(7).permutation(fit))
    np.testing.assert_array_equal(manual.epoch_order(fit, 7, 2), np.random.default_rng(9).permutation(fit))
    assert manual.target_update(52, 52, additional_epochs=1) == 104
    assert manual.target_update(53, 52, additional_epochs=1) == 104
    assert manual.target_update(53, 52, additional_epochs=2) == 156
    for args in ({}, {'additional_updates': 0}, {'additional_epochs': -1}, {'additional_updates': 1, 'additional_epochs': 1}):
        with pytest.raises(ValueError): manual.target_update(52, 52, **args)


def test_additional_epochs_and_immutable_parent_budget(legacy, tmp_path):
    path, cfg, data, ident = legacy
    old = {name: hashlib.sha256((path/name).read_bytes()).hexdigest() for name in ('latest.pt', 'best.pt')}
    parent = payload(path/'latest.pt')
    parent['state']['budget'].update(overall_end=2., started=1., train_end=2.)
    torch.save(parent, path/'latest.pt')
    before = hashlib.sha256((path/'latest.pt').read_bytes()).hexdigest()
    out = tmp_path/'new'; caps = core.Caps(out, hard=False)
    result = continue_run(legacy, out, epochs=1, caps=caps)
    assert result['state']['updates'] == 6
    assert result['state']['selection_complete'] is True
    assert result['state']['lineage'][0]['parent_budget'] == parent['state']['budget']
    assert caps.started != 1. and caps.overall_end > 2.
    assert hashlib.sha256((path/'latest.pt').read_bytes()).hexdigest() == before
    assert hashlib.sha256((path/'best.pt').read_bytes()).hexdigest() == old['best.pt']


def test_best_companion_preserved_when_no_improvement(legacy, tmp_path):
    original, *_ = legacy
    out=tmp_path/'new'
    result=continue_run(legacy,out,updates=1,evaluator=lambda *args: dict(point=2.,origins=2,valid_cells=6))
    assert result['state']['best_update']==1
    assert (out/'best.pt').read_bytes()==(original/'best.pt').read_bytes()
    with pytest.raises((FileNotFoundError, ValueError)):
        continue_run(legacy,tmp_path/'missing',updates=1,companion=original/'missing.pt')
    bad=payload(original/'latest.pt');bad['selected']=True
    torch.save(bad,original/'wrong.pt')
    with pytest.raises(ValueError,match='historical best'):
        continue_run(legacy,tmp_path/'wrong',updates=1,companion=original/'wrong.pt')


@pytest.mark.parametrize('corrupt', ['moment_missing','moment_step','moment_shape','rng_missing','rng_cuda_missing',
    'model_missing','model_shape','state_missing','tail','offset','permutation','dev_history','best','scale','preprocessing','contract'])
def test_strict_legacy_state_rejections(legacy, tmp_path, corrupt):
    path,cfg,data,ident=legacy
    saved=payload(path/'latest.pt')
    if corrupt=='moment_missing': saved['optimizer']['native']['state'].pop(next(iter(saved['optimizer']['native']['state'])))
    elif corrupt=='moment_step': next(iter(saved['optimizer']['native']['state'].values()))['step']+=1
    elif corrupt=='moment_shape': next(iter(saved['optimizer']['native']['state'].values()))['exp_avg']=torch.zeros(123)
    elif corrupt=='rng_missing': del saved['rng']['numpy']
    elif corrupt=='rng_cuda_missing': del saved['rng']['cuda']
    elif corrupt=='model_missing': saved['model'].pop(next(iter(saved['model'])))
    elif corrupt=='model_shape': saved['model'][next(iter(saved['model']))]=torch.zeros(123)
    elif corrupt=='state_missing': del saved['state']['microsteps']
    elif corrupt=='tail': saved['state']['update_events'][-1]['valid_cells']+=1
    elif corrupt=='offset': saved['state']['offset']-=1
    elif corrupt=='permutation': saved['state']['permutation']=saved['state']['permutation'][::-1].copy()
    elif corrupt=='dev_history': saved['state']['dev_events'].pop()
    elif corrupt=='best': saved['state']['best_update']=3
    elif corrupt=='scale': saved['identity']['scales']=[2,2,2]
    elif corrupt=='preprocessing': saved['identity']['mean']=[123]
    else: saved['state']['execution_contract']['seed']=9
    torch.save(saved,path/'latest.pt')
    with pytest.raises((ValueError,KeyError)):
        continue_run(legacy,tmp_path/'bad',updates=1)


def test_new_state_missing_epoch_or_lineage_rejects(legacy,tmp_path):
    continue_run(legacy,tmp_path/'one',updates=1)
    for field in ('epoch','epoch_policy','lineage'):
        saved=payload(tmp_path/'one/latest.pt');saved['state'].pop(field)
        p=tmp_path/'one'/('bad-'+field+'.pt');torch.save(saved,p)
        with pytest.raises(ValueError):continue_run(legacy,tmp_path/field,updates=1,resume=p)


def test_pending_dev_replayed_before_further_updates(legacy,tmp_path):
    count=[0]
    def fail(*args):
        count[0]+=1
        raise core.IncompleteRun('synthetic pending DEV')
    with pytest.raises(core.IncompleteRun): continue_run(legacy,tmp_path/'pending',updates=1,evaluator=fail)
    saved=payload(tmp_path/'pending/latest.pt')
    assert saved['state']['updates']==4 and saved['state']['pending_dev']
    result=continue_run(legacy,tmp_path/'resume',updates=1,resume=tmp_path/'pending/latest.pt')
    assert [e['update'] for e in result['state']['dev_events']]==[0,1,3,4]
    assert result['state']['updates']==5



def test_initial_pending_dev_without_selected_companion(tmp_path):
    cfg=config();data=store();ident={'test':'initial'};path=tmp_path/'initial'
    def fail(*args): raise core.IncompleteRun('before initial DEV')
    with pytest.raises(core.IncompleteRun):
        core.run_updates(model(),data,cfg,ident,path,np.ones(3),evaluator=fail)
    assert not (path/'best.pt').exists()
    result=manual.run_updates(model(),data,cfg,ident,tmp_path/'continued',np.ones(3),
        resume=path/'latest.pt',additional_updates=1)
    assert result['state']['updates']==1
    assert [e['update'] for e in result['state']['dev_events']]==[0,1]
    assert (tmp_path/'continued/best.pt').exists()


def test_checkpoint_invocation_hash_and_new_executable_identity(legacy,tmp_path):
    with pytest.raises(ValueError,match='changed since invocation'):
        continue_run(legacy,tmp_path/'wronghash',updates=1,checkpoint_sha256='0'*64)
    continue_run(legacy,tmp_path/'one',updates=1)
    p=tmp_path/'one/latest.pt';saved=payload(p)
    saved['identity'].pop('manual_resume_source');torch.save(saved,p)
    with pytest.raises(ValueError,match='executable identity'):
        continue_run(legacy,tmp_path/'missing-source',updates=1,resume=p)


def test_no_overwrite_of_existing_output(legacy,tmp_path):
    continue_run(legacy,tmp_path/'existing',updates=1)
    original=(tmp_path/'existing/latest.pt').read_bytes()
    with pytest.raises(ValueError,match='already contains artifacts'):
        continue_run(legacy,tmp_path/'existing',updates=1)
    assert (tmp_path/'existing/latest.pt').read_bytes()==original



def test_reviewed_gpu_accumulation_backend_resume_on_cpu(tmp_path):
    from crypto_predictor.highres_memory import GPU_ACCUM_ADAMW_BACKEND
    cfg=config();cfg['memory_backend']=GPU_ACCUM_ADAMW_BACKEND
    data=store();ident={'test':'native accumulation on CPU'};path=tmp_path/'legacy-native'
    core.run_updates(model(),data,cfg,ident,path,np.ones(3))
    fixture=(path,cfg,data,ident)
    continue_run(fixture,tmp_path/'full-native',updates=4)
    continue_run(fixture,tmp_path/'part-native',updates=1)
    continue_run(fixture,tmp_path/'resume-native',updates=3,resume=tmp_path/'part-native/latest.pt')
    left=payload(tmp_path/'full-native/latest.pt');right=payload(tmp_path/'resume-native/latest.pt')
    assert_nested_equal(left['model'],right['model'])
    assert_nested_equal(left['optimizer']['native'],right['optimizer']['native'])
    assert left['optimizer']['memory_backend']['backend']==GPU_ACCUM_ADAMW_BACKEND



def test_pending_dev_commit_interruption_same_update_lineage_resumes(tmp_path):
    """A saved DEV commit at update zero is a distinct valid parent at count zero."""
    cfg=config();data=store();ident={'test':'same-update pending DEV'}
    initial=tmp_path/'initial-pending'
    def before_initial_dev(*args): raise core.IncompleteRun('initial DEV pending')
    with pytest.raises(core.IncompleteRun):
        core.run_updates(model(),data,cfg,ident,initial,np.ones(3),evaluator=before_initial_dev)
    assert payload(initial/'latest.pt')['state']['pending_dev']
    after_dev=tmp_path/'after-dev'
    def stop_after_commit(event):
        if event['phase']=='development_committed':
            raise core.IncompleteRun('after saved DEV, before first optimizer step')
    with pytest.raises(core.IncompleteRun,match='after saved DEV'):
        manual.run_updates(model(),data,cfg,ident,after_dev,np.ones(3),
            resume=initial/'latest.pt',additional_updates=1,progress=stop_after_commit)
    committed=payload(after_dev/'latest.pt')
    assert committed['state']['updates']==0 and not committed['state']['pending_dev']
    assert committed['state']['best_update']==0 and payload(after_dev/'best.pt')['selected']
    first=tmp_path/'first-update'
    manual.run_updates(model(),data,cfg,ident,first,np.ones(3),resume=after_dev/'latest.pt',additional_updates=1)
    saved=payload(first/'latest.pt')
    parents=saved['state']['lineage']
    assert [p['parent_updates'] for p in parents]==[0,0]
    assert len({p['checkpoint_sha256'] for p in parents})==2
    # The checkpoint produced after accepting the equal-count parents also loads.
    final=tmp_path/'second-update'
    manual.run_updates(model(),data,cfg,ident,final,np.ones(3),resume=first/'latest.pt',additional_updates=1)
    normal=tmp_path/'uninterrupted'
    manual.run_updates(model(),data,cfg,ident,normal,np.ones(3),resume=initial/'latest.pt',additional_updates=2)
    actual=payload(final/'latest.pt');expected=payload(normal/'latest.pt')
    for key in ('model','rng'): assert_nested_equal(actual[key],expected[key])
    assert_nested_equal(actual['optimizer']['native'],expected['optimizer']['native'])
    for key in ('updates','dev_events','best_update','best_score','pending_dev'):
        assert_nested_equal(actual['state'][key],expected['state'][key])
    assert (final/'best.pt').exists()
    # Nondecreasing counts do not permit negative/out-of-order or repeated parents.
    for kind in ('negative','decreasing','repeated_digest'):
        bad=copy.deepcopy(actual['state'])
        if kind=='negative': bad['lineage'][0]['parent_updates']=-1
        elif kind=='decreasing': bad['lineage'][0]['parent_updates']=1
        else: bad['lineage'][1]['checkpoint_sha256']=bad['lineage'][0]['checkpoint_sha256']
        with pytest.raises(ValueError,match='lineage'):
            manual.validate_state(bad,cfg,data)


@pytest.mark.parametrize('train,overall',[(6301.,8401.),(43200.,86400.),(86400.,172800.),(1e300,1e300)])
def test_offline_limits_accept_explicit_finite_duration_without_ceiling(train,overall):
    limits=manual.attempt_limits(train,overall)
    assert limits['train_dev_seconds']==train and limits['overall_seconds']==overall
    assert limits['process_hard_seconds']==overall-10 and limits['cleanup_reserve_seconds']==10


@pytest.mark.parametrize('train,overall',[(0,86400),(-1,86400),(float('nan'),86400),(float('inf'),86400),
                                         (43200,0),(43200,10),(43200,-1),(43200,float('nan')),(43200,float('inf'))])
def test_offline_limits_reject_invalid_time_or_cleanup_reserve(train,overall):
    with pytest.raises(ValueError):manual.attempt_limits(train,overall)


def test_positive_work_bounds_have_no_arbitrary_ceiling():
    assert manual.target_update(52,52,additional_updates=5201)==5253
    assert manual.target_update(52,52,additional_epochs=101)==5304
    assert manual.target_update(52,52,additional_updates=10**30)==52+10**30
    for value in (0,-1,True,1.5):
        with pytest.raises(ValueError):manual.target_update(52,52,additional_updates=value)


def test_fresh_backend_dispatch_receives_long_offline_window(tmp_path,monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(manual,'Caps',lambda output,**kw:core.Caps(output,hard=False,clock=lambda:100.,**kw))
    limits,caps=manual.new_window(tmp_path,43200.,86400.)
    caps.model_ready()
    observed={}
    def backend(*args,**kwargs):
        observed.update(kwargs)
        return {'status':'mocked fresh dispatch'}
    monkeypatch.setattr(core,'run_updates',backend)
    args=SimpleNamespace(resume=None)
    result=manual.dispatch_updates(None,None,{}, {},tmp_path,np.ones(3),args=args,caps=caps)
    assert result['status']=='mocked fresh dispatch'
    assert observed['caps'] is caps
    assert observed['caps'].train_seconds==43200.
    assert observed['caps'].train_end==43300. and observed['caps'].overall_end==86490.
    assert observed['device']=='cuda' and 'resume' not in observed
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('source,fmt,accepted',[
    ('369c85af532cf2ba6e58f108438ed64d58bbf8cb5e66ae319559e4eaf106cf5b',manual.FORMAT,True),
    ('369c85af532cf2ba6e58f108438ed64d58bbf8cb5e66ae319559e4eaf106cf5b',core.FORMAT,False),
    ('f68efcb3f5ebb58d0f5c2bab82b50c75fa3fcf7add274406478c6beebff82e30',manual.FORMAT,False),
    ('0'*64,manual.FORMAT,False)])
def test_only_exact_reviewed_predecessor_source_and_schema_are_compatible(source,fmt,accepted):
    cp={'identity':{'manual_resume_source':source},'format':fmt}
    if accepted:manual.checked_manual_source(cp)
    else:
        with pytest.raises(ValueError,match='executable identity'):manual.checked_manual_source(cp)


def test_known_predecessor_checkpoint_restores_and_preserves_provenance(legacy,tmp_path):
    out=tmp_path/'predecessor';continue_run(legacy,out,updates=1)
    old='369c85af532cf2ba6e58f108438ed64d58bbf8cb5e66ae319559e4eaf106cf5b'
    for name in ('latest.pt','best.pt'):
        saved=payload(out/name)
        if saved['format']==manual.FORMAT:
            saved['identity']['manual_resume_source']=old
            torch.save(saved,out/name)
    result=continue_run(legacy,tmp_path/'migrated',updates=1,resume=out/'latest.pt')
    assert result['state']['lineage'][-1]['parent_identity']['manual_resume_source']==old
    assert payload(tmp_path/'migrated/latest.pt')['identity']['manual_resume_source']==manual.source_sha256()
    saved=payload(out/'latest.pt');saved['state'].pop('epoch_policy');torch.save(saved,out/'latest.pt')
    with pytest.raises(ValueError,match='state incomplete'):
        continue_run(legacy,tmp_path/'bad-schema',updates=1,resume=out/'latest.pt')



def test_huge_finite_window_watchdog_uses_safe_wait_chunks(tmp_path,monkeypatch):
    caps=manual.Caps(tmp_path,overall=1e300,train_dev=1e300,clock=lambda:100.,hard=False)
    waits=[]
    def wait_once(timeout):
        waits.append(timeout);caps.done.set();return False
    monkeypatch.setattr(caps.wake.event,'wait',wait_once)
    caps.hard=True;caps.thread.start();caps.thread.join(timeout=1)
    assert not caps.thread.is_alive() and waits==[60.]
    assert caps.overall_end==100.+1e300 and caps.end()==caps.overall_end


def test_chunked_watchdog_still_fires_short_real_deadline(tmp_path,monkeypatch):
    now=[0.];caps=manual.Caps(tmp_path,overall=.01,train_dev=1.,clock=lambda:now[0],hard=False)
    waits=[];expired=[]
    def wait_once(timeout):
        waits.append(timeout);now[0]=.02;return False
    def expire():
        expired.append(caps.end());caps.done.set()
    monkeypatch.setattr(caps.wake.event,'wait',wait_once)
    monkeypatch.setattr(caps,'_expire',expire)
    caps.hard=True;caps.thread.start();caps.thread.join(timeout=1)
    assert not caps.thread.is_alive() and waits==[.01] and expired==[.01]
