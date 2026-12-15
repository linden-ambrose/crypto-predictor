"""Chronology, common origins and persistence for synthetic LTC correctness."""
import copy
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
import torch
from test_ltc_pilot import fixture
from crypto_predictor.ltc_pilot import matched_arrays, matched_baselines
from crypto_predictor.learned_train import prepare_data
from crypto_predictor.ltc_mean_variance import (initial_variance, fit, predict, restore, prediction_records,
    compare_records, calibration_factor, run)
from crypto_predictor.learned_model import NumericalAttentionModel
from crypto_predictor.experiment_contracts import DEV_CUTOFF
from crypto_predictor.pilot_contracts import VALIDATION_CUTOFF


def test_scales_and_initial_variance_fit_only_matured_and_holdout_poison():
    arrays=matched_arrays(fixture()); data=prepare_data(arrays); expected=initial_variance(data)
    modified=copy.deepcopy(arrays)
    outside=(modified.forecast_times>=DEV_CUTOFF)[:,None,None] | (modified.label_available>=DEV_CUTOFF)[:,None,:]
    modified.targets[np.broadcast_to(outside,modified.targets.shape)]=1e10
    holdout=modified.forecast_times>=VALIDATION_CUTOFF
    modified.targets[holdout]=np.nan; modified.features[holdout]=np.nan
    changed=prepare_data(modified)
    np.testing.assert_array_equal(data['scales'],changed['scales'])
    torch.testing.assert_close(expected,initial_variance(changed),rtol=0,atol=0)
    rows=data['partitions']['fit']['indices']; mask=data['partitions']['fit']['valid'][rows]
    for h in range(3):
        y=(data['targets'][rows]/torch.as_tensor(data['scales']))[...,h][mask[...,h]]
        assert expected[h]==pytest.approx(float(y.float().var(unbiased=False)))


def test_synthetic_fit_checkpoint_scales_gradients_original_units_and_parity(tmp_path):
    data=prepare_data(matched_arrays(fixture()))
    model,state,training=fit(data,config={'epoch_cap':1})
    assert training['executed_epochs']==1 and training['first_gradient_norms']['encoder.weight']>0
    assert set(training['history'][0]['train'])=={'total','point','uncertainty'}
    torch.save(state,tmp_path/'checkpoint.pt'); loaded=torch.load(tmp_path/'checkpoint.pt',weights_only=False)
    np.testing.assert_array_equal(loaded['target_scales'],data['scales'])
    clone=NumericalAttentionModel(n_assets=1,n_features=2,output_mode='mean_variance'); restore(clone,loaded)
    rows=data['partitions']['validation']['indices']; prediction=predict(model,data,rows)
    for a,b in zip(prediction,predict(clone,data,rows)): np.testing.assert_allclose(a,b,atol=1e-6,rtol=0)
    with torch.no_grad():
        mu,rho=model(data['features'][rows],data['missingness'][rows])
    np.testing.assert_allclose(prediction[0],mu.numpy()*data['scales'],atol=1e-6)
    assert (prediction[1]>0).all()
    factors=calibration_factor(data,*predict(model,data,data['partitions']['calibration']['indices']))
    records=prediction_records(data,*prediction,'small',factors)
    baselines=matched_baselines(matched_arrays(fixture()))['predictions']; report=compare_records(baselines+records)
    assert report['eligible_origins']==len(rows)
    assert report['common_events']==3*len(rows) and not report['final_holdout_evaluated']
    assert len(report['paired'])==54
    for h in ('3','24','168'):
        assert 'gaussian_nll' in report['metrics']['small-seed7-raw'][h]
        assert 'gaussian_nll' not in report['metrics']['zero_return'][h]
        assert report['metrics']['small-seed7-raw'][h]['mean_sigma']>0


def test_development_point_loss_alone_selects_best_checkpoint():
    data=prepare_data(matched_arrays(fixture()))
    dev=[dict(total=100.,point=.2,uncertainty=99.8),dict(total=-100.,point=.3,uncertainty=-100.3)]
    with patch('crypto_predictor.ltc_mean_variance._dev_losses',side_effect=dev):
        _,state,report=fit(data,config={'epoch_cap':2})
    assert state['epoch']==1 and report['best_dev_point_loss']==.2


def test_calibration_only_period_and_mean_unchanged():
    data=prepare_data(matched_arrays(fixture())); rows=data['partitions']['calibration']['indices']
    mu=np.zeros((len(rows),1,3)); sigma=np.ones_like(mu)*.01
    original=calibration_factor(data,mu,sigma)
    changed=copy.deepcopy(data); outside=np.setdiff1d(np.arange(len(data['targets'])),rows)
    changed['targets'][outside]=1e10
    np.testing.assert_array_equal(original,calibration_factor(changed,mu,sigma))
    vi=data['partitions']['validation']['indices']; mu=np.zeros((len(vi),1,3)); sigma=np.ones_like(mu)*.01
    records=prediction_records(data,mu,sigma,'small',original)
    assert all(a['mean']==b['mean'] and a['sigma']*original[list((3,24,168)).index(a['horizon'])]==b['sigma'] for a,b in zip(records[::2],records[1::2]))


def test_comparison_rejects_missing_duplicates_dataset_sigma_and_holdout():
    baselines=matched_baselines(matched_arrays(fixture()))['predictions']
    for rows,match in [(baselines[:-1],'Mismatched'),(baselines+baselines[:1],'Duplicate')]:
        with pytest.raises(ValueError,match=match): compare_records(rows)
    changed=copy.deepcopy(baselines); changed[0]['dataset_id']='bad'
    with pytest.raises(ValueError,match='Dataset'): compare_records(changed)
    changed=copy.deepcopy(baselines); changed[0]['forecast_timestamp']=VALIDATION_CUTOFF
    with pytest.raises(ValueError,match='Invalid'): compare_records(changed)
    changed=copy.deepcopy(baselines)
    for r in changed: r['sigma']=0.
    with pytest.raises(ValueError,match='positive sigma'): compare_records(changed)


def test_saved_baseline_gate_fails_before_fitting_and_records_failure(tmp_path):
    arrays=matched_arrays(fixture()); baselines=matched_baselines(arrays)['predictions']; baselines.pop()
    baseline_path=tmp_path/'baselines.jsonl'; baseline_path.write_text('\n'.join(json.dumps(r) for r in baselines))
    with patch('crypto_predictor.ltc_mean_variance.load_verified',return_value=(arrays,{'passed':True})),patch('crypto_predictor.ltc_mean_variance.fit') as training:
        with pytest.raises(ValueError,match='Mismatched'): run('unused',tmp_path/'run',baseline_path)
        training.assert_not_called()
    assert (tmp_path/'run'/'failure.json').exists()


def test_phi4_time_cap_before_epoch_is_explicit():
    from test_mean_variance import FakeBackbone
    from crypto_predictor.phi4_model import Phi4ForecastModel
    data=prepare_data(matched_arrays(fixture())); model=Phi4ForecastModel(FakeBackbone(),n_features=2,n_assets=1,output_mode='mean_variance')
    with patch('crypto_predictor.ltc_mean_variance.time.monotonic',side_effect=[0.,1801.]):
        with pytest.raises(RuntimeError,match='Budget ended'): fit(data,model,phi4=True)


def test_custom_floor_is_saved_and_used_in_prediction():
    data=prepare_data(matched_arrays(fixture())); model,state,_=fit(data,config={'epoch_cap':1,'variance_floor':.05})
    assert state['config']['variance_floor']==.05 and model.head.variance_floor==.05
    with torch.no_grad(): model.head.variance_head.weight.zero_(); model.head.variance_head.bias.fill_(-100)
    rows=data['partitions']['validation']['indices']; _,sigma=predict(model,data,rows)
    np.testing.assert_allclose(sigma, np.broadcast_to(np.sqrt(.05)*data['scales'],sigma.shape),atol=1e-7)


def test_phi4_preset_orders_distant_then_intermediate_then_recent():
    from crypto_predictor.ltc_mean_variance import _forward, PHI4_TOKEN_CONVENTION
    data=prepare_data(matched_arrays(fixture())); seen={}
    class Capture:
        def __call__(self,features,missing,**kwargs):
            seen.update(features=features,missing=missing,kwargs=kwargs)
    _forward(Capture(),data,[0],'cpu',True)
    torch.testing.assert_close(seen['features'],data['features'][[0]][:,:,[2,1,0],:],rtol=0,atol=0)
    torch.testing.assert_close(seen['missing'],data['missingness'][[0]][:,:,[2,1,0],:],rtol=0,atol=0)
    assert seen['kwargs']=={'context_tokens':None}
    assert PHI4_TOKEN_CONVENTION['lookback_hour_ranges']==[[24,167],[3,23],[0,2]]


def test_unapproved_data_gate_blocks_before_model_fit(tmp_path):
    from crypto_predictor.ltc_mean_variance import require_data_approval
    data=prepare_data(matched_arrays(fixture()))
    with patch('crypto_predictor.task_router.Router') as router:
        router.return_value.status.return_value={'independently_approved':False}
        with pytest.raises(RuntimeError,match='Independent data audit approval'): require_data_approval(data,tmp_path/'unused')
        router.return_value.status.assert_called_once_with('ltc-real-cache-baselines')


def test_fake_backbone_exact_synthetic_probe_callsite(tmp_path):
    from test_mean_variance import FakeBackbone
    from crypto_predictor.phi4_model import Phi4ForecastModel
    from crypto_predictor.ltc_mean_variance import synthetic_probe
    model=Phi4ForecastModel(FakeBackbone(),n_features=10,n_assets=1,output_mode='mean_variance')
    report=synthetic_probe(tmp_path/'probe',model=model,device='cpu')
    assert report['optimizer_steps']==1 and report['synthetic'] and not report['real_targets_used']
    assert report['frozen_fingerprint_before']==report['frozen_fingerprint_after']
    for family in ('encoder.','head.mean_head.','head.variance_head.'):
        assert any(v>0 for n,v in report['gradients'].items() if n.startswith(family))
        assert any(v for n,v in report['updates'].items() if n.startswith(family))
    state=torch.load(tmp_path/'probe'/'checkpoint.pt',weights_only=False)
    assert 'target_scales' in state and not any(k.startswith('backbone.') for k in state['model'])


def test_masked_bfloat16_large_residual_remains_float32():
    from crypto_predictor.mean_variance import mean_variance_loss
    mu=torch.tensor([0.,float('nan')],dtype=torch.bfloat16,requires_grad=True)
    rho=torch.tensor([0.,float('inf')],dtype=torch.bfloat16,requires_grad=True)
    y=torch.tensor([10000.,float('nan')],dtype=torch.bfloat16)
    loss=mean_variance_loss(mu,rho,y,torch.tensor([True,False]))
    assert loss['point'].dtype==torch.float32 and torch.isfinite(loss['point'])
    loss['total'].backward(); assert torch.isfinite(mu.grad).all() and torch.isfinite(rho.grad).all()


def test_synthetic_public_run_persists_all_artifacts_and_reuses_baselines(tmp_path):
    arrays=matched_arrays(fixture()); baselines=matched_baselines(arrays)['predictions']
    path=tmp_path/'baselines.jsonl'; path.write_text('\n'.join(json.dumps(r) for r in baselines))
    with patch('crypto_predictor.ltc_mean_variance.load_verified',return_value=(arrays,{'passed':True})), \
         patch('crypto_predictor.ltc_mean_variance.require_data_approval',return_value={'synthetic_test_only':True}), \
         patch.dict('crypto_predictor.ltc_mean_variance.PRESET',epoch_cap=1):
        report=run('unused',tmp_path/'run',path,calibrate=True)
    assert report['training']['executed_epochs']==1 and report['checkpoint_parity_atol']==1e-6
    root=tmp_path/'run'
    for artifact in ('checkpoint.pt','predictions.jsonl','evaluation.json','manifest.json'): assert (root/artifact).exists()
    assert not (root/'baseline-state.json').exists()
    state=torch.load(root/'checkpoint.pt',weights_only=False)
    assert state['target_scales'].tolist()==report['target_scales']
    evaluation=json.loads((root/'evaluation.json').read_text())
    assert evaluation['eligible_origins']==len(prepare_data(arrays)['partitions']['validation']['indices'])


def test_cpu_probe_memory_and_timing_never_initialize_cuda(tmp_path):
    from test_mean_variance import FakeBackbone
    from crypto_predictor.phi4_model import Phi4ForecastModel
    from crypto_predictor.ltc_mean_variance import synthetic_probe
    model=Phi4ForecastModel(FakeBackbone(),n_features=10,n_assets=1,output_mode='mean_variance')
    with patch('torch.cuda.init',side_effect=AssertionError('CPU probe initialized CUDA')), \
         patch('torch.cuda.synchronize',side_effect=AssertionError('CPU probe queried CUDA')):
        report=synthetic_probe(tmp_path/'probe',model=model,device='cpu')
    assert report['load_peak_gpu_memory'] is None and report['step_peak_gpu_memory'] is None
    assert all(not m['cuda_queried'] for m in report['memory_snapshots'].values())
    for name in ('load_seconds','forward_seconds','backward_seconds','optimizer_seconds','optimizer_step_wall_seconds'): assert report[name]>=0
    assert report['observed_quantization']['module_count']==0
