"""Bounded LTC mean/variance research; holdout unscored, systems owns GPU launch."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from .mean_variance import mean_variance_loss, variance_from_rho
from .ltc_pilot import ASSETS, SEED, PARTITIONS, load_verified, _write, _records
from .learned_train import prepare_data
from .pilot_contracts import HORIZONS, TRAIN_CUTOFF, VALIDATION_CUTOFF
from .experiment_contracts import DEV_CUTOFF

Z80 = 1.2815515655446004
PRESET = dict(seed=7, hidden=32, lr=.001, weight_decay=.0001, batch=256,
              epoch_cap=12, patience=3, min_delta=.0001, variance_floor=1e-4,
              uncertainty_weight=1., gradient_clipping=None)
PHI4_TOKEN_CONVENTION = dict(scale_indices=[2,1,0], scale_identities_hours=[168,24,3],
    lookback_hour_ranges=[[24,167],[3,23],[0,2]], order='distant/intermediate/recent then LTC query',
    position_semantics='ordered learned scale IDs; no explicit elapsed-duration encoding', context_tokens=3, query_tokens=1)
PHI4_REVISION = '2db69c1c3e91a05d2c64a3185acfbaf36f744e25'


def initial_variance(data):
    fit = data['partitions']['fit']; rows = fit['indices']
    values = data['targets'][rows].float() / torch.as_tensor(data['scales'], dtype=torch.float32)
    valid = fit['valid'][rows]
    result = []
    for h in range(values.shape[-1]):
        y = values[..., h][valid[..., h]]
        if not len(y) or not torch.isfinite(y).all():
            raise ValueError('Require finite matured fit targets at every horizon')
        result.append(y.var(unbiased=False).clamp_min(1e-4))
    return torch.stack(result)


def _forward(model, data, rows, device, phi4=False):
    kwargs = {'context_tokens': None} if phi4 else {'asset_valid': data['origin_valid'][rows].to(device)}
    features = data['features'][rows].to(device); missing = data['missingness'][rows].to(device)
    if phi4:
        features = features[:, :, PHI4_TOKEN_CONVENTION['scale_indices'], :]
        missing = missing[:, :, PHI4_TOKEN_CONVENTION['scale_indices'], :]
    return model(features, missing, **kwargs)


def predict(model, data, rows, device='cpu', phi4=False):
    model.eval(); means = []; sigmas = []
    scale = torch.as_tensor(data['scales'], dtype=torch.float32, device=device)
    with torch.no_grad():
        for chunk in np.array_split(rows, max(1, math.ceil(len(rows)/(1 if phi4 else 512)))):
            mu, rho = _forward(model, data, chunk, device, phi4)
            means.append((mu.float()*scale).cpu().numpy())
            sigmas.append((variance_from_rho(rho, model.head.variance_floor).sqrt()*scale).cpu().numpy())
    return np.concatenate(means), np.concatenate(sigmas)


class TrainingBudgetExceeded(RuntimeError):
    budget_status = 'incomplete_time_cap'


def _dev_losses(model, data, device, phi4, deadline=None):
    model.eval(); partition = data['partitions']['dev']; totals = np.zeros(3); count = 0
    rows = partition['indices']; scale = torch.as_tensor(data['scales'], dtype=torch.float32, device=device)
    with torch.no_grad():
        for chunk in np.array_split(rows, max(1, math.ceil(len(rows)/(1 if phi4 else 512)))):
            if deadline is not None and time.monotonic() >= deadline:
                raise TrainingBudgetExceeded('Development evaluation exceeded training budget')
            outputs = _forward(model, data, chunk, device, phi4)
            mask = partition['valid'][chunk].to(device)
            losses = mean_variance_loss(*outputs, data['targets'][chunk].to(device)/scale, mask,
                        variance_floor=model.head.variance_floor)
            n = int(mask.sum()); count += n
            totals += np.array([float(losses[k]) for k in ('total','point','uncertainty')])*n
    return dict(zip(('total','point','uncertainty'), (totals/count).tolist()))


def frozen_fingerprint(backbone):
    digest = hashlib.sha256()
    for name, value in backbone.named_parameters():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def fit(data, model=None, device='cpu', phi4=False, config=None):
    """Synthetic checks may shorten config; public run always uses the frozen preset."""
    cfg = dict(PRESET, **(config or {}))
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed']); torch.set_num_threads(1)
    if str(device).startswith('cuda'):
        from scripts.gpu_probe import require_launcher_lock
        require_launcher_lock()
    if model is None:
        from .learned_model import NumericalAttentionModel
        model = NumericalAttentionModel(n_scales=data['features'].shape[2], n_features=data['features'].shape[3],
                 n_assets=1, hidden=cfg['hidden'], output_mode='mean_variance', initial_variance=initial_variance(data), variance_floor=cfg['variance_floor'])
    model = model.to(device)
    if model.head.variance_floor != cfg['variance_floor']:
        raise ValueError('Head and configured variance floors disagree')
    if getattr(model, 'output_mode', None) != 'mean_variance':
        raise ValueError('mean_variance output mode required')
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scale = torch.as_tensor(data['scales'], dtype=torch.float32, device=device)
    frozen_before = frozen_fingerprint(model.backbone) if phi4 else None
    partition = data['partitions']['fit']; best = math.inf; saved = None; stale = 0; history = []
    started = time.monotonic(); cap = 1800 if phi4 else math.inf; incomplete = False; first_gradients = None
    for epoch in range(cfg['epoch_cap']):
        model.train()
        # Frozen pretrained dropout must not inject training-only stochasticity.
        if phi4: model.backbone.eval()
        rows = np.random.default_rng(cfg['seed']+epoch).permutation(partition['indices'])
        sums = np.zeros(3); seen = 0; optimizer.zero_grad(set_to_none=True)
        micro = 1 if phi4 else cfg['batch']
        for start in range(0, len(rows), cfg['batch']):
            window = rows[start:start+cfg['batch']]
            window_count = int(partition['valid'][window].sum())
            for offset in range(0, len(window), micro):
                if time.monotonic()-started >= cap:
                    incomplete = True; break
                chunk = window[offset:offset+micro]; mask = partition['valid'][chunk].to(device)
                losses = mean_variance_loss(*_forward(model, data, chunk, device, phi4),
                             data['targets'][chunk].to(device)/scale, mask,
                             cfg['uncertainty_weight'], cfg['variance_floor'])
                n = int(mask.sum()); (losses['total']*(n/window_count)).backward()
                sums += np.array([float(losses[k].detach()) for k in ('total','point','uncertainty')])*n; seen += n
            if incomplete: break
            gradients = {n:p.grad for n,p in model.named_parameters() if p.requires_grad}
            if not all(g is not None and torch.isfinite(g).all() for g in gradients.values()):
                raise RuntimeError('Missing/nonfinite trainable gradients')
            if first_gradients is None:
                first_gradients = {n:float(g.norm()) for n,g in gradients.items()}
                if not any(v > 0 for n,v in first_gradients.items() if n.startswith('encoder.')):
                    raise RuntimeError('Missing numerical encoder gradient')
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
        if incomplete:
            optimizer.zero_grad(set_to_none=True)
            history.append(dict(epoch=epoch+1, completed=False, valid_targets_seen=seen))
            break
        try:
            dev = _dev_losses(model, data, device, phi4, started+cap if phi4 else None)
        except TrainingBudgetExceeded:
            incomplete = True
            history.append(dict(epoch=epoch+1, completed=False, reason='development_time_cap', valid_targets_seen=seen))
            break
        history.append(dict(epoch=epoch+1, completed=True, train=dict(zip(('total','point','uncertainty'), (sums/seen).tolist())), dev=dev))
        if dev['point'] < best-cfg['min_delta']:
            best = dev['point']; stale = 0
            # Frozen weights remain external; only numerical trainables are saved.
            saved = dict(model={n:v.detach().cpu().clone() for n,v in model.state_dict().items() if not n.startswith('backbone.')},
                         optimizer=copy.deepcopy(optimizer.state_dict()), epoch=epoch+1,
                         target_scales=np.array(data['scales']).copy(), means=data['means'], std=data['std'],
                         config=cfg, initial_variance=initial_variance(data).tolist(),
                         data_version=data['data_version'], output_mode='mean_variance',
                         torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else None, numpy_rng=np.random.get_state(), python_rng=random.getstate())
        else: stale += 1
        if stale >= cfg['patience']: break
        if time.monotonic()-started >= cap:
            incomplete = phi4 and epoch+1 < cfg['epoch_cap']; break
    if saved is None:
        raise TrainingBudgetExceeded('Budget ended before a complete epoch/checkpoint; incomplete_time_cap')
    restore(model, saved, phi4)
    frozen_after = frozen_fingerprint(model.backbone) if phi4 else None
    if frozen_before != frozen_after:
        raise RuntimeError('Frozen backbone fingerprint changed')
    return model, saved, dict(config=cfg, history=history, best_dev_point_loss=best,
            first_gradient_norms=first_gradients, frozen_fingerprint_before=frozen_before, frozen_fingerprint_after=frozen_after, budget_status='incomplete_time_cap' if incomplete else 'completed',
            runtime_seconds=time.monotonic()-started, selection='development point MSE only',
            executed_epochs=sum(h['completed'] for h in history), trainable_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
            actual_hidden_size=model.hidden_size if phi4 else cfg['hidden'], micro_batch=1 if phi4 else cfg['batch'],
            gradient_accumulation=cfg['batch'] if phi4 else 1, hard_training_wall_cap_seconds=1800 if phi4 else None)


def restore(model, checkpoint, phi4=False):
    model.head.variance_floor = checkpoint['config']['variance_floor']
    result = model.load_state_dict(checkpoint['model'], strict=not phi4)
    if phi4 and (result.unexpected_keys or any(not n.startswith('backbone.') for n in result.missing_keys)):
        raise ValueError('Checkpoint missing trainable state')
    return model


def load_phi4(weights, data):
    from scripts.gpu_probe import require_launcher_lock
    require_launcher_lock()
    from transformers import Phi3Model, BitsAndBytesConfig
    from .phi4_model import Phi4ForecastModel
    weights = Path(weights); manifest = json.loads((weights/'download-manifest.json').read_text())
    expected = {'config.json','model.safetensors.index.json'} | {f'model-{i:05d}-of-00006.safetensors' for i in range(1,7)}
    if manifest['revision'] != PHI4_REVISION or {e['name'] for e in manifest['files']} != expected:
        raise ValueError('Official frozen Phi4 revision/files required')
    for entry in manifest['files']:
        path = weights/entry['name']
        with path.open('rb') as stream: digest = hashlib.file_digest(stream,'sha256').hexdigest()
        if path.stat().st_size != entry['bytes'] or digest != entry['sha256'] or (entry.get('official_lfs_sha256') and digest != entry['official_lfs_sha256']):
            raise ValueError('Phi4 weights fingerprint mismatch')
    if not torch.cuda.is_bf16_supported(): raise RuntimeError('Phi4 requires BF16 support')
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    backbone = Phi3Model.from_pretrained(weights, local_files_only=True, quantization_config=quant,
             device_map={'':0}, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation='sdpa')
    return Phi4ForecastModel(backbone, n_features=data['features'].shape[3], n_assets=1,
             output_mode='mean_variance', initial_variance=initial_variance(data))


def calibration_factor(data, mu, sigma):
    partition = data['partitions']['calibration']; rows = partition['indices']; result = []
    for h in range(len(HORIZONS)):
        valid = partition['valid'][rows, 0, h].numpy()
        residual = data['targets'][rows,0,h].numpy()[valid]-mu[:,0,h][valid]
        result.append(max(float(np.quantile(np.abs(residual)/sigma[:,0,h][valid], .8)/Z80), 1e-6))
    return np.array(result)


def prediction_records(data, mu, sigma, model_id, factors=None):
    partition = data['partitions']['validation']; indices = partition['indices']; records = []
    for j, idx in enumerate(indices):
        for h, horizon in enumerate(HORIZONS):
            if not partition['valid'][idx,0,h]: continue
            for mode in (('raw','calibrated') if factors is not None else ('raw',)):
                center = float(mu[j,0,h]); sd = float(sigma[j,0,h]*(factors[h] if mode=='calibrated' else 1))
                records.append(dict(asset=ASSETS[0], horizon=horizon, origin_timestamp=int(data['timestamps'][idx]),
                   forecast_timestamp=int(data['times'][idx]), label_endpoint=int(data['endpoints'][idx,h]),
                   label_available=int(data['available'][idx,h]), center=center, mean=center, sigma=sd,
                   lower=center-Z80*sd, upper=center+Z80*sd, target=float(data['targets'][idx,0,h]),
                   label_valid=True, model_id=f'{model_id}-seed7-{mode}', mode=mode, dataset_id=data['data_version'],
                   fit_cutoff=DEV_CUTOFF, training_cutoff=TRAIN_CUTOFF, split_id='validation-2025H1', seed=7))
    return records


def compare_records(records):
    """Strict common-event comparison; Gaussian NLL only for Gaussian forecasts."""
    from .learned_eval import event_scores, moving_block_bootstrap, METRICS
    groups = {}
    for row in records:
        if (row['asset'] != ASSETS[0] or row['horizon'] not in HORIZONS or not row['label_valid'] or
            not TRAIN_CUTOFF <= row['forecast_timestamp'] < VALIDATION_CUTOFF or
            row['label_endpoint'] >= VALIDATION_CUTOFF or row['label_available'] >= VALIDATION_CUTOFF or
            row['label_endpoint'] != row['origin_timestamp']+row['horizon']*3600 or
            row['label_available'] < row['label_endpoint'] or row['origin_timestamp'] > row['forecast_timestamp'] or
            row['fit_cutoff'] != DEV_CUTOFF or row['training_cutoff'] != TRAIN_CUTOFF):
            raise ValueError('Invalid matched validation event')
        key = (row['forecast_timestamp'],row['horizon']); group = groups.setdefault(row['model_id'],{})
        if key in group: raise ValueError('Duplicate model event')
        group[key] = row
    if not {'ridge','zero_return','trailing_volatility'} <= groups.keys():
        raise ValueError('Saved baseline groups required')
    keys = sorted(next(iter(groups.values())))
    if not keys or any(set(g) != set(keys) for g in groups.values()): raise ValueError('Mismatched validation events')
    times = np.array(sorted({k[0] for k in keys})); ordered = [(int(t),h) for t in times for h in HORIZONS]
    if set(ordered) != set(keys): raise ValueError('Incomplete three-horizon origin')
    reference = next(iter(groups.values())); datasets = {r['dataset_id'] for g in groups.values() for r in g.values()}
    if len(datasets) != 1: raise ValueError('Dataset mismatch')
    metrics = {}; scores = {}; errors = {}
    for model, rows in groups.items():
        if any(rows[k]['target'] != reference[k]['target'] for k in ordered): raise ValueError('Target mismatch')
        values = np.array([[rows[k][f] for f in ('target','center','lower','upper')] for k in ordered])
        scores[model] = event_scores(*values.T).reshape(len(times),3,len(METRICS))
        errors[model] = (values[:,0]-values[:,1]).reshape(len(times),3)
        metrics[model] = {}
        gaussian = ['sigma' in rows[k] for k in ordered]
        if any(gaussian) != all(gaussian): raise ValueError('Incomplete Gaussian predictions')
        sigma = np.array([rows[k]['sigma'] for k in ordered]).reshape(len(times),3) if all(gaussian) else None
        if sigma is not None and (not np.isfinite(sigma).all() or (sigma<=0).any()): raise ValueError('Finite positive sigma required')
        for j,h in enumerate(HORIZONS):
            result = dict(n=len(times), **dict(zip(METRICS,scores[model][:,j].mean(axis=0).tolist())), rmse=float(np.sqrt(np.mean(errors[model][:,j]**2))))
            if sigma is not None:
                result.update(mean_sigma=float(sigma[:,j].mean()), gaussian_nll=float(np.mean(.5*np.log(2*np.pi)+np.log(sigma[:,j])+.5*(errors[model][:,j]/sigma[:,j])**2)))
            metrics[model][str(h)] = result
    columns = []; labels = []
    for model in sorted(groups.keys()-{'ridge','zero_return','trailing_volatility'}):
        for baseline in ('ridge','zero_return','trailing_volatility'):
            for j,h in enumerate(HORIZONS):
                for name, delta in [('mae',np.abs(errors[model][:,j])-np.abs(errors[baseline][:,j])),
                                    ('mse',errors[model][:,j]**2-errors[baseline][:,j]**2),
                                    ('quantile_loss',scores[model][:,j,4]-scores[baseline][:,j,4])]:
                    labels.append(f'{model}-minus-{baseline}:{h}:{name}'); columns.append(delta)
    bootstrap = moving_block_bootstrap(np.stack(columns,axis=1),times) if columns else None
    return dict(eligible_origins=len(times), eligible_origin_timestamps=times.tolist(), common_events=len(keys), metrics=metrics,
         paired={label:dict(estimate=bootstrap['estimate'][i],ci95=bootstrap['ci95'][i]) for i,label in enumerate(labels)},
         bootstrap={k:v for k,v in bootstrap.items() if k not in ('estimate','ci95')} if bootstrap else None,
         dataset_id=next(iter(datasets)), final_holdout_evaluated=False, uncertainty_surrogate_is_gaussian_nll=False)


def require_data_approval(data, baseline_path, task_id='ltc-real-cache-baselines', state_dir=None,
                          router_config=None):
    """Use signed existing router review, bound to reviewed dataset/prediction hashes."""
    from .task_router import Router
    from .routing_policy import load_config
    router = Router(config=load_config(router_config) if router_config is not None else None,
                    state_dir=state_dir)
    status = router.status(task_id)
    if not status['independently_approved']:
        raise RuntimeError('Independent data audit approval required: ' + task_id)
    # Router.status authenticates the ledger and current reviewed snapshots. Read
    # the same signed task's reviewed evidence to bind approval to these artifacts.
    with router._transaction() as state:
        entry = state['tasks'][task_id]
        if not router._approved(entry):
            raise RuntimeError('Data approval invalidated')
        worktree = Path(entry['task']['worktree'])
        texts = [(worktree/name).read_text() for name in entry['approval']['snapshot']
                 if name.endswith(('.md','.json'))]
    evidence = '\n'.join(texts)
    digest = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    if data['data_version'] not in evidence or digest not in evidence:
        raise RuntimeError('Reviewed data/prediction fingerprints do not match')
    manifest_path = baseline_path.parent/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['data_version'] != data['data_version']:
        raise RuntimeError('Baseline provenance dataset mismatch')
    for name in ('coinbase.py','real_features.py','real_baselines.py','ltc_pilot.py'):
        source = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        if manifest['source_sha256'].get(name) != source:
            raise RuntimeError('Data/baseline source changed since evidence: ' + name)
    return dict(task_id=task_id, status=status['status'], independently_approved=True,
                data_version=data['data_version'], baseline_sha256=digest)


def run(cache, output, baseline_predictions, variant='small', weights=None, calibrate=False,
        data_task_id='ltc-real-cache-baselines', router_state_dir=None, router_config=None):
    root = Path(output); root.mkdir(parents=True,exist_ok=False); started = time.monotonic()
    try:
        if variant not in ('small','phi4'): raise ValueError('variant must be small or phi4')
        phi4 = variant=='phi4'; device = 'cuda' if phi4 else 'cpu'
        if phi4:
            from scripts.gpu_probe import require_launcher_lock
            require_launcher_lock()
        arrays, audit = load_verified(cache, root/'audit.json')
        baseline_path = Path(baseline_predictions)
        baselines = [json.loads(line) for line in baseline_path.read_text().splitlines() if line.strip()]
        # Validate existing saved baseline chronology before spending fit budget.
        baseline_evaluation = compare_records(baselines)
        data_approval = require_data_approval(dict(data_version=arrays.data_version),baseline_path,data_task_id,router_state_dir,router_config)
        data = prepare_data(arrays)
        expected = data['times'][data['partitions']['validation']['indices']].tolist()
        if baseline_evaluation['eligible_origin_timestamps'] != expected or baseline_evaluation['dataset_id'] != data['data_version']:
            raise ValueError('Saved baseline dataset/origins differ from prepared data')
        torch.manual_seed(SEED)
        model = load_phi4(weights,data) if phi4 else None
        model,state,training = fit(data,model,device,phi4)
        factors = None
        if calibrate:
            factors = calibration_factor(data,*predict(model,data,data['partitions']['calibration']['indices'],device,phi4))
        validation = data['partitions']['validation']['indices']; mu,sigma = predict(model,data,validation,device,phi4)
        state.update(calibration_factors=factors, variant=variant, splits={n:dict(start=s,cutoff=c) for n,s,c in PARTITIONS},
                     phi4_revision=PHI4_REVISION if phi4 else None, phi4_token_convention=PHI4_TOKEN_CONVENTION if phi4 else None)
        torch.save(state, root/'checkpoint.pt')
        if phi4:
            from .phi4_model import Phi4ForecastModel
            reloaded = Phi4ForecastModel(model.backbone,n_features=data['features'].shape[3],n_assets=1,output_mode='mean_variance').to(device)
        else:
            from .learned_model import NumericalAttentionModel
            reloaded = NumericalAttentionModel(n_scales=data['features'].shape[2],n_features=data['features'].shape[3],
                        n_assets=1,hidden=state['config']['hidden'],output_mode='mean_variance').to(device)
        restore(reloaded,torch.load(root/'checkpoint.pt',map_location=device,weights_only=False),phi4)
        parity = predict(reloaded,data,validation,device,phi4)
        atol = 1e-4 if phi4 else 1e-6
        if not all(np.allclose(p,q,rtol=0,atol=atol) for p,q in zip((mu,sigma),parity)): raise RuntimeError('Checkpoint parity failure')
        records = prediction_records(data,mu,sigma,variant,factors); _records(root/'predictions.jsonl',records)
        _write(root/'evaluation.json',compare_records(baselines+records))
        manifest = dict(training=training, audit=audit, data_approval=data_approval, data_version=data['data_version'], source_data=data['metadata'],
           target_scales=data['scales'].tolist(), calibration_factors=factors.tolist() if factors is not None else None,
           source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in
               ('ltc_mean_variance.py','mean_variance.py','learned_model.py','phi4_model.py','learned_train.py','ltc_pilot.py')},
           baseline_predictions=str(baseline_path), baseline_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
           prediction_sha256=hashlib.sha256((root/'predictions.jsonl').read_bytes()).hexdigest(),
           checkpoint_parity_atol=atol, variant=variant, device=device, torch=torch.__version__,
           phi4_revision=PHI4_REVISION if phi4 else None, phi4_token_convention=PHI4_TOKEN_CONVENTION if phi4 else None,
           quantization=dict(load_in_4bit=True,quant_type='nf4',double_quant=True,compute_dtype='bfloat16') if phi4 else None,
           final_holdout_evaluated=False,
           promotion='unreviewed; independent QA required', runtime_seconds=time.monotonic()-started)
        _write(root/'manifest.json',manifest); return manifest
    except Exception as error:
        _write(root/'failure.json',dict(error=str(error),type=type(error).__name__,budget_status=getattr(error,'budget_status',None),runtime_seconds=time.monotonic()-started,final_holdout_evaluated=False)); raise


def synthetic_probe(output, weights=None, model=None, device='cuda'):
    """One systems-owned synthetic LTC optimizer step; never a data fit or skill result."""
    if str(device).startswith('cuda'):
        from scripts.gpu_probe import require_launcher_lock
        require_launcher_lock()
    root = Path(output); root.mkdir(parents=True,exist_ok=False); started = time.monotonic()
    torch.manual_seed(SEED); torch.set_num_threads(1)
    gpu = str(device).startswith('cuda')
    def snapshot():
        if gpu:
            from scripts.phi4_probe import memory
            return memory()
        import resource
        return dict(host_max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, device='cpu', cuda_queried=False)
    def timed_start():
        if gpu: torch.cuda.synchronize()
        return time.monotonic()
    def elapsed(start):
        if gpu: torch.cuda.synchronize()
        return time.monotonic()-start
    initial_memory = snapshot()
    if gpu: torch.cuda.reset_peak_memory_stats()
    features = torch.randn(8,1,3,10); targets = torch.randn(8,1,3)
    data = dict(features=features, missingness=torch.zeros_like(features,dtype=torch.bool),
        targets=targets, scales=np.array([.03,.06,.15]),
        partitions={'fit':dict(indices=np.arange(8),valid=torch.ones_like(targets,dtype=torch.bool))})
    try:
        load_started = timed_start(); supplied_model = model is not None
        if model is None: model = load_phi4(weights,data)
        model = model.to(device); model.eval()
        load_seconds = elapsed(load_started); loaded_memory = snapshot()
        load_peak = dict(allocated_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved()) if gpu else None
        quantized = []
        for name,module in model.backbone.named_modules():
            if type(module).__name__ == 'Linear4bit':
                state = getattr(module.weight,'quant_state',None)
                quantized.append(dict(name=name,compute_dtype=str(getattr(module,'compute_dtype',None)),
                    quant_type=getattr(state,'quant_type',None),blocksize=getattr(state,'blocksize',None),
                    nested_state=getattr(state,'state2',None) is not None))
        if gpu and not quantized: raise RuntimeError('Loaded backbone has no observed NF4 modules')
        if gpu and any(e['quant_type']!='nf4' or e['compute_dtype']!='torch.bfloat16' or not e['nested_state'] for e in quantized):
            raise RuntimeError('Observed backbone quantization disagrees with frozen NF4/BF16 preset')
        before = frozen_fingerprint(model.backbone)
        trainable = {n:p for n,p in model.named_parameters() if p.requires_grad}
        prior = {n:p.detach().clone() for n,p in trainable.items()}
        optimizer = torch.optim.Adam(trainable.values(),lr=.001,weight_decay=.0001)
        scale = torch.as_tensor(data['scales'],dtype=torch.float32,device=device)
        before_step_memory = snapshot()
        if gpu: torch.cuda.reset_peak_memory_stats()
        step_started = timed_start(); forward_started = step_started
        mu,rho = _forward(model,data,[0],device,True)
        loss = mean_variance_loss(mu,rho,data['targets'][[0]].to(device)/scale,
                                   torch.ones_like(mu,dtype=torch.bool),variance_floor=model.head.variance_floor)
        forward_seconds = elapsed(forward_started); backward_started = timed_start()
        loss['total'].backward()
        backward_seconds = elapsed(backward_started)
        gradients = {n:float(p.grad.norm()) if p.grad is not None else None for n,p in trainable.items()}
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable.values()):
            raise RuntimeError('Missing/nonfinite probe gradients')
        families = ('encoder.','head.mean_head.','head.variance_head.')
        if not all(any(v is not None and v>0 for n,v in gradients.items() if n.startswith(prefix)) for prefix in families):
            raise RuntimeError('Missing probe encoder/mean/variance gradient')
        optimizer_started = timed_start(); optimizer.step(); optimizer_seconds = elapsed(optimizer_started)
        step_seconds = elapsed(step_started); after_step_memory = snapshot()
        step_peak = dict(allocated_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved()) if gpu else None
        updates = {n:bool(not torch.equal(p.detach(),prior[n])) for n,p in trainable.items()}
        if not all(any(v for n,v in updates.items() if n.startswith(prefix)) for prefix in families):
            raise RuntimeError('Missing probe encoder/mean/variance update')
        after = frozen_fingerprint(model.backbone)
        if before != after: raise RuntimeError('Frozen probe fingerprint changed')
        checkpoint = dict(model={n:v.detach().cpu().clone() for n,v in model.state_dict().items() if not n.startswith('backbone.')},
            target_scales=data['scales'], config=dict(PRESET), output_mode='mean_variance',
            phi4_revision=PHI4_REVISION, phi4_token_convention=PHI4_TOKEN_CONVENTION, synthetic=True)
        torch.save(checkpoint,root/'checkpoint.pt')
        prediction = predict(model,data,np.array([0]),device,True)
        from .phi4_model import Phi4ForecastModel
        clone = Phi4ForecastModel(model.backbone,n_features=10,n_assets=1,output_mode='mean_variance').to(device)
        restore(clone,torch.load(root/'checkpoint.pt',map_location=device,weights_only=False),True)
        parity = predict(clone,data,np.array([0]),device,True)
        atol = 1e-4 if str(device).startswith('cuda') else 1e-6
        if not all(np.allclose(a,b,rtol=0,atol=atol) for a,b in zip(prediction,parity)):
            raise RuntimeError('Synthetic probe checkpoint parity failure')
        result = dict(synthetic=True, optimizer_steps=1, assets=list(ASSETS), horizons=list(HORIZONS),
           target_scales=data['scales'].tolist(), target_scale_policy='fixed synthetic diagnostic only; no real-data fit',
           loss={k:float(v.detach()) for k,v in loss.items()}, gradients=gradients, updates=updates,
           frozen_fingerprint_before=before, frozen_fingerprint_after=after, checkpoint_parity_atol=atol,
           phi4_revision=PHI4_REVISION, phi4_token_convention=PHI4_TOKEN_CONVENTION,
           device=device, backbone_class=type(model.backbone).__name__, real_targets_used=False,
           model_supplied_by_test=supplied_model, load_seconds=load_seconds, forward_seconds=forward_seconds,
           backward_seconds=backward_seconds, optimizer_seconds=optimizer_seconds, optimizer_step_wall_seconds=step_seconds,
           load_peak_gpu_memory=load_peak, step_peak_gpu_memory=step_peak,
           overall_peak_gpu_memory=dict(allocated_bytes=max(load_peak['allocated_bytes'],torch.cuda.max_memory_allocated()),
              reserved_bytes=max(load_peak['reserved_bytes'],torch.cuda.max_memory_reserved())) if gpu else None,
           memory_snapshots=dict(initial=initial_memory,loaded=loaded_memory,before_step=before_step_memory,after_step=after_step_memory,final=snapshot()),
           observed_quantization=dict(module_count=len(quantized),modules=quantized),
           backbone_config=model.backbone.config.to_dict() if hasattr(model.backbone.config,'to_dict') else vars(model.backbone.config),
           runtime_meaning='probe entry through loading, fingerprinting, one step and checkpoint parity; excludes JSON write',
           final_holdout_evaluated=False, predictive_performance_claim=False, runtime_seconds=time.monotonic()-started,
           source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              for name in ('ltc_mean_variance.py','mean_variance.py','phi4_model.py')})
        _write(root/'probe.json',result); return result
    except Exception as error:
        _write(root/'failure.json',dict(error=str(error),type=type(error).__name__,synthetic=True,
               real_targets_used=False,runtime_seconds=time.monotonic()-started)); raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache'); parser.add_argument('--output',required=True)
    parser.add_argument('--baseline-predictions'); parser.add_argument('--variant',choices=('small','phi4'),default='small')
    parser.add_argument('--probe',action='store_true',help='systems-only synthetic one-step locked Phi4 diagnostic')
    parser.add_argument('--weights'); parser.add_argument('--calibrate',action='store_true')
    parser.add_argument('--data-task-id',default='ltc-real-cache-baselines'); parser.add_argument('--router-state-dir')
    parser.add_argument('--router-config',help='router configuration used for the signed data approval')
    args = parser.parse_args()
    if args.probe:
        if not args.weights: parser.error('--probe requires --weights')
        print(json.dumps(synthetic_probe(args.output,args.weights))); return
    if not args.cache or not args.baseline_predictions: parser.error('fitting requires --cache and --baseline-predictions')
    result = run(args.cache,args.output,args.baseline_predictions,args.variant,args.weights,args.calibrate,args.data_task_id,args.router_state_dir,args.router_config)
    print(json.dumps(dict(output=args.output,variant=result['variant'],budget_status=result['training']['budget_status'])))

if __name__ == '__main__': main()
