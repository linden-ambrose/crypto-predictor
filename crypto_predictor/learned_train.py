"""Prespecified chronology-safe small attention fits; systems-only GPU runs."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np
import torch
from .experiment_contracts import SEEDS, DEV_CUTOFF, FIT_CUTOFF, EPOCH_CAP, PATIENCE
from .pilot_contracts import TRAIN_CUTOFF, VALIDATION_CUTOFF, HORIZONS


def prepare_data(arrays):
    # Never index final holdout data: preserve it for a future frozen selection.
    indices = np.flatnonzero(arrays.forecast_times < VALIDATION_CUTOFF)
    times = arrays.forecast_times[indices]
    features = arrays.features[indices].astype(np.float64)
    missing = arrays.missingness[indices] | ~np.isfinite(features)
    targets = arrays.targets[indices].astype(np.float32)
    origin = arrays.origin_valid[indices].astype(bool)
    available = arrays.label_available[indices]
    endpoints = arrays.label_endpoints[indices]
    valid = arrays.label_valid[indices] & origin[:, :, None] & np.isfinite(targets)
    partitions = {}
    for name, start, cutoff in [('fit',0,DEV_CUTOFF), ('dev',DEV_CUTOFF,FIT_CUTOFF),
                                 ('calibration',FIT_CUTOFF,TRAIN_CUTOFF),
                                 ('validation',TRAIN_CUTOFF,VALIDATION_CUTOFF)]:
        rows = (times >= start) & (times < cutoff)
        masks = valid & (available[:,None,:] < cutoff) & (endpoints[:,None,:] < cutoff)
        partitions[name] = {'indices': np.flatnonzero(rows & masks.any(axis=(1,2))), 'valid': masks}
    fit_rows = partitions['fit']['indices']
    if not len(fit_rows): raise ValueError('No matured fit rows')
    # Fit preprocessing only at training timestamps with at least one matured label,
    # and valid origin; missing features remain explicitly masked after scaling.
    observed = ~missing[fit_rows] & origin[fit_rows,:,None,None]
    count = observed.sum(axis=0)
    means = np.divide(np.where(observed,features[fit_rows],0).sum(axis=0),count,
                      out=np.zeros(features.shape[1:]),where=count>0)
    variances = np.divide(np.where(observed,(features[fit_rows]-means)**2,0).sum(axis=0),count,
                          out=np.ones(features.shape[1:]),where=count>0)
    std = np.sqrt(variances)
    std = np.where(std>1e-8,std,1.)
    processed = np.where(missing,0.,(features-means)/std).astype(np.float32)
    fit_valid = partitions['fit']['valid'][fit_rows]
    scale_count = fit_valid.sum(axis=(0,1))
    if (scale_count == 0).any(): raise ValueError('A horizon has no matured training labels')
    scales = np.sqrt(np.where(fit_valid,targets[fit_rows]**2,0).sum(axis=(0,1))/scale_count).clip(1e-4)
    result = dict(features=torch.from_numpy(processed), missingness=torch.from_numpy(missing),
                  targets=torch.from_numpy(targets), origin_valid=torch.from_numpy(origin),
                  partitions=partitions, means=means, std=std, scales=scales,
                  times=times, timestamps=arrays.timestamps[indices], endpoints=endpoints,
                  available=available, volatility=arrays.trailing_volatility[indices],
                  asset_ids=arrays.asset_ids, data_version=arrays.data_version, metadata=arrays.metadata)
    for name, partition in partitions.items():
        if not len(partition['indices']): raise ValueError(f'Empty {name} partition')
        partition['valid'] = torch.from_numpy(partition['valid'])
    return result


def _predict(model,data,indices,device,scales):
    output = [[],[],[]]
    model.eval()
    with torch.no_grad():
        for rows in np.array_split(indices,max(1,(len(indices)+511)//512)):
            values = model(data['features'][rows].to(device),data['missingness'][rows].to(device),
                           asset_valid=data['origin_valid'][rows].to(device))
            for j,value in enumerate(values): output[j].append((value*scales).cpu().numpy())
    return tuple(np.concatenate(o,axis=0) for o in output)


def _fit(data,variant,seed,device):
    from .learned_model import NumericalAttentionModel, quantile_loss
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.startswith('cuda'): torch.cuda.manual_seed_all(seed); torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(1)
    model = NumericalAttentionModel(n_scales=data['features'].shape[2],n_features=data['features'].shape[3],
                                    n_assets=len(data['asset_ids']),variant=variant).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001)
    scale = torch.tensor(data['scales'],dtype=torch.float32,device=device)
    # Models predict normalized quantiles; loss uses unit scales since y is normalized.
    fit = data['partitions']['fit']; dev = data['partitions']['dev']
    best = float('inf'); state = None; patience = 0; history = []; started=time.monotonic()
    first_gradient = None
    for epoch in range(EPOCH_CAP):
        model.train(); rows=np.random.default_rng(seed+epoch).permutation(fit['indices'])
        train_losses=[]
        for offset in range(0,len(rows),256):
            r=rows[offset:offset+256]
            out=model(data['features'][r].to(device),data['missingness'][r].to(device),
                      asset_valid=data['origin_valid'][r].to(device))
            loss=quantile_loss(*out,data['targets'][r].to(device)/scale,fit['valid'][r].to(device),torch.ones_like(scale))
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            optimizer.zero_grad();loss.backward()
            grads=[p.grad for p in model.parameters() if p.requires_grad]
            if not all(g is not None and torch.isfinite(g).all() for g in grads): raise RuntimeError('Missing/nonfinite gradients')
            if first_gradient is None:
                first_gradient={n:float(p.grad.norm()) for n,p in model.named_parameters() if 'encoder' in n}
                if not first_gradient or not any(v>0 for v in first_gradient.values()): raise RuntimeError('Missing numerical encoder gradients')
            optimizer.step();train_losses.append(float(loss.detach()))
        pred=_predict(model,data,dev['indices'],device,scale)
        devloss=quantile_loss(*(torch.tensor(p) for p in pred),data['targets'][dev['indices']],
                              dev['valid'][dev['indices']],torch.tensor(data['scales'])).item()
        history.append({'epoch':epoch+1,'train_loss':float(np.mean(train_losses)),'dev_loss':devloss})
        if devloss<best-.0001:
            best=devloss;patience=0
            state={'model':copy.deepcopy(model.state_dict()),'optimizer':copy.deepcopy(optimizer.state_dict()),
                   'epoch':epoch+1,'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),
                   'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.startswith('cuda') else None}
        else: patience+=1
        if patience>=PATIENCE: break
    model.load_state_dict(state['model'])
    result={'variant':variant,'seed':seed,'history':history,'best_dev_loss':best,'runtime_seconds':time.monotonic()-started,
            'encoder_first_gradient_norms':first_gradient,'parameter_count':sum(p.numel() for p in model.parameters()),
            'peak_allocated_bytes':torch.cuda.max_memory_allocated() if device.startswith('cuda') else None,
            'peak_reserved_bytes':torch.cuda.max_memory_reserved() if device.startswith('cuda') else None}
    return model,state,result


def run_experiment(cache,output,seeds=SEEDS,device='cuda'):
    from .real_features import build_pilot_arrays
    if device.startswith('cuda'):
        import fcntl
        from .systems import gpu_lock_path
        fd=int(os.environ.get('CRYPTO_GPU_LOCK_FD','-1'))
        if fd<0 or os.fstat(fd).st_ino!=gpu_lock_path().stat().st_ino: raise RuntimeError('GPU launcher required')
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    data=prepare_data(build_pilot_arrays(cache));scale=torch.tensor(data['scales'],dtype=torch.float32,device=device)
    split_summary={name:{'count':len(p['indices']),'valid_counts':p['valid'][p['indices']].sum(dim=(0,1)).tolist(),
                         'first_forecast':int(data['times'][p['indices']].min()),'last_forecast':int(data['times'][p['indices']].max()),
                         'latest_available_label':int(data['available'][p['indices']][p['valid'][p['indices']].numpy().any(axis=1)].max())}
                   for name,p in data['partitions'].items()}
    total_start=time.monotonic()
    for variant in ('independent','joint'):
        for seed in seeds:
            folder=root/f'{variant}-seed{seed}';folder.mkdir()
            try:
                model,state,manifest=_fit(data,variant,seed,device)
                cal=data['partitions']['calibration'];ci=cal['indices'];cp=_predict(model,data,ci,device,scale)
                adjustments=np.zeros((len(data['asset_ids']),len(HORIZONS),2))
                for a in range(len(data['asset_ids'])):
                    for h in range(len(HORIZONS)):
                        mask=cal['valid'][ci,a,h].numpy();y=data['targets'][ci,a,h].numpy()[mask]
                        if not len(y):raise RuntimeError('Empty calibration asset/horizon')
                        adjustments[a,h,0]=np.quantile(y-cp[1][:,a,h][mask],.1)
                        adjustments[a,h,1]=np.quantile(y-cp[2][:,a,h][mask],.9)
                val=data['partitions']['validation'];vi=val['indices'];prediction=_predict(model,data,vi,device,scale)
                state.update({'means':data['means'],'std':data['std'],'scales':data['scales'],'adjustments':adjustments,
                              'data_version':data['data_version'],'variant':variant,'seed':seed,'splits':split_summary})
                torch.save(state,folder/'checkpoint.pt')
                from .learned_model import NumericalAttentionModel
                reloaded=NumericalAttentionModel(n_scales=data['features'].shape[2],n_features=data['features'].shape[3],n_assets=len(data['asset_ids']),variant=variant).to(device)
                reloaded.load_state_dict(torch.load(folder/'checkpoint.pt',map_location=device,weights_only=False)['model'])
                parity=_predict(reloaded,data,vi[:256],device,scale)
                if not all(np.allclose(p[:256],q,rtol=0,atol=1e-6) for p,q in zip(prediction,parity)):raise RuntimeError('Checkpoint parity failure')
                with (folder/'predictions.jsonl').open('w') as stream:
                    for j,idx in enumerate(vi):
                        for a,asset in enumerate(data['asset_ids']):
                            for h,horizon in enumerate(HORIZONS):
                                if not val['valid'][idx,a,h] or not np.isfinite(data['volatility'][idx,a]):continue
                                median,lower,upper=[float(p[j,a,h]) for p in prediction]
                                for calibration in ('raw','calibrated'):
                                    lo=min(lower+adjustments[a,h,0],median) if calibration=='calibrated' else lower
                                    hi=max(upper+adjustments[a,h,1],median) if calibration=='calibrated' else upper
                                    record=dict(asset=asset,horizon=horizon,origin_timestamp=int(data['timestamps'][idx]),
                                                forecast_timestamp=int(data['times'][idx]),center=median,lower=lo,upper=hi,
                                                target=float(data['targets'][idx,a,h]),label_endpoint=int(data['endpoints'][idx,h]),
                                                label_available=int(data['available'][idx,h]),variant=variant,seed=seed,calibration=calibration,mode=calibration,label_valid=True,
                                                model_id=f'{variant}-seed{seed}-{calibration}',dataset_id=data['data_version'],
                                                split_id='validation-2025H1',training_cutoff=TRAIN_CUTOFF,fit_cutoff=DEV_CUTOFF)
                                    stream.write(json.dumps(record,allow_nan=False)+'\n')
                manifest.update({'splits':split_summary,'data_version':data['data_version'],'source_data':data['metadata'],
                                 'checkpoint_parity_atol':1e-6,'final_holdout_evaluated':False,'device':device,
                                 'torch':torch.__version__,'python':sys.version,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                                 'git_dirty':bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip()),
                                 'config':{'lr':.001,'weight_decay':.0001,'batch':256,'epoch_cap':12,'patience':3,'min_improvement':.0001},
                                 'source_hashes':{name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ['learned_train.py','learned_model.py']},
                                 'promotion':'unreviewed; validation research only','failure':None})
                (folder/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
                print(json.dumps({'completed':str(folder),'best_dev_loss':manifest['best_dev_loss'],'runtime':manifest['runtime_seconds']}),flush=True)
                del model,reloaded,state
                if device.startswith('cuda'):torch.cuda.empty_cache()
                if time.monotonic()-total_start>900: raise RuntimeError('15-minute GPU fit budget exhausted')
            except Exception as error:
                (folder/'failure.json').write_text(json.dumps({'error':str(error),'seed':seed,'variant':variant},indent=2)+'\n')
                raise


def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');a=p.parse_args()
    run_experiment(a.cache,a.output,device=a.device)

if __name__=='__main__':main()
