"""Matched validation metrics and calendar-time paired moving-block uncertainty."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .experiment_contracts import SEEDS
from .pilot_contracts import ASSETS, HORIZONS, TRAIN_CUTOFF, VALIDATION_CUTOFF

METRICS = ('mae','pinball_0.1','pinball_0.5','pinball_0.9','quantile_loss',
           'interval_score','coverage','width')


def event_scores(target, center, lower, upper):
    """Original log-return units; baseline mean centers scored at .5 descriptively."""
    y,c,l,u = (np.asarray(x,dtype=np.float64) for x in (target,center,lower,upper))
    if not all(np.isfinite(x).all() for x in (y,c,l,u)) or np.any(l>c) or np.any(c>u):
        raise ValueError('Require finite ordered lower <= center <= upper')
    pinballs=[]
    for q,prediction in ((.1,l),(.5,c),(.9,u)):
        residual=y-prediction
        pinballs.append(np.maximum(q*residual,(q-1)*residual))
    return np.stack((np.abs(y-c),*pinballs,sum(pinballs)/3,
                     u-l+10*(np.maximum(l-y,0)+np.maximum(y-u,0)),
                     ((y>=l)&(y<=u)).astype(float),u-l),axis=-1)


def moving_block_indices(n_hours,rng,block_hours=336):
    """Non-circular consecutive UTC-hour blocks, uniformly sampled valid starts."""
    if n_hours < block_hours or block_hours<1:
        raise ValueError('Time span must contain at least one full bootstrap block')
    starts=rng.integers(0,n_hours-block_hours+1,size=int(np.ceil(n_hours/block_hours)))
    return (starts[:,None]+np.arange(block_hours)[None,:]).reshape(-1)[:n_hours]


def moving_block_bootstrap(values,timestamps,block_hours=336,draws=1000,seed=2026):
    """Draw shared calendar indices for every comparison; never compress gaps.

    Values [N,K] share one eligible origin, preserving both assets and all
    horizons/models. Missing calendar hours occupy NaN, rather than pulling
    distant origins together. Point estimates average eligible origins.
    """
    values=np.asarray(values,dtype=np.float64)
    times=np.asarray(timestamps,dtype=np.int64)
    if values.ndim==1:
        values=values[:,None]
    if values.ndim!=2 or values.shape[0]!=len(times) or len(times)==0 or not np.isfinite(values).all():
        raise ValueError('Require nonempty finite [origins,comparisons] values')
    if np.any(np.diff(times)<=0) or np.any((times-times[0])%3600):
        raise ValueError('Origins must be increasing and on one UTC hourly grid')
    if draws<1:
        raise ValueError('Bootstrap draw count must be positive')
    n_hours=int((times[-1]-times[0])//3600+1)
    dense=np.full((n_hours,values.shape[1]),np.nan)
    dense[((times-times[0])//3600).astype(int)]=values
    rng=np.random.default_rng(seed)
    samples=np.empty((draws,values.shape[1]))
    for draw in range(draws):
        indices=moving_block_indices(n_hours,rng,block_hours)
        selected=dense[indices]
        valid=np.isfinite(selected[:,0])
        if not valid.any():
            raise ValueError('Bootstrap draw has no eligible origins')
        samples[draw]=selected[valid].mean(axis=0)
    bounds=np.quantile(samples,[.025,.975],axis=0)
    return {'estimate':values.mean(axis=0).tolist(),'ci95':bounds.T.tolist(),
            'block_hours':block_hours,'draws':draws,'seed':seed,
            'method':'non-circular calendar-time moving blocks; shared UTC draw for all rows/models',
            'eligible_origins':len(times),'calendar_hours':n_hours,
            'missing_calendar_hours':n_hours-len(times),
            'nominal_effective_blocks':n_hours/block_hours,
            'warning':'About 13 two-week blocks; dependence may reduce information further; descriptive CIs, not profitability evidence'}


def _read(path):
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _key(row):
    return int(row['forecast_timestamp']),str(row['asset']),int(row['horizon'])


def _check_row(row):
    t,asset,horizon=_key(row)
    if asset not in ASSETS or horizon not in HORIZONS:
        raise ValueError('Unexpected asset or horizon')
    if not TRAIN_CUTOFF<=t<VALIDATION_CUTOFF or int(row['label_available'])>=VALIDATION_CUTOFF:
        raise ValueError('Prediction is outside matured validation; holdout scoring forbidden')
    if not row.get('label_valid',False):
        raise ValueError('Prediction contains invalid label')
    endpoint=int(row['label_endpoint'])
    if endpoint!=int(row['origin_timestamp'])+horizon*3600 or endpoint>int(row['label_available']):
        raise ValueError('Label endpoint/availability mismatch')
    if not int(row['origin_timestamp'])<=t or int(row['training_cutoff'])>TRAIN_CUTOFF:
        raise ValueError('Prediction timing or training cutoff mismatch')
    event_scores(row['target'],row['center'],row['lower'],row['upper'])


def evaluate_runs(run_root,baseline_path,output):
    """Score saved six fits; preserve baseline files and final holdout untouched."""
    root=Path(run_root)
    baseline=Path(baseline_path)
    if baseline.is_dir():
        baseline=baseline/'predictions.jsonl'
    groups={}
    dataset_ids=set()
    paths=[]
    rms_values=[]
    for path in sorted(root.glob('*/predictions.jsonl')):
        paths.append(path)
        manifest_path=path.parent/'manifest.json'
        manifest=json.loads(manifest_path.read_text())
        rms=np.asarray(manifest['scales'],dtype=np.float64)
        if rms.shape!=(len(HORIZONS),) or not np.isfinite(rms).all() or np.any(rms<=0):
            raise ValueError('Invalid fixed training target RMS')
        rms_values.append(rms)
        for row in _read(path):
            _check_row(row)
            variant=row['variant']; seed=int(row['seed']); mode=row.get('mode',row.get('calibration'))
            if variant not in ('joint','independent') or seed not in SEEDS or mode not in ('raw','calibrated'):
                raise ValueError('Unexpected learned variant/seed/mode')
            label=f'{variant}:{seed}:{mode}'
            key=_key(row)
            if key in groups.setdefault(label,{}):
                raise ValueError(f'Duplicate prediction {label} {key}')
            groups[label][key]=row
            dataset_ids.add(row['dataset_id'])
    required={f'{variant}:{seed}:{mode}' for variant in ('independent','joint') for seed in SEEDS for mode in ('raw','calibrated')}
    if set(groups)!=required:
        raise ValueError(f'Missing or extra learned groups: {set(groups)^required}')
    if len(rms_values)!=len(SEEDS)*2 or any(not np.array_equal(rms_values[0],x) for x in rms_values[1:]):
        raise ValueError('The six fits must share exactly fixed training RMS scales')
    target_rms=rms_values[0]
    for row in _read(baseline):
        _check_row(row)
        if row['model_id'] not in ('ridge','zero_return','trailing_volatility'):
            raise ValueError('Unexpected prior baseline')
        label='baseline:'+row['model_id']; key=_key(row)
        if key in groups.setdefault(label,{}):
            raise ValueError(f'Duplicate baseline prediction {label} {key}')
        groups[label][key]=row
        dataset_ids.add(row['dataset_id'])
    if len(dataset_ids)!=1 or any('baseline:'+m not in groups for m in ('ridge','zero_return','trailing_volatility')):
        raise ValueError('Dataset mismatch or missing preserved baseline')
    intersection=set.intersection(*(set(group) for group in groups.values()))
    # A complete common origin carries both assets and all horizons. This keeps
    # identical event weights for all comparisons and purges the long-label tail.
    origins=sorted({key[0] for key in intersection})
    times=np.asarray([t for t in origins if all((t,a,h) in intersection for a in ASSETS for h in HORIZONS)],dtype=np.int64)
    if not len(times):
        raise ValueError('No complete common validation origins')
    keys=[(int(t),a,h) for t in times for a in ASSETS for h in HORIZONS]
    reference=np.asarray([next(iter(groups.values()))[key]['target'] for key in keys],dtype=float)
    score_arrays={}
    metrics={}
    for label,rows in groups.items():
        targets=np.asarray([rows[key]['target'] for key in keys],dtype=float)
        if not np.allclose(targets,reference,rtol=0,atol=1e-10):
            raise ValueError('Aligned models disagree on realized targets')
        predictions=np.asarray([[rows[key][field] for field in ('center','lower','upper')] for key in keys])
        scores=event_scores(targets,*predictions.T).reshape(len(times),len(ASSETS),len(HORIZONS),len(METRICS))
        score_arrays[label]=scores
        metrics[label]={'by_asset_horizon':{},'pooled_horizon':{}}
        for ai,a in enumerate(ASSETS):
            metrics[label]['by_asset_horizon'][a]={}
            for hi,h in enumerate(HORIZONS):
                means=scores[:,ai,hi].mean(axis=0)
                metrics[label]['by_asset_horizon'][a][str(h)]={'n':len(times),**dict(zip(METRICS,means.tolist()))}
        for hi,h in enumerate(HORIZONS):
            means=scores[:,:,hi].mean(axis=(0,1))
            metrics[label]['pooled_horizon'][str(h)]={'n':len(times)*len(ASSETS),**dict(zip(METRICS,means.tolist()))}
    qindex=METRICS.index('quantile_loss')
    averaged={f'{variant}:{mode}':np.mean([score_arrays[f'{variant}:{seed}:{mode}'] for seed in SEEDS],axis=0)
              for variant in ('independent','joint') for mode in ('raw','calibrated')}
    comparisons={}
    for mode in ('raw','calibrated'):
        comparisons[f'joint-minus-independent:{mode}']=(averaged[f'joint:{mode}']-averaged[f'independent:{mode}'])[:,:,:,qindex]
        for variant in ('joint','independent'):
            for model in ('zero_return','trailing_volatility','ridge'):
                comparisons[f'{variant}:{mode}-minus-{model}']=(averaged[f'{variant}:{mode}']-score_arrays['baseline:'+model])[:,:,:,qindex]
    # All descriptive pairwise and per-asset/horizon estimates share the same draw.
    labels=list(comparisons)
    columns=[]; names=[]
    normalized=comparisons['joint-minus-independent:raw']/target_rms[None,None,:]
    columns.append(normalized.mean(axis=(1,2)))
    names.append('joint-minus-independent:raw:training_rms_normalized')
    for label in labels:
        difference=comparisons[label]
        columns.append(difference.mean(axis=(1,2))); names.append(label+':pooled')
        for ai,a in enumerate(ASSETS):
            for hi,h in enumerate(HORIZONS):
                columns.append(difference[:,ai,hi]); names.append(f'{label}:{a}:{h}')
    boot=moving_block_bootstrap(np.stack(columns,axis=1),times)
    paired={name:{'estimate':boot['estimate'][i],'ci95':boot['ci95'][i]} for i,name in enumerate(names)}
    primary=paired['joint-minus-independent:raw:training_rms_normalized']
    seed_differences={str(seed):float(((score_arrays[f'joint:{seed}:raw']-score_arrays[f'independent:{seed}:raw'])[:,:,:,qindex]/target_rms[None,None,:]).mean()) for seed in SEEDS}
    criterion=all(x<0 for x in seed_differences.values()) and primary['ci95'][1]<0
    hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths+[p.parent/'manifest.json' for p in paths]+[baseline]}
    result={'schema_version':1,'dataset_id':next(iter(dataset_ids)),
            'config':{'seeds':list(SEEDS),'block_hours':336,'bootstrap_draws':1000,'bootstrap_seed':2026,'quantiles':[.1,.5,.9],'interval_alpha':.2,'target_rms':target_rms.tolist()},
            'alignment':{'eligible_origins':len(times),'common_events':len(keys),'pairwise_intersection_events':len(intersection),
                         'first_forecast':int(times[0]),'last_forecast':int(times[-1]),
                         'origin_policy':'both assets/all horizons at common matured validation origins',
                         'excluded_events_by_group':{label:len(rows)-len(keys) for label,rows in groups.items()},
                         'original_events_by_group':{label:len(rows) for label,rows in groups.items()}},
            'metrics':metrics,'paired_quantile_loss':paired,
            'primary':{'definition':'mean three seed event LOSSES, divide each horizon by fixed pre-Jul2024 training RMS, then equal assets/horizons/origins; joint minus independent RAW (uncalibrated) normalized quantile loss',
                       'weighting_clarification':'Overseer specified training-RMS weighting before the initial evaluation output was inspected; original-unit pooled results remain descriptive sensitivity',
                       **primary,'seed_differences':seed_differences,'prespecified_value_criterion_met':bool(criterion),
                       'promotion':'no automatic promotion; independent QA and research decision required'},
            'bootstrap':{k:v for k,v in boot.items() if k not in ('estimate','ci95')},
            'input_sha256':hashes,
            'limitations':['One prespecified six-fit experiment, no tuning on validation','About 13 two-week blocks; dependent cumulative targets; descriptive uncertainty',
                           'Prior ridge mean center scored at .5 as a descriptive reference, not a median claim',
                           'Final July-Dec2025 holdout unscored; no executable fills, costs or profitability evaluated']}
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    destination=output/'evaluation.json'
    with destination.open('x') as handle:
        json.dump(result,handle,indent=2,sort_keys=True,allow_nan=False)
        handle.write('\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',required=True); parser.add_argument('--baselines',required=True); parser.add_argument('--output',required=True)
    args=parser.parse_args()
    result=evaluate_runs(args.runs,args.baselines,args.output)
    print(json.dumps({'primary':result['primary'],'alignment':result['alignment'],'bootstrap':result['bootstrap']},indent=2))
