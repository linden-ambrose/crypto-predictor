"""Read-only cached target audit and explicit common-truth forecast comparison."""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
from numbers import Integral
from pathlib import Path

import numpy as np

from .highres_contracts import ASSET, HORIZONS, LATENCY_SECONDS, PARTITIONS

VALIDATION_BEGIN, VALIDATION_END = PARTITIONS[-1][1:]
ALPHA = .2


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(1024*1024):
            digest.update(chunk)
    return digest.hexdigest()


def _target_hash(values):
    return hashlib.sha256(np.asarray(values,dtype='<f4').tobytes()).hexdigest()


def _page(cache, manifest, opening):
    page = next(p for p in manifest['pages'] if p['start_open'] <= opening < p['end_open_exclusive'])
    rows = json.loads((Path(cache)/page['raw_file']).read_text())
    raw = next((row for row in rows if row[0] == opening), None)
    return dict(raw_file=page['raw_file'], sha256=page['sha256'],
        requested_at=page.get('requested_at'), received_at=page.get('received_at'),
        raw_candle=raw, page_start=page['start_open'], page_end_exclusive=page['end_open_exclusive'])


def _common(store):
    origins = np.asarray(store['origins'])
    return np.flatnonzero((origins >= VALIDATION_BEGIN) & (origins < VALIDATION_END)
                         & np.asarray(store['validlabels']).all(axis=1))


def _audit_loaded(opens, candles, hourly_manifest, grid, store, hourly_cache=None, five_cache=None):
    rows = _common(store)
    if not len(rows):
        raise ValueError('No fully matured common validation origins')
    times = np.asarray(store['origins'][rows])
    hc = opens + 3600
    fc = grid.open_seconds + 300
    a = np.searchsorted(hc,times)
    b = np.searchsorted(fc,times)
    if (np.any(a >= len(hc)) or np.any(b >= len(fc)) or not np.array_equal(hc[a],times)
            or not np.array_equal(fc[b],times)):
        raise ValueError('Origin close-time alignment failure')
    old = np.empty((len(rows),len(HORIZONS)))
    canonical = np.empty_like(old)
    by_horizon = {}
    cases = []
    for j,horizon in enumerate(HORIZONS):
        ae,be = a+horizon,b+horizon*12
        endpoints = times+horizon*3600
        if (np.any(ae >= len(hc)) or np.any(be >= len(fc)) or not np.array_equal(hc[ae],endpoints)
                or not np.array_equal(fc[be],endpoints) or np.any(endpoints >= VALIDATION_END)
                or not np.array_equal(store['label_endpoints'][rows,j],endpoints)):
            raise ValueError('Exact endpoint alignment/maturity failure')
        hp,hq = candles[a,0,3],candles[ae,0,3]
        fp,fq = grid.candles[b,3],grid.candles[be,3]
        if not all(np.all(np.isfinite(x) & (x>0)) for x in (hp,hq,fp,fq)):
            raise ValueError('Missing or invalid common endpoint price')
        old[:,j] = np.log(hq/hp)
        canonical[:,j] = np.log(fq)-np.log(fp)
        stored_error = np.abs(canonical[:,j]-store['targets'][rows,j])
        if np.max(stored_error) > 1e-12:
            raise ValueError('Stored canonical target disagrees with verified exact five-minute endpoints')
        delta = canonical[:,j]-old[:,j]
        rounded = old[:,j].astype(np.float32).astype(np.float64)
        by_horizon[str(horizon)] = dict(count=len(rows),
            raw_source_max_abs_delta=float(np.max(abs(delta))),
            raw_source_different_gt_1e12=int(np.sum(abs(delta)>1e-12)),
            raw_source_meaningful_gt_1e6=int(np.sum(abs(delta)>1e-6)),
            legacy_float32_rounding_max_abs=float(np.max(abs(rounded-old[:,j]))),
            canonical_vs_legacy_float32_max_abs_delta=float(np.max(abs(canonical[:,j]-rounded))),
            stored_canonical_max_abs_error=float(stored_error.max()),
            origin_price_differences=int(np.sum(hp!=fp)),endpoint_price_differences=int(np.sum(hq!=fq)))
        selected = list(np.argsort(-abs(delta),kind='stable')[:3])
        selected += list(np.flatnonzero(abs(delta)>1e-6)[:2])
        for k in dict.fromkeys(selected):
            case = dict(horizon=horizon, origin=int(times[k]), endpoint=int(endpoints[k]),
                hourly_target=float(old[k,j]), hourly_stored_float32_target=float(rounded[k]),
                canonical_target=float(canonical[k,j]), canonical_minus_hourly=float(delta[k]),prices={})
            for name,t,hi,fi in (('origin',times[k],a[k],b[k]),('endpoint',endpoints[k],ae[k],be[k])):
                hour_start = np.searchsorted(fc,t-3600,side='right')
                hourly_five = grid.candles[hour_start:fi+1,3]
                detail = dict(close_time=int(t), hourly_open=int(opens[hi]),five_open=int(grid.open_seconds[fi]),
                    hourly_close=float(candles[hi,0,3]),five_close=float(grid.candles[fi,3]),
                    five_candles_in_hour=len(hourly_five),five_available_in_hour=int(np.isfinite(hourly_five).sum()),
                    five_hour_closes=[None if not np.isfinite(v) else float(v) for v in hourly_five],
                    adjacent_five_close_times=fc[max(0,fi-1):fi+2].tolist(),
                    adjacent_five_close_prices=[None if not np.isfinite(v) else float(v) for v in grid.candles[max(0,fi-1):fi+2,3]])
                if hourly_cache is not None:
                    detail['hourly_provenance'] = _page(hourly_cache,hourly_manifest,int(opens[hi]))
                    detail['five_provenance'] = _page(five_cache,grid.metadata,int(grid.open_seconds[fi]))
                case['prices'][name] = detail
            cases.append(case)
    if store['metadata']['data_version'] != grid.data_version:
        raise ValueError('Feature store/source five-minute version mismatch')
    report = dict(status='PASS', local_correctness_defect=False,
        explanation='Exact close timestamps and endpoint formulas match. Different verified raw hourly/five-minute closes cause the target differences; float32 rounding is separately quantified.',
        remaining_limits=['The upstream cause of cross-granularity closes and differently dated snapshots is unresolved; neither cache establishes a unique exchange trade-level truth.',
                          'Publication latency is an assumed 60 seconds, not measured historical availability.',
                          'Audit PASS is correctness evidence; independent QA and overseer approval are still required.'],
        canonical_policy='Use verified five-minute exact T and T+h closes for every model; retain old targets and unchanged forecasts. No averaging, filling, or rebasing.',
        common_origins=len(rows), common_cells=len(rows)*len(HORIZONS), common_origin_timestamps=times.tolist(),
        by_horizon=by_horizon, bounded_cases=cases,
        hourly_data_version=hourly_manifest['data_version'],five_data_version=grid.data_version,
        canonical_data_hash=store['metadata']['data_hash'],layout_hash=store['metadata']['layout_hash'],
        preprocessing_hash=store['metadata']['preprocessing_hash'],
        legacy_targets_float32_sha256=_target_hash(old),
        hourly_statistics=hourly_manifest['statistics'],five_statistics=grid.metadata['statistics'],
        target_selection='validation only, all three exact endpoints valid and strictly before partition end',
        final_holdout_evaluated=False)
    return report


def audit_cached_targets(hourly_cache, five_cache, store_path, output_dir):
    """Verify cached sources, audit endpoint disagreement, and save bounded evidence."""
    from .coinbase import load_candles
    from .coinbase_highres import load_grid
    from .highres_features import load_store
    output = Path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    if (output/'alignment.json').exists():
        raise FileExistsError('Do not overwrite an existing alignment audit')
    try:
        opens,candles,manifest = load_candles(hourly_cache,assets=(ASSET,))
        grid = load_grid(five_cache)
        store = load_store(store_path)
        report = _audit_loaded(opens,candles,manifest,grid,store,hourly_cache,five_cache)
        report['cache_provenance'] = {name:dict(path=str(Path(path).resolve()),manifest_sha256=_hash(Path(path)/'manifest.json'))
            for name,path in (('hourly',hourly_cache),('five_minute',five_cache))}
        report['feature_store'] = dict(path=str(Path(store_path).resolve()),metadata_sha256=_hash(Path(store_path)/'metadata.json'))
    except (ValueError,OSError,KeyError,IndexError) as error:
        report = dict(status='FAIL', local_correctness_defect=True,explanation=str(error),
            required_action='Block comparison/training; investigate the affected cache, alignment or store without modifying old helpers.',
            final_holdout_evaluated=False)
    report['source_sha256'] = _hash(__file__)
    (output/'alignment.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False))
    return report


def _valid_record(record):
    for field in ('origin_timestamp','forecast_timestamp','label_endpoint','label_available','horizon'):
        value = record[field]
        if isinstance(value,bool) or not isinstance(value,Integral):
            raise ValueError(f'{field} must be a nonboolean integer before timestamp/key conversion')
    t,h = record['origin_timestamp'],record['horizon']
    if (t % 3600 or record.get('asset') != ASSET or h not in HORIZONS or not VALIDATION_BEGIN <= t < VALIDATION_END
            or record.get('split_id') != 'validation-2025H1' or record.get('label_valid') is not True
            or record['forecast_timestamp'] != t+LATENCY_SECONDS
            or record['label_endpoint'] != t+h*3600 or record['label_endpoint'] >= VALIDATION_END
            or record['label_available'] != t+h*3600+LATENCY_SECONDS):
        raise ValueError('Record violates exact validation-only timestamp/availability contract')
    values = [record['center'],record['lower'],record['upper'],record['target']]
    if not all(math.isfinite(v) for v in values) or record['lower'] > record['upper']:
        raise ValueError('Invalid forecast/target values')
    if 'sigma' in record and (not math.isfinite(record['sigma']) or record['sigma'] <= 0):
        raise ValueError('Explicit Gaussian sigma must be finite and positive')
    return int(t),int(h)


def canonical_records(prediction_paths, store, alignment_report):
    """Copy legacy predictions onto audited common truth, preserving source evidence."""
    if isinstance(alignment_report,(str,Path)):
        alignment_report = json.loads(Path(alignment_report).read_text())
    if alignment_report.get('status') != 'PASS':
        raise ValueError('Passing alignment audit required')
    for name in ('data_hash','layout_hash','preprocessing_hash'):
        report_name = 'canonical_data_hash' if name == 'data_hash' else name
        if store['metadata'][name] != alignment_report[report_name]:
            raise ValueError('Alignment audit/store identity mismatch')
    if store['metadata']['data_version'] != alignment_report['five_data_version']:
        raise ValueError('Canonical source version mismatch')
    rows = _common(store)
    origins = np.asarray(store['origins'][rows])
    if origins.tolist() != alignment_report['common_origin_timestamps']:
        raise ValueError('Common origin population changed')
    lookup = {(int(t),int(h)):float(store['targets'][r,j]) for r,t in zip(rows,origins) for j,h in enumerate(HORIZONS)}
    groups = {}
    records = []
    for prediction_path in prediction_paths:
        path = Path(prediction_path)
        digest = _hash(path)
        for line_number,line in enumerate(path.read_text().splitlines(),1):
            if not line.strip():
                continue
            original = json.loads(line)
            key = _valid_record(original)
            if key not in lookup or original['dataset_id'] != alignment_report['hourly_data_version']:
                raise ValueError('Legacy record population/source differs from audit')
            model = original['model_id']
            model_rows = groups.setdefault(model,{})
            if key in model_rows:
                raise ValueError('Duplicate model/origin/horizon record')
            model_rows[key] = original['target']
            record = copy.deepcopy(original)
            record.update(target=lookup[key], original_target=original['target'],
                original_dataset_id=original['dataset_id'], target_dataset_id=alignment_report['five_data_version'],
                comparison_provenance=dict(original_path=str(path.resolve()),original_sha256=digest,
                    original_line=line_number, original_target_source='hourly exact closes, float32 log ratio',
                    canonical_target_source='audited five-minute exact closes, float64 log difference',
                    canonical_data_hash=alignment_report['canonical_data_hash'],layout_hash=alignment_report['layout_hash']))
            if model == 'zero_return':
                if original['center'] != 0:
                    raise ValueError('Saved zero baseline has nonzero forecast')
                record['zero_baseline_recomputed_on_canonical_target'] = True
            records.append(record)
    expected = set(lookup)
    if not groups:
        raise ValueError('No legacy records supplied')
    for model,model_rows in groups.items():
        if set(model_rows) != expected:
            raise ValueError('Models require the identical complete audited common population')
        values = [[model_rows[(int(t),h)] for h in HORIZONS] for t in origins]
        if _target_hash(values) != alignment_report['legacy_targets_float32_sha256']:
            raise ValueError('Saved legacy targets disagree with audited hourly source')
    return records


def _losses(record, target):
    error = record['center']-target
    lo,hi = record['lower'],record['upper']
    result = dict(mae=abs(error),mse=error*error,width=hi-lo,
        coverage=float(lo <= target <= hi),
        interval_score=hi-lo+2/ALPHA*max(lo-target,0)+2/ALPHA*max(target-hi,0))
    if 'sigma' in record:
        sigma = record['sigma']
        result['gaussian_nll'] = .5*math.log(2*math.pi)+math.log(sigma)+.5*(error/sigma)**2
    return result


def _group_records(records):
    groups = {}
    truth = {}
    for record in records:
        key = _valid_record(record)
        model = record['model_id']
        rows = groups.setdefault(model,{})
        if key in rows:
            raise ValueError('Duplicate comparison cell')
        rows[key] = record
        if key in truth and record['target'] != truth[key]:
            raise ValueError('Models must share identical canonical targets')
        truth[key] = record['target']
    if not groups or any(set(rows) != set(truth) for rows in groups.values()):
        raise ValueError('All models must have an identical nonempty comparison population')
    return groups


def metrics(records):
    """Separate canonical/source scores; sigma fields alone declare Gaussian inputs."""
    groups = _group_records(records)
    by_model = {}
    for model,rows in groups.items():
        by_horizon = {}
        for horizon in HORIZONS:
            selected = [r for (t,h),r in sorted(rows.items()) if h == horizon]
            if not selected:
                continue
            if any('sigma' in r for r in selected) != all('sigma' in r for r in selected):
                raise ValueError('Incomplete explicit Gaussian sigma population')
            summary = {}
            for truth_name,target_name in (('canonical_truth','target'),('original_truth','original_target')):
                if not all(target_name in r for r in selected):
                    if truth_name == 'original_truth':
                        continue
                    raise ValueError('Missing canonical target')
                losses = [_losses(r,r[target_name]) for r in selected]
                result = {name:float(np.mean([loss[name] for loss in losses])) for name in losses[0]}
                result['rmse'] = math.sqrt(result.pop('mse'))
                result['n'] = len(selected)
                summary[truth_name] = result
            if all('sigma' in r for r in selected):
                summary['mean_sigma'] = float(np.mean([r['sigma'] for r in selected]))
            if all('variance_floor_saturated' in r for r in selected) and all(r.get('mode') == 'raw' for r in selected):
                summary['raw_variance_floor_saturation_fraction'] = float(np.mean([r['variance_floor_saturated'] for r in selected]))
            by_horizon[str(horizon)] = summary
        by_model[model] = by_horizon
    return dict(by_model=by_model,interval_alpha=ALPHA,gaussian_rule='NLL only for explicit positive sigma; never inferred from intervals',
        original_truth_note='Original target source scores are separate and are not common-truth model comparisons.',final_holdout_evaluated=False)


def paired_block_differences(records,block_hours=336,seed=7,repetitions=1000):
    """Paired chronological cluster bootstrap of common-truth loss differences."""
    if block_hours < 168 or repetitions < 1:
        raise ValueError('Require blocks at least longest horizon and positive repetitions')
    groups = _group_records(records)
    result = {}
    rng = np.random.default_rng(seed)
    for horizon in HORIZONS:
        keys = sorted(k for k in next(iter(groups.values())) if k[1] == horizon)
        if not keys:
            continue
        times = np.array([k[0] for k in keys])
        _,blocks = np.unique((times-times[0])//(block_hours*3600),return_inverse=True)
        sizes = np.bincount(blocks)
        draws = rng.multinomial(len(sizes),np.full(len(sizes),1/len(sizes)),size=repetitions)
        denominators = draws@sizes
        for model,reference in itertools.combinations(sorted(groups),2):
            left = [_losses(groups[model][k],groups[model][k]['target']) for k in keys]
            right = [_losses(groups[reference][k],groups[reference][k]['target']) for k in keys]
            names = ['mae','mse','interval_score']
            if all('gaussian_nll' in x for x in left+right):
                names.append('gaussian_nll')
            summary = {}
            for name in names:
                delta = np.array([a[name]-b[name] for a,b in zip(left,right)])
                sums = np.bincount(blocks,weights=delta)
                samples = (draws@sums)/denominators
                summary[name] = dict(estimate=float(delta.mean()),ci95=np.quantile(samples,[.025,.975]).tolist())
            result[f'{model}-minus-{reference}:{horizon}'] = summary
    return dict(paired=result,block_hours=block_hours,seed=seed,repetitions=repetitions,
        method='paired nonoverlapping UTC-time cluster bootstrap; unequal final block weighted by sampled cell counts',
        uncertainty_limit='Few blocks and one training seed; sensitivity at 168h does not remove overlapping-outcome dependence.',final_holdout_evaluated=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hourly-cache',required=True)
    parser.add_argument('--five-cache',required=True)
    parser.add_argument('--store',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--prediction-path',action='append',default=[])
    args = parser.parse_args()
    report = audit_cached_targets(args.hourly_cache,args.five_cache,args.store,args.output)
    if report['status'] != 'PASS':
        raise SystemExit(report['explanation'])
    if args.prediction_path:
        from .highres_features import load_store
        records = canonical_records(args.prediction_path,load_store(args.store),report)
        output = Path(args.output)
        (output/'canonical-legacy-predictions.jsonl').write_text(''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in records))
        (output/'legacy-metrics.json').write_text(json.dumps(metrics(records),indent=2,sort_keys=True,allow_nan=False))
    print(json.dumps(dict(status=report['status'],common_origins=report['common_origins'],by_horizon=report['by_horizon']),indent=2))


if __name__ == '__main__':
    main()
