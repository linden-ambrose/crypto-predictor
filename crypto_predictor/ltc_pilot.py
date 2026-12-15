"""Bounded LTC-only CPU research; run artifacts are immutable and holdout unscored."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '1'

import numpy as np
from .experiment_contracts import DEV_CUTOFF, FIT_CUTOFF, EPOCH_CAP, PATIENCE
from .pilot_contracts import HORIZONS, START, TRAIN_CUTOFF, VALIDATION_CUTOFF

ASSETS = ('LTC-USD',)
END = '2026-01-01T00:00:00Z'
CACHE_END = 1767225600
SEED = 7
FIT_START = 1672531200
PARTITIONS = (('fit', FIT_START, DEV_CUTOFF), ('dev', DEV_CUTOFF, FIT_CUTOFF),
              ('calibration', FIT_CUTOFF, TRAIN_CUTOFF),
              ('validation', TRAIN_CUTOFF, VALIDATION_CUTOFF))


def _write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def _records(path, rows):
    with Path(path).open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + '\n')


def audit_arrays(arrays):
    """Fail closed on unsupported coverage before any numerical model fitting."""
    if arrays.asset_ids != ASSETS:
        raise ValueError('LTC-USD must be the sole feature and target asset')
    expected = np.arange(FIT_START + 3600, CACHE_END + 1, 3600)
    times = arrays.timestamps
    if not np.array_equal(times, expected):
        raise ValueError('Full dense Jan2023-Dec2025 hourly coverage is required')
    if arrays.features.shape[1:3] != (1, 3) or arrays.targets.shape[1:] != (1, len(HORIZONS)):
        raise ValueError('Require one asset, three feature scales and three horizons')
    partitions = {}
    blockers = []
    observed_cache = arrays.origin_valid[:, 0]
    if not observed_cache[0] or not observed_cache[-1]:
        blockers.append('Cache first and last candle must be observed')
    for name, start, cutoff in PARTITIONS + (('holdout_availability_only', VALIDATION_CUTOFF, CACHE_END),):
        rows = (arrays.forecast_times >= start) & (arrays.forecast_times < cutoff)
        observed = arrays.origin_valid[rows, 0]
        holdout = name == 'holdout_availability_only'
        valid = None if holdout else (arrays.label_valid[rows, 0] & observed[:, None] &
                 np.isfinite(arrays.targets[rows, 0]) &
                 (arrays.label_available[rows] < cutoff) &
                 (arrays.label_endpoints[rows] < cutoff))
        coverage = float(observed.mean()) if len(observed) else 0.
        counts = None if holdout else valid.sum(axis=0).tolist()
        selected_times = arrays.forecast_times[rows]
        missing_indices = np.flatnonzero(~observed)
        runs = np.split(missing_indices, np.flatnonzero(np.diff(missing_indices) != 1)+1)
        gaps = [dict(start_forecast=int(selected_times[g[0]]), end_forecast=int(selected_times[g[-1]]),
                     hours=len(g)) for g in runs if len(g)]
        boundary_missing = not len(observed) or not observed[0] or not observed[-1]
        maximum_gap = max((g['hours'] for g in gaps), default=0)
        partitions[name] = dict(expected_origins=int(rows.sum()), observed_origins=int(observed.sum()),
                                origin_coverage=coverage, matured_labels=counts,
                                start=start, cutoff=cutoff, missing_hours=int((~observed).sum()),
                                gaps=gaps, maximum_gap_hours=maximum_gap, boundary_missing=bool(boundary_missing),
                                first_observed_forecast=int(selected_times[observed][0]) if observed.any() else None,
                                last_observed_forecast=int(selected_times[observed][-1]) if observed.any() else None)
        if coverage < .95 or (not holdout and min(counts, default=0) == 0) or boundary_missing or maximum_gap > 24:
            blockers.append(name + ': require >=95% origins, observed boundaries, gaps <=24h and matured labels at every horizon')
    validation_rows = (arrays.forecast_times >= TRAIN_CUTOFF) & (arrays.forecast_times < VALIDATION_CUTOFF)
    eligible = (arrays.label_valid[validation_rows, 0] & arrays.origin_valid[validation_rows, 0, None] &
                np.isfinite(arrays.targets[validation_rows, 0]) &
                (arrays.label_available[validation_rows] < VALIDATION_CUTOFF) &
                (arrays.label_endpoints[validation_rows] < VALIDATION_CUTOFF) &
                np.isfinite(arrays.trailing_volatility[validation_rows, 0, None]) &
                (arrays.trailing_volatility[validation_rows, 0, None] >= 0))
    common = int(eligible.all(axis=1).sum())
    return dict(passed=not blockers, blockers=blockers, assets=list(ASSETS), horizons=list(HORIZONS),
                data_version=arrays.data_version, partitions=partitions,
                coverage_threshold=.95, maximum_allowed_gap_hours=24,
                cache_availability=dict(expected_candles=len(times), observed_candles=int(observed_cache.sum()),
                                        missing_candles=int((~observed_cache).sum()),
                                        first_observed_close=int(times[observed_cache][0]) if observed_cache.any() else None,
                                        last_observed_close=int(times[observed_cache][-1]) if observed_cache.any() else None),
                common_validation=dict(complete_origins=common, eligible_by_horizon=eligible.sum(axis=0).tolist(),
                                       excluded_by_horizon=(eligible.sum(axis=0)-common).tolist(),
                                       rule='all three horizons; removes immature approximately 168h tail and any incomplete origin'),
                availability_assumption='close+60s; historical publication not observed',
                final_holdout_evaluated=False)


def load_verified(cache, audit_path=None, require_pass=True):
    from .real_features import build_pilot_arrays
    arrays = build_pilot_arrays(cache, assets=ASSETS)
    manifest = arrays.metadata.get('manifest', {})
    if (manifest.get('venue') != 'coinbase-exchange' or tuple(manifest.get('asset_ids', ())) != ASSETS or
            manifest.get('granularity_seconds') != 3600 or manifest.get('start_open') != FIT_START or
            manifest.get('end_open_exclusive') != CACHE_END):
        raise ValueError('Verified Coinbase LTC-only hourly2023-2025 provenance is required')
    report = audit_arrays(arrays)
    report['raw_hash_verification'] = 'All response hashes verified by load_candles'
    if audit_path is not None:
        _write(audit_path, report)
    if require_pass and not report['passed']:
        raise ValueError('LTC coverage gate blocked fitting: ' + '; '.join(report['blockers']))
    return (matched_arrays(arrays) if require_pass else arrays), report


def matched_arrays(arrays):
    """All models score exactly the same complete three-horizon validation origins."""
    if arrays.asset_ids != ASSETS:
        raise ValueError('LTC-USD only')
    valid = arrays.label_valid.copy()
    rows = (arrays.forecast_times >= TRAIN_CUTOFF) & (arrays.forecast_times < VALIDATION_CUTOFF)
    complete = (valid[rows, 0].all(axis=1) & arrays.origin_valid[rows, 0] &
                np.isfinite(arrays.targets[rows, 0]).all(axis=1) &
                (arrays.label_available[rows] < VALIDATION_CUTOFF).all(axis=1) &
                (arrays.label_endpoints[rows] < VALIDATION_CUTOFF).all(axis=1) &
                np.isfinite(arrays.trailing_volatility[rows, 0]) & (arrays.trailing_volatility[rows, 0] >= 0))
    valid[rows] &= complete[:, None, None]
    if not complete.any():
        raise ValueError('No matched complete validation origins')
    return replace(arrays, label_valid=valid)


def matched_baselines(arrays):
    """Reuse fixed baselines, explicitly purge dev and unmatured July fit labels."""
    from .real_baselines import evaluate_baselines
    valid = arrays.label_valid.copy()
    pre_cal = arrays.forecast_times < FIT_CUTOFF
    fit = ((arrays.forecast_times >= FIT_START) & (arrays.forecast_times < DEV_CUTOFF))
    allowed = (fit[:, None, None] & (arrays.label_available < DEV_CUTOFF)[:, None, :] &
               (arrays.label_endpoints < DEV_CUTOFF)[:, None, :])
    valid[pre_cal] &= allowed[pre_cal]
    result = evaluate_baselines(replace(arrays, label_valid=valid))
    for row in result['predictions']:
        row['fit_cutoff'] = DEV_CUTOFF
    for section in ('config', 'metadata'):
        result[section]['fit_cutoff'] = DEV_CUTOFF
        result[section]['development_period_excluded_from_fit'] = [DEV_CUTOFF, FIT_CUTOFF]
    result['config']['fit_policy'] = 'fixed pre-Jul2024 fit; Jul-Sep dev excluded; Oct-Dec calibration; no refit'
    return result


def _manifest(arrays, report):
    return dict(assets=list(ASSETS), horizons=list(HORIZONS), seed=SEED, device='cpu', cpu_threads=1,
                data_version=arrays.data_version, source_data=arrays.metadata, audit=report,
                git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                git_dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
                source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                               for name in ('ltc_pilot.py', 'learned_train.py', 'learned_model.py',
                                            'real_baselines.py', 'real_features.py', 'coinbase.py')},
                partitions={name:dict(start=start, cutoff=end) for name,start,end in PARTITIONS},
                final_holdout_evaluated=False, promotion='Unreviewed screening only; independent QA required',
                tried_configurations=1, costs='No trading, execution or profitability evaluation')


def _small(data, root):
    """Existing training loop, one prespecified CPU fit, saved raw/calibrated rows."""
    import torch
    from .learned_train import _fit, _predict
    from .learned_model import NumericalAttentionModel
    model, state, manifest = _fit(data, 'independent', SEED, 'cpu')
    scale = torch.tensor(data['scales'], dtype=torch.float32)
    cal = data['partitions']['calibration']; ci = cal['indices']
    cp = _predict(model, data, ci, 'cpu', scale)
    adjustments = np.zeros((1, len(HORIZONS), 2))
    for h in range(len(HORIZONS)):
        mask = cal['valid'][ci, 0, h].numpy()
        y = data['targets'][ci, 0, h].numpy()[mask]
        if not len(y):
            raise ValueError('Empty LTC calibration horizon')
        adjustments[0, h] = [np.quantile(y-cp[1][:, 0, h][mask], .1),
                              np.quantile(y-cp[2][:, 0, h][mask], .9)]
    val = data['partitions']['validation']; vi = val['indices']
    prediction = _predict(model, data, vi, 'cpu', scale)
    state.update(means=data['means'], std=data['std'], scales=data['scales'], adjustments=adjustments,
                 variant='independent', seed=SEED, data_version=data['data_version'], asset_ids=list(ASSETS))
    torch.save(state, root/'checkpoint.pt')
    reloaded = NumericalAttentionModel(n_scales=data['features'].shape[2], n_features=data['features'].shape[3],
                                       n_assets=1, variant='independent')
    reloaded.load_state_dict(torch.load(root/'checkpoint.pt', map_location='cpu', weights_only=False)['model'])
    parity = _predict(reloaded, data, vi, 'cpu', scale)
    if not all(np.allclose(p, q, atol=1e-6, rtol=0) for p,q in zip(prediction, parity)):
        raise RuntimeError('Checkpoint reload parity failure')
    records = []
    for j, idx in enumerate(vi):
        for h, horizon in enumerate(HORIZONS):
            if not val['valid'][idx, 0, h]:
                continue
            median, lower, upper = [float(p[j, 0, h]) for p in prediction]
            for mode in ('raw', 'calibrated'):
                lo = min(lower+adjustments[0,h,0], median) if mode == 'calibrated' else lower
                hi = max(upper+adjustments[0,h,1], median) if mode == 'calibrated' else upper
                records.append(dict(asset=ASSETS[0], venue='coinbase', horizon=horizon,
                                    origin_timestamp=int(data['timestamps'][idx]), forecast_timestamp=int(data['times'][idx]),
                                    label_endpoint=int(data['endpoints'][idx,h]), label_available=int(data['available'][idx,h]),
                                    center=median, lower=float(lo), upper=float(hi), target=float(data['targets'][idx,0,h]),
                                    label_valid=True, variant='independent', seed=SEED, mode=mode,
                                    model_id='independent-seed7-'+mode, dataset_id=data['data_version'],
                                    split_id='validation-2025H1', fit_cutoff=DEV_CUTOFF, training_cutoff=TRAIN_CUTOFF))
    manifest.update(config=dict(lr=.001, weight_decay=.0001, batch=256, epoch_cap=EPOCH_CAP,
                                patience=PATIENCE, min_improvement=.0001),
                    scales=data['scales'].tolist(), checkpoint_parity_atol=1e-6,
                    torch=torch.__version__, calibration_adjustments=adjustments.tolist())
    return records, manifest


def matched_metrics(records):
    """Strict equal-event comparison; paired shared calendar blocks preserve gaps."""
    from .learned_eval import event_scores, moving_block_bootstrap, METRICS
    groups = {}
    for row in records:
        if (row['asset'] != ASSETS[0] or row['horizon'] not in HORIZONS or
                not TRAIN_CUTOFF <= row['forecast_timestamp'] < VALIDATION_CUTOFF or
                row['label_available'] >= VALIDATION_CUTOFF or row['label_endpoint'] >= VALIDATION_CUTOFF or
                row['label_endpoint'] != row['origin_timestamp'] + row['horizon']*3600 or
                row['label_available'] < row['label_endpoint'] or
                row['origin_timestamp'] > row['forecast_timestamp'] or
                row['training_cutoff'] != TRAIN_CUTOFF or
                row['fit_cutoff'] != DEV_CUTOFF or not row['label_valid']):
            raise ValueError('Invalid matched validation record')
        group = groups.setdefault(row['model_id'], {})
        key = (row['forecast_timestamp'], row['horizon'])
        if key in group:
            raise ValueError('Duplicate model event')
        group[key] = row
    expected_groups = {'ridge', 'zero_return', 'trailing_volatility'}
    if any(name.startswith('independent-') for name in groups):
        expected_groups |= {'independent-seed7-raw', 'independent-seed7-calibrated'}
    if set(groups) != expected_groups:
        raise ValueError('Missing or unexpected prediction model group')
    keys = sorted(next(iter(groups.values())))
    if any(set(rows) != set(keys) for rows in groups.values()):
        raise ValueError('Models have mismatched validation events')
    times = np.array(sorted({key[0] for key in keys}))
    ordered = [(int(t), h) for t in times for h in HORIZONS]
    if set(ordered) != set(keys):
        raise ValueError('Incomplete three-horizon origins')
    reference = next(iter(groups.values()))
    scores = {}; metrics = {}
    dataset_ids = {r['dataset_id'] for rows in groups.values() for r in rows.values()}
    if len(dataset_ids) != 1:
        raise ValueError('Dataset mismatch')
    for model, rows in groups.items():
        if any(rows[k]['target'] != reference[k]['target'] for k in ordered):
            raise ValueError('Models disagree on target')
        values = np.array([[rows[k][f] for f in ('target','center','lower','upper')] for k in ordered])
        scores[model] = event_scores(*values.T).reshape(len(times),len(HORIZONS),len(METRICS))
        metrics[model] = {str(h):dict(n=len(times), **dict(zip(METRICS, scores[model][:,j].mean(axis=0).tolist())))
                          for j,h in enumerate(HORIZONS)}
    paired = {}; columns = []; labels = []
    for model in ('independent-seed7-raw', 'independent-seed7-calibrated'):
        if model in scores:
            for baseline in ('ridge', 'zero_return', 'trailing_volatility'):
                for j,h in enumerate(HORIZONS):
                    columns.append((scores[model][:,j,4]-scores[baseline][:,j,4]))
                    labels.append(f'{model}-minus-{baseline}:{h}')
    if columns:
        boot = moving_block_bootstrap(np.stack(columns,axis=1), times)
        paired = {name:dict(estimate=boot['estimate'][i], ci95=boot['ci95'][i]) for i,name in enumerate(labels)}
        bootstrap = {k:v for k,v in boot.items() if k not in ('estimate','ci95')}
    else:
        bootstrap = None
    return dict(eligible_origins=len(times), common_events=len(ordered), metrics=metrics,
                paired_quantile_loss=paired, bootstrap=bootstrap, dataset_id=next(iter(dataset_ids)),
                final_holdout_evaluated=False, promotion='No automatic promotion; one-seed descriptive screening')


def run(cache, output, small=False):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        arrays, report = load_verified(cache, root/'audit.json')
        baseline = matched_baselines(arrays)
        _write(root/'baseline-state.json', baseline['state'])
        _records(root/'baseline-predictions.jsonl', baseline['predictions'])
        records = baseline['predictions'][:]
        manifest = _manifest(arrays, report)
        if small:
            from .learned_train import prepare_data
            predictions, training = _small(prepare_data(arrays), root)
            _records(root/'small-predictions.jsonl', predictions)
            records.extend(predictions)
            manifest['training'] = training
        evaluate_saved(root, root/'evaluation.json')
        manifest['runtime_seconds'] = time.monotonic()-started
        _write(root/'manifest.json', manifest)
        return manifest
    except Exception as error:
        _write(root/'failure.json', dict(error=str(error), type=type(error).__name__,
                                       runtime_seconds=time.monotonic()-started, final_holdout_evaluated=False))
        raise


def evaluate_saved(run_dir, output):
    root = Path(run_dir)
    paths = [root/'baseline-predictions.jsonl']
    if (root/'small-predictions.jsonl').exists():
        paths.append(root/'small-predictions.jsonl')
    records = [json.loads(line) for path in paths for line in path.read_text().splitlines() if line.strip()]
    result = matched_metrics(records)
    result['prediction_sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    _write(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', default='data/coinbase-ltc')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('sample')
    commands.add_parser('fetch')
    evaluation = commands.add_parser('evaluate')
    evaluation.add_argument('--run', required=True); evaluation.add_argument('--output', required=True)
    audit = commands.add_parser('audit'); audit.add_argument('--output', required=True)
    for command in ('baselines', 'small'):
        sub = commands.add_parser(command); sub.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'sample':
        from .coinbase import fetch_sample
        print(json.dumps(fetch_sample(args.cache, assets=ASSETS), indent=2))
    elif args.command == 'fetch':
        from .coinbase import fetch_history
        print(fetch_history(args.cache, start=START, end=END, assets=ASSETS))
    elif args.command == 'evaluate':
        print(json.dumps(evaluate_saved(args.run, args.output), indent=2))
    elif args.command == 'audit':
        _, report = load_verified(args.cache, args.output, require_pass=False)
        print(json.dumps(report, indent=2))
        if not report['passed']:
            raise SystemExit(1)
    else:
        result = run(args.cache, args.output, small=args.command == 'small')
        print(json.dumps(dict(output=args.output, data_version=result['data_version'], device='cpu')))


if __name__ == '__main__':
    main()
