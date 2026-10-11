"""Independent saved learned-run, CPU checkpoint and paired-loss audit."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def event(row):
    return row['forecast_timestamp'], row['asset'], row['horizon']


def score(rows):
    y, c, lo, hi = (np.array([r[k] for r in rows]) for k in ('target', 'center', 'lower', 'upper'))
    pinballs = [np.maximum(q*(y-p), (q-1)*(y-p)) for q, p in ((.1, lo), (.5, c), (.9, hi))]
    quantile = np.mean(pinballs, axis=0)
    return dict(n=len(rows), mae=float(np.abs(c-y).mean()),
        pinball_0_1=float(pinballs[0].mean()), pinball_0_5=float(pinballs[1].mean()), pinball_0_9=float(pinballs[2].mean()),
        quantile_loss=float(quantile.mean()), coverage=float(((lo <= y) & (y <= hi)).mean()),
        width=float((hi-lo).mean()), interval_score=float((hi-lo+10*(np.maximum(lo-y, 0)+np.maximum(y-hi, 0))).mean()))


def independent_bootstrap(values, times):
    times = np.array(times)
    n = int((times[-1]-times[0])//3600+1)
    dense = np.full((n, values.shape[1]), np.nan)
    dense[((times-times[0])//3600).astype(int)] = values
    rng = np.random.default_rng(2026)
    samples = []
    for _ in range(1000):
        starts = rng.integers(0, n-336+1, int(np.ceil(n/336)))
        draw = np.concatenate([np.arange(start, start+336) for start in starts])[:n]
        samples.append(np.nanmean(dense[draw], axis=0))
    return np.quantile(samples, [.025, .975], axis=0).T


def audit(root, baseline_path, cache):
    import torch
    from crypto_predictor.real_features import build_pilot_arrays
    from crypto_predictor.learned_train import prepare_data
    from crypto_predictor.learned_model import NumericalAttentionModel
    torch.set_num_threads(1)
    root = Path(root)
    arrays = build_pilot_arrays(cache)
    data = prepare_data(arrays)
    baseline = [json.loads(line) for line in (Path(baseline_path)/'predictions.jsonl').read_text().splitlines()]
    baseline_groups = {name: {event(r): r for r in baseline if r['model_id'] == name}
                       for name in ('zero_return', 'ridge', 'trailing_volatility')}
    groups, manifests = {}, []
    for variant in ('independent', 'joint'):
        for seed in (7, 19, 31):
            folder = root/f'{variant}-seed{seed}'
            manifest = json.loads((folder/'manifest.json').read_text())
            manifests.append(manifest)
            for source, digest in manifest['source_hashes'].items():
                assert hashlib.sha256((Path(__file__).resolve().parents[1]/'crypto_predictor'/source).read_bytes()).hexdigest() == digest
            assert manifest['final_holdout_evaluated'] is False and manifest['failure'] is None
            assert manifest['parameter_count'] == 10857
            assert any(v > 0 for v in manifest['encoder_first_gradient_norms'].values())
            checkpoint = torch.load(folder/'checkpoint.pt', map_location='cpu', weights_only=False)
            for key in ('model', 'optimizer', 'epoch', 'torch_rng', 'numpy_rng', 'python_rng', 'cuda_rng', 'means', 'std', 'scales', 'adjustments', 'splits'):
                assert key in checkpoint, (folder, key)
            for key in ('means', 'std', 'scales'):
                np.testing.assert_array_equal(checkpoint[key], data[key])
            best = float('inf'); selected = None; patience = 0
            for row in manifest['history']:
                if row['dev_loss'] < best-.0001:
                    best = row['dev_loss']; selected = row['epoch']; patience = 0
                else:
                    patience += 1
            assert checkpoint['epoch'] == selected and best == manifest['best_dev_loss']
            assert len(manifest['history']) <= 12
            for name, cutoff in [('fit', 1719792000), ('dev', 1727740800), ('calibration', 1735689600), ('validation', 1751328000)]:
                assert manifest['splits'][name]['latest_available_label'] < cutoff
            records = [json.loads(line) for line in (folder/'predictions.jsonl').read_text().splitlines()]
            for row in records:
                assert 1735689600 <= row['forecast_timestamp'] < 1751328000
                assert row['label_available'] < 1751328000
                assert row['label_endpoint'] == row['origin_timestamp'] + row['horizon']*3600
                assert row['dataset_id'] == arrays.data_version and row['label_valid']
                assert row['lower'] <= row['center'] <= row['upper']
            model = NumericalAttentionModel(variant=variant).eval()
            model.load_state_dict(checkpoint['model'])
            rows = data['partitions']['validation']['indices'][:32]
            with torch.no_grad():
                outputs = model(data['features'][rows], data['missingness'][rows], asset_valid=data['origin_valid'][rows])
            for mode in ('raw', 'calibrated'):
                label = f'{variant}:{seed}:{mode}'
                group = {event(r): r for r in records if r['mode'] == mode}
                assert len(group) == sum(r['mode'] == mode for r in records), 'duplicate event'
                groups[label] = group
                if mode == 'raw':
                    for j, idx in enumerate(rows):
                        for a, asset in enumerate(arrays.asset_ids):
                            for h, horizon in enumerate((3, 24, 168)):
                                key = int(data['times'][idx]), asset, horizon
                                if key in group:
                                    expected = np.array([o[j, a, h].item()*data['scales'][h] for o in outputs])
                                    actual = [group[key]['center'], group[key]['lower'], group[key]['upper']]
                                    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
            print(f'PASS checkpoint/RNG/scaler/development selection/CPU parity: {variant}, seed{seed}')
    common = set.intersection(*(set(g) for g in list(groups.values())+list(baseline_groups.values())))
    assert common
    ordered_common = sorted(common)
    reference_targets = [baseline_groups['ridge'][key]['target'] for key in ordered_common]
    for g in list(groups.values())+list(baseline_groups.values()):
        np.testing.assert_allclose([g[key]['target'] for key in ordered_common], reference_targets, atol=1e-8, rtol=1e-7)
    complete_times = sorted(t for t in {k[0] for k in common}
                            if all((t, a, h) in common for a in arrays.asset_ids for h in (3, 24, 168)))
    complete = {(t, a, h) for t in complete_times for a in arrays.asset_ids for h in (3, 24, 168)}
    metrics = {}
    for label, group in {**groups, **baseline_groups}.items():
        metrics[label] = {f'{asset}/{h}': score([group[k] for k in sorted(complete) if k[1] == asset and k[2] == h])
                          for asset in arrays.asset_ids for h in (3, 24, 168)}
    keys = [(t, a, h) for t in complete_times for a in arrays.asset_ids for h in (3, 24, 168)]
    deltas = []
    for seed in (7, 19, 31):
        loss_by_variant = []
        for variant in ('independent', 'joint'):
            rows = [groups[f'{variant}:{seed}:raw'][k] for k in keys]
            y, c, lo, hi = (np.array([r[k] for r in rows]) for k in ('target', 'center', 'lower', 'upper'))
            loss = sum(np.maximum(q*(y-p), (q-1)*(y-p)) for q, p in ((.1, lo), (.5, c), (.9, hi)))/3
            loss_by_variant.append(loss.reshape(len(complete_times), 2, 3))
        deltas.append(loss_by_variant[1]-loss_by_variant[0])
    mean_deltas = np.mean(deltas, axis=0)
    differences = mean_deltas.mean(axis=(1, 2))
    normalized = (mean_deltas/np.asarray(data['scales'])[None, None]).mean(axis=(1, 2))
    ci = independent_bootstrap(np.stack([differences, normalized], axis=1), complete_times)
    result = {'common_events': len(common), 'metrics': metrics, 'primary_mean': float(differences.mean()),
              'primary_complete_hours': len(complete_times), 'complete_times': complete_times,
              'primary_hourly_differences': differences.tolist(),
              'primary_normalized_mean': float(normalized.mean()), 'primary_original_ci95': ci[0].tolist(),
              'primary_normalized_ci95': ci[1].tolist(),
              'normalized_seed_differences': {str(seed): float((d/np.asarray(data['scales'])[None, None]).mean()) for seed, d in zip((7, 19, 31), deltas)}}
    print(f'PASS independent metrics/common intersection: {len(common)} events, primary completehours={len(complete_times)}, mean={result["primary_mean"]}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--output')
    parser.add_argument('--evaluation')
    args = parser.parse_args()
    result = audit(args.runs, args.baseline, args.cache)
    if args.evaluation:
        report = json.loads(Path(args.evaluation).read_text())
        for path, digest in report['input_sha256'].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
        assert report['alignment']['pairwise_intersection_events'] == result['common_events']
        assert report['alignment']['eligible_origins'] == result['primary_complete_hours']
        for label, metric in result['metrics'].items():
            name = label if ':' in label else 'baseline:'+label
            for asset_h, expected in metric.items():
                asset, horizon = asset_h.split('/')
                actual = report['metrics'][name]['by_asset_horizon'][asset][horizon]
                for key, value in expected.items():
                    metric_key = key.replace('pinball_0_', 'pinball_0.')
                    np.testing.assert_allclose(actual[metric_key], value, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(report['primary']['estimate'], result['primary_normalized_mean'], atol=1e-12, rtol=1e-10)
        np.testing.assert_allclose(report['primary']['ci95'], result['primary_normalized_ci95'], atol=1e-12, rtol=1e-10)
        for seed, value in result['normalized_seed_differences'].items():
            np.testing.assert_allclose(report['primary']['seed_differences'][seed], value, atol=1e-12, rtol=1e-10)
        criterion = all(v < 0 for v in result['normalized_seed_differences'].values()) and result['primary_normalized_ci95'][1] < 0
        assert report['primary']['prespecified_value_criterion_met'] is criterion
        print('PASS independently reconstructed saved evaluation metrics and primary336h sharedUTC bootstrap')
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2)+'\n')
