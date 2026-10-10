"""Independent recomputation of original-unit pilot metrics from saved rows."""
import json
import hashlib
from pathlib import Path
import sys
import numpy as np
from datetime import datetime, timezone

TRAIN_CUTOFF = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp())
VALIDATION_CUTOFF = int(datetime(2025, 7, 1, tzinfo=timezone.utc).timestamp())


def scores(rows, alpha):
    if not rows:
        return {'n': 0, 'mae': None, 'rmse': None, 'coverage': None, 'width': None, 'interval_score': None}
    y, c, lo, hi = (np.array([r[key] for r in rows]) for key in ('target', 'center', 'lower', 'upper'))
    assert np.isfinite([y, c, lo, hi]).all()
    assert (lo <= c).all() and (c <= hi).all()
    return {'n': len(rows), 'mae': np.abs(c-y).mean(), 'rmse': np.sqrt(((c-y)**2).mean()),
        'coverage': ((lo <= y) & (y <= hi)).mean(), 'width': (hi-lo).mean(),
        'interval_score': (hi-lo + (2/alpha)*(np.maximum(lo-y, 0)+np.maximum(y-hi, 0))).mean()}


def verify_result(result):
    rows = result['predictions']
    alpha = result['config']['interval_alpha']
    assert rows
    assert result['metadata']['final_holdout_evaluated'] is False
    for row in rows:
        assert TRAIN_CUTOFF <= row['forecast_timestamp'] < VALIDATION_CUTOFF
        assert row['label_endpoint'] == row['origin_timestamp'] + row['horizon'] * 3600
        assert row['origin_timestamp'] <= row['forecast_timestamp']
        assert row['label_endpoint'] <= row['label_available'] < VALIDATION_CUTOFF
        if row['model_id'] == 'ridge':
            assert row['latest_training_label_endpoint'] <= row['latest_training_label_available'] < row['training_cutoff'] <= row['forecast_timestamp']
    for model, metrics in result['metrics'].items():
        for asset, horizons in metrics['by_asset_horizon'].items():
            for horizon, expected in horizons.items():
                subset = [r for r in rows if r['model_id'] == model and r['asset'] == asset and str(r['horizon']) == horizon]
                for key, value in scores(subset, alpha).items():
                    if value is None:
                        assert expected[key] is None
                    else:
                        np.testing.assert_allclose(value, expected[key], rtol=1e-10, atol=1e-12)
        for horizon, expected in metrics['pooled_horizon'].items():
            subset = [r for r in rows if r['model_id'] == model and str(r['horizon']) == horizon]
            for key, value in scores(subset, alpha).items():
                if value is None:
                    assert expected[key] is None
                else:
                    np.testing.assert_allclose(value, expected[key], rtol=1e-10, atol=1e-12)
    # Matched evaluation events must be identical across baselines.
    event_sets = [{(r['asset'], r['forecast_timestamp'], r['horizon']) for r in rows if r['model_id'] == model} for model in result['metrics']]
    assert all(events == event_sets[0] for events in event_sets)
    print(f'PASS independent real metrics: {len(rows)} forecasts, per-asset and pooled horizons')


def verify(path):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    manifest['predictions'] = [json.loads(line) for line in (path / 'predictions.jsonl').read_text().splitlines()]
    verify_result(manifest)
    return manifest


def verify_cache(cache):
    """Independent raw-response audit, without using the implementation loader."""
    root = Path(cache)
    manifest = json.loads((root / 'manifest.json').read_text())
    assert manifest['schema_version'] == 1
    start, end = manifest['start_open'], manifest['end_open_exclusive']
    hours = (end-start)//3600
    by_asset = {asset: {} for asset in manifest['asset_ids']}
    hashes = []
    for page in manifest['pages']:
        path = root / page['raw_file']
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        assert digest == page['sha256']
        sidecar = json.loads(path.with_suffix('.meta.json').read_text())
        assert sidecar['sha256'] == digest and sidecar['http_status'] == 200
        assert sidecar['asset'] == page['asset']
        assert sidecar['url'].startswith('https://api.exchange.coinbase.com/products/')
        hashes.append((page['asset'], page['start_open'], digest))
        for row in json.loads(payload):
            assert len(row) == 6 and np.isfinite(row).all()
            stamp, low, high, opening, close, volume = row
            assert stamp % 3600 == 0 and min(low, opening, close) > 0
            assert low <= min(opening, close) <= max(opening, close) <= high and volume >= 0
            if start <= stamp < end:
                previous = by_asset[page['asset']].get(stamp)
                assert previous is None or previous == row
                by_asset[page['asset']][stamp] = row
    version = hashlib.sha256(json.dumps(hashes, separators=(',', ':')).encode()).hexdigest()
    assert version == manifest['data_version']
    for asset, rows in by_asset.items():
        stats = manifest['statistics'][asset]
        assert stats['expected_hours'] == hours
        assert stats['observed_hours'] == len(rows)
        assert stats['missing_hours'] == hours-len(rows)
        print(f'PASS independent cache: {asset}, observed={len(rows)}, missing={hours-len(rows)}')
    print(f'PASS independent cache SHA256: {version}, pages={len(hashes)}')
    return manifest, by_asset


def verify_saved_labels(result, manifest, by_asset):
    version = manifest['data_version']
    assert result['metadata']['data_version'] == version
    latency = result['config']['latency_seconds']
    for row in result['predictions']:
        assert row['dataset_id'] == version
        assert row['label_valid'] is True
        assert row['forecast_timestamp'] == row['origin_timestamp'] + latency
        assert row['label_available'] == row['label_endpoint'] + latency
        asset_rows = by_asset[row['asset']]
        origin = asset_rows.get(row['origin_timestamp'] - 3600)
        endpoint = asset_rows.get(row['label_endpoint'] - 3600)
        assert origin is not None and endpoint is not None, 'missing exact raw endpoint replaced'
        expected = np.float32(np.log(endpoint[4] / origin[4]))
        np.testing.assert_allclose(row['target'], expected, rtol=1e-7, atol=1e-8)
    print(f"PASS independent exact raw labels and dataset IDs: {len(result['predictions'])} forecasts")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record')
    parser.add_argument('--cache')
    args = parser.parse_args()
    result = verify(args.record)
    if args.cache:
        manifest, by_asset = verify_cache(args.cache)
        verify_saved_labels(result, manifest, by_asset)
