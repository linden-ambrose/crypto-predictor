"""Recompute persisted validation scores independently from JSONL forecasts."""
import json
from pathlib import Path
import sys
import numpy as np


def verify(path):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    rows = [json.loads(line) for line in (path / 'predictions.jsonl').read_text().splitlines()]
    for horizon, expected in manifest['metrics']['by_horizon'].items():
        group = [r for r in rows if str(r['horizon']) == horizon and r['valid']]
        y, c, lo, hi = (np.array([r[key] for r in group])
                       for key in ('target', 'center', 'lower', 'upper'))
        actual = {'mae': np.abs(c-y).mean(), 'zero_baseline_mae': np.abs(y).mean(),
                  'coverage': ((lo <= y) & (y <= hi)).mean(),
                  'width': (hi-lo).mean(), 'n': len(group)}
        for key, value in actual.items():
            np.testing.assert_allclose(value, expected[key], rtol=1e-6, atol=1e-8)
        assert all(r['latest_training_label_endpoint'] < r['training_cutoff'] < r['forecast_timestamp'] for r in group)
        print(f'PASS persisted metrics: horizon {horizon}, n={len(group)}')


if __name__ == '__main__':
    verify(sys.argv[1])
