"""Independent raw ingestion/provenance gates using tiny offline caches."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from crypto_predictor.coinbase import load_candles, _validate_rows, _timestamp
from crypto_predictor.pilot_contracts import ASSETS


def cached_fixture(directory):
    root = Path(directory)
    start = 1672531200
    pages = []
    for asset in ASSETS:
        # Deliberately descending, with one gap and an exclusive-end row.
        rows = [[start + hour*3600, 90, 110, 100, 100+hour, 10] for hour in (4, 3, 1, 0)]
        raw = json.dumps(rows).encode()
        filename = f'{asset}.json'
        (root / filename).write_bytes(raw)
        pages.append({'asset': asset, 'start_open': start, 'end_open_exclusive': start+4*3600,
                      'sha256': hashlib.sha256(raw).hexdigest(), 'raw_file': filename})
    version = hashlib.sha256(json.dumps([(p['asset'], p['start_open'], p['sha256']) for p in pages], separators=(',', ':')).encode()).hexdigest()
    manifest = {'schema_version': 1, 'asset_ids': list(ASSETS), 'start_open': start, 'end_open_exclusive': start+4*3600,
                'granularity_seconds': 3600, 'pages': pages, 'data_version': version,
                'statistics': {asset: {'observed_hours': 3, 'expected_hours': 4, 'missing_hours': 1} for asset in ASSETS}}
    (root / 'manifest.json').write_text(json.dumps(manifest))
    return root


class RawDataGates(unittest.TestCase):
    def test_timezone_required_and_schema_rejected(self):
        self.assertEqual(_timestamp('2023-01-01T00:00:00Z'), 1672531200)
        self.assertEqual(_timestamp('2022-12-31T19:00:00-05:00'), 1672531200)
        for value in ('2023-01-01T00:00:00', '2023-01-01T00:00:00.5Z'):
            with self.assertRaises(ValueError):
                _timestamp(value)
        with tempfile.TemporaryDirectory() as directory:
            root = cached_fixture(directory)
            path = root / 'manifest.json'
            manifest = json.loads(path.read_text())
            manifest['schema_version'] = 2
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                load_candles(root)

    def test_forged_missing_statistics_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = cached_fixture(directory)
            path = root / 'manifest.json'
            manifest = json.loads(path.read_text())
            manifest['statistics'][ASSETS[0]]['missing_hours'] = 0
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                load_candles(root)

    def test_dense_grid_gaps_no_forward_fill_and_exclusive_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = cached_fixture(directory)
            opens, candles, manifest = load_candles(root)
            self.assertEqual(len(opens), 4)
            self.assertEqual(np.diff(opens).tolist(), [3600]*3)
            self.assertTrue(np.isnan(candles[2]).all())
            np.testing.assert_array_equal(candles[:, 0, 3], [100, 101, np.nan, 103])

    def test_raw_hash_and_manifest_version_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = cached_fixture(directory)
            raw = root / f'{ASSETS[0]}.json'
            original = raw.read_bytes()
            raw.write_bytes(original+b' ')
            with self.assertRaisesRegex(ValueError, 'hash'):
                load_candles(root)
            raw.write_bytes(original)
            manifest_path = root / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest['data_version'] = 'forged'
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'version'):
                load_candles(root)

    def test_conflicting_duplicates_invalid_price_and_unaligned_time_rejected(self):
        row = [1672531200, 90, 110, 100, 101, 10]
        self.assertEqual(len(_validate_rows([row, row])), 1)
        duplicate = row.copy()
        duplicate[4] = 102
        for rows in ([row, duplicate], [[1672531201, 90, 110, 100, 101, 10]],
                     [[1672531200, 0, 110, 100, 101, 10]],
                     [[1672531200, 90, 110, 100, 101, -1]]):
            with self.assertRaises(ValueError):
                _validate_rows(rows)


if __name__ == '__main__':
    unittest.main()
