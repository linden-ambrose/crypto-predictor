"""Offline LTC ingestion integration: scope, immutable evidence, and causality."""
import json
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from crypto_predictor.coinbase import fetch_history, fetch_sample, load_candles, _timestamp
from crypto_predictor.pilot_contracts import ASSETS, HORIZONS, START
from crypto_predictor.real_features import build_arrays, build_pilot_arrays

LTC = ('LTC-USD',)


class CandleResponse:
    status = 200
    headers = {'content-type': 'application/json'}

    def __init__(self, request, timeout):
        query = parse_qs(urlparse(request.full_url).query)
        start = _timestamp(query['start'][0])
        end = _timestamp(query['end'][0])
        # Include exclusive end, descending timestamps, and one missing hour.
        missing = _timestamp(START)+25*3600
        self.rows = [[t, 90, 110, 100, 100+(t//3600 % 7)/10, 10]
                     for t in range(end, start-1, -3600) if t != missing]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.rows).encode()


@pytest.fixture
def network():
    with patch('crypto_predictor.coinbase.urllib.request.urlopen', side_effect=CandleResponse) as mocked:
        with patch('crypto_predictor.coinbase.time.sleep'):
            yield mocked


def test_ltc_sample_history_features_and_verified_resume(tmp_path, network):
    sample = fetch_sample(tmp_path, assets=LTC)
    assert tuple(sample['products']) == LTC
    assert sample['products']['LTC-USD']['count'] == 24
    path = fetch_history(tmp_path, end='2023-01-16T00:00:00Z', assets=LTC)
    manifest_bytes = path.read_bytes()
    opens, candles, manifest = load_candles(tmp_path, assets=LTC)
    assert candles.shape == (360, 1, 5)
    assert np.isnan(candles[25]).all()
    assert manifest['statistics']['LTC-USD']['observed_hours'] == 359
    assert manifest['statistics']['LTC-USD']['missing_hours'] == 1
    assert len(manifest['pages']) == 2
    assert all('/products/LTC-USD/candles?' in p['url'] for p in manifest['pages'])
    with patch('crypto_predictor.coinbase.urllib.request.urlopen', side_effect=AssertionError('Unexpected fetch')):
        assert fetch_history(tmp_path, end='2023-01-16T00:00:00Z', assets=LTC) == path
    assert path.read_bytes() == manifest_bytes
    arrays = build_pilot_arrays(tmp_path, assets=LTC)
    assert arrays.asset_ids == LTC
    assert arrays.features.shape[:2] == (360, 1)
    assert arrays.targets.shape == (360, 1, 3)
    np.testing.assert_array_equal(arrays.forecast_times, opens+3660)
    np.testing.assert_array_equal(arrays.label_endpoints, opens[:, None]+3600+np.array(HORIZONS)[None, :]*3600)
    np.testing.assert_array_equal(arrays.label_available, arrays.label_endpoints+60)
    assert not arrays.label_valid[22, 0, 0]  # Missing exact 3h endpoint.
    assert not arrays.label_valid[25].any()  # Missing origin.
    short = build_arrays(opens[:200], candles[:200], LTC)
    np.testing.assert_array_equal(arrays.features[:200], short.features)
    np.testing.assert_array_equal(arrays.missingness[:200], short.missingness)
    assert network.call_count == 3


def test_default_scope_and_manifest_remain_legacy(tmp_path, network):
    fetch_sample(tmp_path)
    fetch_history(tmp_path, end='2023-01-02T00:00:00Z')
    _, candles, manifest = load_candles(tmp_path)
    assert tuple(manifest['asset_ids']) == ASSETS
    assert candles.shape == (24, 2, 5)
    assert manifest['universe'] == 'BTC-USD and ETH-USD fixed ex ante; no current liquidity ranking'
    assert build_pilot_arrays(tmp_path).asset_ids == ASSETS


@pytest.mark.parametrize('initial,other', [(ASSETS, LTC), (LTC, ASSETS)])
def test_cross_scope_cache_rejected_before_request(tmp_path, network, initial, other):
    fetch_sample(tmp_path, assets=initial)
    with patch('crypto_predictor.coinbase.urllib.request.urlopen', side_effect=AssertionError('Unexpected fetch')):
        for action in (fetch_sample, fetch_history, load_candles):
            with pytest.raises(ValueError, match='different assets'):
                action(tmp_path, assets=other)
    fetch_history(tmp_path, end='2023-01-02T00:00:00Z', assets=initial)
    (tmp_path/'sample_report.json').unlink()
    with pytest.raises(ValueError, match='different assets'):
        fetch_history(tmp_path, end='2023-01-02T00:00:00Z', assets=other)
    with pytest.raises(ValueError, match='different assets'):
        build_pilot_arrays(tmp_path, assets=other)


@pytest.mark.parametrize('assets', [(), 'LTC-USD', ('LTC-USD', 'LTC-USD'), ('LTC-USD', 'BTC-USD'), ('DOGE-USD',)])
def test_invalid_scopes_rejected_without_network(tmp_path, assets):
    with patch('crypto_predictor.coinbase.urllib.request.urlopen', side_effect=AssertionError('Unexpected fetch')):
        for action in (fetch_sample, fetch_history, load_candles, build_pilot_arrays):
            with pytest.raises(ValueError):
                action(tmp_path, assets=assets)
    assert not list(tmp_path.iterdir())


def test_ltc_raw_hash_tamper_rejected_on_resume(tmp_path, network):
    manifest_path = fetch_history(tmp_path, end='2023-01-02T00:00:00Z', assets=LTC)
    page = json.loads(manifest_path.read_text())['pages'][0]
    raw = tmp_path/page['raw_file']
    raw.write_bytes(raw.read_bytes()+b' ')
    with pytest.raises(ValueError, match='hash'):
        fetch_history(tmp_path, end='2023-01-02T00:00:00Z', assets=LTC)
