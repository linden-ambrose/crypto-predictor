"""Bounded public Coinbase Exchange candle ingestion; no authenticated endpoints."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import numpy as np
from .contracts import MarketData
from .pilot_contracts import ASSETS, START, END

API = 'https://api.exchange.coinbase.com'
DOCS = ['https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-candles',
        'https://docs.cdp.coinbase.com/exchange/rest-api/rate-limits']
_LAST_REQUEST = 0.0


def _assets(value):
    if isinstance(value, str):
        raise ValueError('Assets must be an explicit sequence of product IDs')
    result = tuple(value)
    if result not in (ASSETS, ('LTC-USD',)):
        raise ValueError('Supported assets are legacy BTC/ETH or LTC-USD alone')
    return result


def _check_cache_scope(cache_dir, assets):
    """Reject another universe before reading or extending immutable caches."""
    cache_dir = Path(cache_dir)
    for name, field in (('manifest.json', 'asset_ids'), ('sample_report.json', 'products')):
        path = cache_dir / name
        if path.exists():
            recorded = json.loads(path.read_text())[field]
            if tuple(recorded) != assets:
                raise ValueError('Immutable cache already has different assets')


def _timestamp(value):
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError('Timestamp requires an explicit timezone')
    if parsed.microsecond:
        raise ValueError('Timestamp must use whole seconds')
    return int(parsed.timestamp())


def _iso(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat().replace('+00:00', 'Z')


def _exclusive_json(path, value):
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    try:
        with Path(path).open('xb') as handle:
            handle.write(payload)
    except FileExistsError:
        if Path(path).read_bytes() != payload:
            raise ValueError(f'Conflicting immutable artifact: {path}')


def _validate_rows(rows):
    if not isinstance(rows, list) or len(rows) > 300:
        raise ValueError('Expected list of at most 300 candles')
    seen = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != 6:
            raise ValueError('Expected [open_time,low,high,open,close,volume]')
        numbers = np.asarray(row, dtype=np.float64)
        if not np.isfinite(numbers).all():
            raise ValueError('Nonfinite candle')
        stamp, low, high, opening, close, volume = numbers
        if stamp != int(stamp) or int(stamp) % 3600:
            raise ValueError('Candle open is not hourly UTC aligned')
        if min(low, high, opening, close) <= 0 or volume < 0 or not low <= min(opening, close) <= max(opening, close) <= high:
            raise ValueError('Invalid candle OHLCV')
        stamp = int(stamp)
        if stamp in seen and seen[stamp] != row:
            raise ValueError(f'Conflicting duplicate timestamp {stamp}')
        seen[stamp] = row
    return seen


def _page(cache_dir, asset, start, end):
    global _LAST_REQUEST
    cache_dir = Path(cache_dir)
    raw_dir = cache_dir / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    key = f'{asset}_{start}_{end}'
    raw_path = raw_dir / f'{key}.json'
    meta_path = raw_dir / f'{key}.meta.json'
    if raw_path.exists():
        if not meta_path.exists():
            raise ValueError(f'Incomplete immutable page: {raw_path}')
        raw = raw_path.read_bytes()
        metadata = json.loads(meta_path.read_text())
        if hashlib.sha256(raw).hexdigest() != metadata['sha256']:
            raise ValueError(f'Raw hash mismatch: {raw_path}')
        if metadata['asset'] != asset or metadata['start_open'] != start or metadata['end_open_exclusive'] != end or metadata['http_status'] != 200:
            raise ValueError('Cached request metadata mismatch')
        rows = json.loads(raw)
        _validate_rows(rows)
        return rows, metadata
    query = urllib.parse.urlencode({'start': _iso(start), 'end': _iso(end), 'granularity': 3600})
    url = f'{API}/products/{asset}/candles?{query}'
    request = urllib.request.Request(url, headers={'User-Agent': 'crypto-predictor-research/0.1', 'Accept': 'application/json'})
    for attempt in range(3):
        time.sleep(max(0, 1.05-(time.monotonic()-_LAST_REQUEST)))
        _LAST_REQUEST = time.monotonic()
        requested_at = _iso(time.time())
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read()
                status = response.status
                headers = dict(response.headers)
            break
        except urllib.error.HTTPError as error:
            body = error.read()
            failure = {'url': url, 'requested_at': requested_at, 'http_status': error.code,
                       'body': body.decode('utf-8', 'replace'), 'attempt': attempt+1}
            _exclusive_json(raw_dir / f'failure_{uuid.uuid4().hex}.json', failure)
            if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
            time.sleep(2**attempt)
        except urllib.error.URLError as error:
            _exclusive_json(raw_dir / f'failure_{uuid.uuid4().hex}.json',
                            {'url': url, 'requested_at': requested_at,
                             'http_status': None, 'error': str(error),
                             'attempt': attempt+1})
            raise
    try:
        rows = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        rows = None
    metadata = {'asset': asset, 'url': url, 'start_open': start, 'end_open_exclusive': end,
                'granularity_seconds': 3600, 'requested_at': requested_at,
                'received_at': _iso(time.time()), 'http_status': status,
                'response_headers': headers, 'sha256': hashlib.sha256(raw).hexdigest(),
                'raw_file': str(raw_path.relative_to(cache_dir)),
                'returned_rows': len(rows) if isinstance(rows, list) else None,
                'documentation': DOCS}
    with raw_path.open('xb') as handle:
        handle.write(raw)
    _exclusive_json(meta_path, metadata)
    if status != 200:
        raise ValueError(f'Unexpected candle response HTTP {status}')
    _validate_rows(rows)
    return rows, metadata


def fetch_sample(cache_dir, *, assets=ASSETS):
    """Verify 24 exact hourly historical buckets per product, retaining raw evidence."""
    assets = _assets(assets)
    _check_cache_scope(cache_dir, assets)
    start = _timestamp(START)
    end = start + 24*3600
    report = {'start': _iso(start), 'end_exclusive': _iso(end), 'products': {}}
    for asset in assets:
        rows, metadata = _page(cache_dir, asset, start, end)
        parsed = _validate_rows(rows)
        in_range = sorted(t for t in parsed if start <= t < end)
        if in_range != list(range(start, end, 3600)):
            raise ValueError(f'Sample does not have 24 exact hourly buckets: {asset}')
        report['products'][asset] = {'count': len(in_range), 'returned_count': len(rows),
                                    'first_open': in_range[0], 'last_open': in_range[-1],
                                    'response_order_descending': all(rows[i][0] >= rows[i+1][0] for i in range(len(rows)-1)),
                                    'sha256': metadata['sha256'], 'http_status': metadata['http_status']}
    _exclusive_json(Path(cache_dir)/'sample_report.json', report)
    return report


def fetch_history(cache_dir, start=START, end=END, *, assets=ASSETS):
    """240-hour range pagination; resume verified immutable pages; <=1 request/s."""
    assets = _assets(assets)
    _check_cache_scope(cache_dir, assets)
    cache_dir = Path(cache_dir)
    start_ts, end_ts = _timestamp(start), _timestamp(end)
    if start_ts >= end_ts or start_ts % 3600 or end_ts % 3600:
        raise ValueError('Require increasing hourly UTC boundaries')
    manifest_path = cache_dir / 'manifest.json'
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing['start_open'] != start_ts or existing['end_open_exclusive'] != end_ts:
            raise ValueError('Immutable cache already has different date range')
        load_candles(cache_dir, assets=assets)  # Verify every raw response before reuse.
        return manifest_path
    pages, statistics = [], {}
    for asset in assets:
        all_rows = {}
        duplicates = 0
        for page_start in range(start_ts, end_ts, 240*3600):
            page_end = min(end_ts, page_start+240*3600)
            rows, metadata = _page(cache_dir, asset, page_start, page_end)
            parsed = _validate_rows(rows)
            for stamp, row in parsed.items():
                if not start_ts <= stamp < end_ts:
                    continue
                if stamp in all_rows:
                    duplicates += 1
                    if all_rows[stamp] != row:
                        raise ValueError(f'Conflicting page overlap: {asset} {stamp}')
                all_rows[stamp] = row
            pages.append(metadata)
            if len(pages) % 20 == 0:
                print(f'Fetched or verified {len(pages)} pages', flush=True)
        expected = (end_ts-start_ts)//3600
        statistics[asset] = {'observed_hours': len(all_rows), 'expected_hours': expected,
                             'missing_hours': expected-len(all_rows), 'identical_overlap_rows': duplicates}
    version_payload = json.dumps([(p['asset'],p['start_open'],p['sha256']) for p in pages], separators=(',', ':')).encode()
    manifest = {'schema_version': 1, 'venue': 'coinbase-exchange', 'asset_ids': list(assets),
                'start_open': start_ts, 'end_open_exclusive': end_ts, 'granularity_seconds': 3600,
                'timestamp_semantics': 'UTC Unix seconds candle open; close=open+3600',
                'availability': 'Historical publication unknown; downstream assumes close+60s',
                'data_version': hashlib.sha256(version_payload).hexdigest(), 'pages': pages,
                'statistics': statistics, 'documentation': DOCS,
                'universe': ' and '.join(assets)+' fixed ex ante; no current liquidity ranking'}
    _exclusive_json(manifest_path, manifest)
    return manifest_path


def load_candles(cache_dir, *, assets=ASSETS):
    """Return dense candle-open grid, OHLCV [N,A,5], and verified manifest."""
    requested_assets = _assets(assets)
    _check_cache_scope(cache_dir, requested_assets)
    cache_dir = Path(cache_dir)
    manifest = json.loads((cache_dir/'manifest.json').read_text())
    start, end = manifest['start_open'], manifest['end_open_exclusive']
    assets = tuple(manifest['asset_ids'])
    if manifest.get('schema_version') != 1 or assets != requested_assets or manifest['granularity_seconds'] != 3600:
        raise ValueError('Unsupported manifest assets or granularity')
    if not isinstance(start, int) or not isinstance(end, int) or start >= end or start % 3600 or end % 3600:
        raise ValueError('Invalid manifest hourly bounds')
    timestamps = np.arange(start, end, 3600, dtype=np.int64)
    candles = np.full((len(timestamps),len(assets),5), np.nan)
    seen = {asset: {} for asset in assets}
    hashes = []
    for page in manifest['pages']:
        relative = Path(page['raw_file'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid cache raw path')
        raw = (cache_dir/relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != page['sha256']:
            raise ValueError('Raw hash mismatch')
        hashes.append((page['asset'],page['start_open'],page['sha256']))
        asset = page['asset']
        ai = assets.index(asset)
        for stamp, row in _validate_rows(json.loads(raw)).items():
            if not start <= stamp < end:
                continue
            if stamp in seen[asset] and seen[asset][stamp] != row:
                raise ValueError('Conflicting duplicate candle')
            seen[asset][stamp] = row
            candles[(stamp-start)//3600,ai] = row[1:]
    version = hashlib.sha256(json.dumps(hashes,separators=(',', ':')).encode()).hexdigest()
    if version != manifest['data_version']:
        raise ValueError('Manifest data version mismatch')
    for asset in assets:
        statistics = manifest['statistics'][asset]
        if statistics['observed_hours'] != len(seen[asset]) or statistics['expected_hours'] != len(timestamps) or statistics['missing_hours'] != len(timestamps)-len(seen[asset]):
            raise ValueError('Manifest candle statistics mismatch')
    return timestamps, candles, manifest


def load_market(cache_dir):
    """Legacy adapter only: hour-unit closes, contemporaneous assumed availability.

Use build_pilot_arrays for real research; this adapter cannot express 60s latency.
"""
    opens, candles, manifest = load_candles(cache_dir)
    closes = (opens+3600)//3600
    prices, volumes = candles[:,:,3], candles[:,:,4]
    availability = np.broadcast_to(closes[:,None],prices.shape).copy()
    return MarketData(closes, prices, volumes, availability, tuple(manifest['asset_ids']),
                      'coinbase-exchange', manifest['data_version'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--sample', action='store_true')
    parser.add_argument('--assets', nargs='+', default=ASSETS,
                        help='BTC-USD ETH-USD (legacy default), or LTC-USD alone')
    args = parser.parse_args()
    print(json.dumps(fetch_sample(args.cache_dir, assets=args.assets),indent=2) if args.sample else fetch_history(args.cache_dir, assets=args.assets), flush=True)
