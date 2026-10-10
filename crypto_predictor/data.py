"""Synthetic hourly fixtures and causal, ordered historical summaries.

Scales are cumulative lookbacks defining disjoint buckets: (3,24,168)
means newest 3 hours, preceding 21 hours, and preceding 144 hours.
Features per bucket are first/last/min/max one-hour log return, realized
volatility, mean log1p volume, observed-return coverage and history length.
No preprocessing is fit here. Missing summaries are zero with an explicit mask.
"""
import numpy as np
from .contracts import HORIZONS, SCALES, MarketData, Sample

FEATURE_NAMES = ('first_return', 'last_return', 'min_return', 'max_return',
                 'realized_volatility', 'log_volume', 'coverage', 'history_hours')


def synthetic_data(n_hours=1200, n_assets=3, seed=7):
    if n_hours < 2 or n_assets < 1:
        raise ValueError('Need at least two hours and one asset')
    rng = np.random.default_rng(seed)
    timestamps = 473352 + np.arange(n_hours, dtype=np.int64)
    returns = rng.normal(0, .008, (n_hours, n_assets))
    prices = 100 * np.exp(np.cumsum(returns, axis=0))
    volumes = rng.lognormal(5, .4, (n_hours, n_assets))
    availability = np.broadcast_to(timestamps[:, None], prices.shape).copy()
    # Deterministic outages and delayed publication exercise availability masks.
    if n_hours > 100:
        prices[73::101, 0] = np.nan
        volumes[73::101, 0] = np.nan
        availability[89::113, -1] += 2
    return MarketData(timestamps, prices, volumes, availability,
                      tuple(f'SYN{i}' for i in range(n_assets)))


def _validate(data):
    ts = np.asarray(data.timestamps)
    if ts.ndim != 1 or len(ts) == 0 or np.any(np.diff(ts) <= 0):
        raise ValueError('timestamps must be strictly increasing and unique')
    shape = (len(ts), len(data.asset_ids))
    if any(np.shape(x) != shape for x in (data.prices, data.volumes, data.availability)):
        raise ValueError('market arrays must have shape [timestamps, assets]')
    if np.any(np.isfinite(data.prices) & (data.prices <= 0)):
        raise ValueError('observed prices must be positive')
    if np.any(np.isfinite(data.volumes) & (data.volumes < 0)):
        raise ValueError('observed volumes must be nonnegative')
    if np.any(data.availability < ts[:, None]):
        raise ValueError('bar information cannot be available before bar timestamp')


def build_sample(data, index, horizons=HORIZONS, scales=SCALES):
    _validate(data)
    if not 0 <= index < len(data.timestamps):
        raise IndexError('sample index out of range')
    if not scales or any(s <= 0 for s in scales) or any(a >= b for a, b in zip(scales, scales[1:])):
        raise ValueError('scales must be positive and strictly increasing')
    if not horizons or any(h <= 0 for h in horizons):
        raise ValueError('horizons must be positive elapsed hours')
    as_of = int(data.timestamps[index])
    assets = len(data.asset_ids)
    features = np.zeros((assets, len(scales), len(FEATURE_NAMES)), dtype=np.float32)
    missing = np.ones_like(features, dtype=bool)
    feature_availability = np.full(features.shape, as_of, dtype=np.int64)
    ts = data.timestamps
    # Only prefix rows are even inspected for historical feature computation.
    prices = data.prices[:index+1]
    available = data.availability[:index+1] <= as_of
    known = np.isfinite(prices) & available
    returns = np.zeros_like(prices)
    valid_returns = np.zeros_like(known)
    if index:
        valid_returns[1:] = known[1:] & known[:-1] & (np.diff(ts[:index+1])[:, None] == 1)
        np.log(np.divide(prices[1:], prices[:-1], out=np.ones_like(prices[1:]),
                         where=valid_returns[1:]), out=returns[1:])
    previous = 0
    for si, scale in enumerate(scales):
        rows = np.flatnonzero((ts[:index+1] > as_of-scale) & (ts[:index+1] <= as_of-previous))
        for ai in range(assets):
            valid_rows = rows[valid_returns[rows, ai]]
            r = returns[valid_rows, ai]
            if len(r):
                features[ai, si, :5] = (r[0], r[-1], r.min(), r.max(), np.sqrt(np.sum(r*r)))
                missing[ai, si, :5] = False
            volume_rows = rows[available[rows, ai] & np.isfinite(data.volumes[rows, ai])]
            if len(volume_rows):
                features[ai, si, 5] = np.log1p(data.volumes[volume_rows, ai]).mean()
                missing[ai, si, 5] = False
            features[ai, si, 6] = len(r) / (scale-previous)
            features[ai, si, 7] = min(scale, as_of-int(ts[0])+1)
            missing[ai, si, 6:] = False
        previous = scale
    targets = np.zeros((assets, len(horizons)), dtype=np.float32)
    ends = np.broadcast_to(as_of + np.asarray(horizons, dtype=np.int64), targets.shape).copy()
    validity = np.zeros_like(targets, dtype=bool)
    for hi, horizon in enumerate(horizons):
        endpoint = int(np.searchsorted(ts, as_of+horizon))
        if endpoint >= len(ts) or ts[endpoint] != as_of+horizon:
            continue
        valid = known[index] & np.isfinite(data.prices[endpoint])
        # Endpoint bars must be published by the stated label endpoint.
        valid &= data.availability[endpoint] <= as_of+horizon
        validity[:, hi] = valid
        targets[valid, hi] = np.log(data.prices[endpoint, valid] / prices[index, valid])
    return Sample(f'{data.version}:{as_of}', data.venue, data.asset_ids, as_of,
                  feature_availability, features, missing, targets, ends, validity)


def chronological_split(samples, train_cutoff, validation_cutoff):
    """Purge any sample whose valid labels have not matured before its cutoff.

All assets at an origin stay together. Partially invalid labels stay masked;
fully invalid samples are excluded from training and validation.
"""
    if train_cutoff >= validation_cutoff:
        raise ValueError('train cutoff must precede validation cutoff')
    result = {'train': [], 'validation': [], 'test': []}
    for sample in sorted(samples, key=lambda s: s.as_of_timestamp):
        if sample.as_of_timestamp >= validation_cutoff:
            result['test'].append(sample)
            continue
        partition = 'train' if sample.as_of_timestamp < train_cutoff else 'validation'
        cutoff = train_cutoff if partition == 'train' else validation_cutoff
        endpoints = sample.label_end_timestamps[sample.label_validity]
        if len(endpoints) and np.all(endpoints < cutoff):
            result[partition].append(sample)
    return result
