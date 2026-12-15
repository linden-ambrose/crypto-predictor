"""Causal, disk-backed LTC 60-day inputs; no market data or GPU side effects."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from .highres_contracts import (END, GRANULARITY, HORIZONS, LATENCY_SECONDS,
    LEFT, RIGHT, LAYOUT_HASH, MIN_RETURN_COVERAGE, PARTITIONS, START,
    HighResGrid, layout_metadata)


class FixtureHighResGrid(HighResGrid):
    """The same public grid contract, explicitly for synthetic correctness tests."""


def flatten_inputs(features, missingness):
    """Bucket-major values then missing flags, accepting NumPy or torch arrays."""
    if features.shape != missingness.shape or features.shape[-2:] != (880, 10):
        raise ValueError('Expected matching [...,880,10] feature and mask arrays')
    if type(features).__module__.startswith('torch'):
        import torch
        return torch.cat((features, missingness.to(features.dtype)), dim=-1).flatten(-2)
    return np.concatenate((features, np.asarray(missingness, dtype=features.dtype)), axis=-1).reshape(*features.shape[:-2], 17600)


def _hash_array(array):
    digest = hashlib.sha256()
    array = np.asarray(array)
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    for start in range(0, len(array), 8192):
        digest.update(np.ascontiguousarray(array[start:start + 8192]).tobytes())
    return digest.hexdigest()


def _hash_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _array_contract(n):
    return {
        'features': ((n,880,10), 'float32'),
        'missingness': ((n,880,10), 'bool'),
        'origins': ((n,), 'int64'), 'forecasts': ((n,), 'int64'),
        'targets': ((n,len(HORIZONS)), 'float64'),
        'validlabels': ((n,len(HORIZONS)), 'bool'),
        'label_endpoints': ((n,len(HORIZONS)), 'int64'),
        'partitions': ((n,), 'int8'), 'mean': ((880,10), 'float64'),
        'std': ((880,10), 'float64'), 'fit_counts': ((880,10), 'int64')}


def _partition_contract():
    return [dict(name=n, begin=b, end=e, label_maturity='endpoint strictly before partition end') for n,b,e in PARTITIONS]


def _preprocessing_hash(mean, std, count):
    return hashlib.sha256((_hash_array(mean) + _hash_array(std) + _hash_array(count) + LAYOUT_HASH).encode()).hexdigest()


def _prefix(values):
    return np.r_[0., np.cumsum(values, dtype=np.float64)]


class FeatureBuilder:
    """One source preprocessing pass; each batch uses bounded indexed summaries."""
    def __init__(self, grid):
        self.grid = grid
        self.closes = grid.open_seconds + GRANULARITY
        low, high, _, close, volume = grid.candles.T
        good = np.isfinite(close) & (close > 0)
        valid = good & np.r_[False, good[:-1]]
        self.returns = np.full(len(close), np.nan)
        indices = np.flatnonzero(valid)
        self.returns[indices] = np.log(close[indices]) - np.log(close[indices - 1])
        self.close_good = good
        self.count = _prefix(valid)
        self.total = _prefix(np.nan_to_num(self.returns))
        self.squares = _prefix(np.nan_to_num(self.returns) ** 2)
        vol_good = good & np.isfinite(volume) & (volume >= 0)
        range_good = good & np.isfinite(low) & np.isfinite(high) & (low > 0) & (high >= low)
        self.volume_count = _prefix(vol_good)
        self.volume = _prefix(np.log1p(np.where(vol_good, volume, 0)))
        self.range_count = _prefix(range_good)
        self.ranges = _prefix(np.where(range_good, (high - low) / np.where(good, close, 1), 0))
        positions = np.arange(len(close))
        self.previous = np.maximum.accumulate(np.where(valid, positions, -1))
        self.following = np.minimum.accumulate(np.where(valid, positions, len(close))[::-1])[::-1]
        self.extrema = {}
        # Small bounded rolling windows, precomputed once, independent of origins.
        for width in np.unique((RIGHT - LEFT) // GRANULARITY):
            mins = np.full(len(close), np.nan)
            maxs = np.full(len(close), np.nan)
            for start in range(int(width) - 1, len(close), 8192):
                end = min(start + 8192, len(close))
                windows = np.lib.stride_tricks.sliding_window_view(self.returns[start - int(width) + 1:end], int(width))
                mins[start:end] = np.min(np.where(np.isnan(windows), np.inf, windows), axis=1)
                maxs[start:end] = np.max(np.where(np.isnan(windows), -np.inf, windows), axis=1)
            self.extrema[int(width)] = (mins, maxs)

    def origin_indices(self):
        times = np.arange(START, END, 3600, dtype=np.int64)
        index = (times - self.closes[0]) // GRANULARITY
        full = (index - 17280 >= 0) & (index < len(self.closes))
        candidates = index[full]
        current = self.close_good[candidates]
        coverage = (self.count[candidates + 1] - self.count[candidates - 17280 + 1]) / 17280
        admitted = current & (coverage >= MIN_RETURN_COVERAGE)
        exclusions = dict(candidate_origins=len(times), incomplete_grid=int((~full).sum()),
                          current_close_missing=int((~current).sum()),
                          return_coverage_below_threshold=int((coverage < MIN_RETURN_COVERAGE).sum()),
                          eligible_origins=int(admitted.sum()),
                          exclusion_counts_overlap=True)
        return candidates[admitted], exclusions

    def features(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        a = indices[:, None] + LEFT[None, :] // GRANULARITY + 1
        b = indices[:, None] + RIGHT[None, :] // GRANULARITY + 1
        if np.any(a < 1) or np.any(b > len(self.closes)):
            raise ValueError('Full 60-day grid and predecessor close required')
        count = self.count[b] - self.count[a]
        x = np.zeros((*a.shape, 10), dtype=np.float64)
        mask = np.zeros(x.shape, dtype=bool)
        mask[..., :6] = count[..., None] == 0
        first = np.minimum(self.following[a], len(self.closes) - 1)
        last = np.maximum(self.previous[b - 1], 0)
        x[..., 0] = self.returns[first]
        x[..., 1] = self.returns[last]
        for width, (mins, maxs) in self.extrema.items():
            columns = (RIGHT - LEFT) // GRANULARITY == width
            x[:, columns, 2] = mins[b[:, columns] - 1]
            x[:, columns, 3] = maxs[b[:, columns] - 1]
        x[..., 4] = self.total[b] - self.total[a]
        x[..., 5] = np.sqrt(np.maximum(0, self.squares[b] - self.squares[a]))
        volumes = self.volume_count[b] - self.volume_count[a]
        x[..., 6] = (self.volume[b] - self.volume[a]) / np.maximum(volumes, 1)
        mask[..., 6] = volumes == 0
        x[..., 7] = count / (b - a)
        x[..., 8] = (b - a) * GRANULARITY / 3600
        ranges = self.range_count[b] - self.range_count[a]
        x[..., 9] = (self.ranges[b] - self.ranges[a]) / np.maximum(ranges, 1)
        mask[..., 9] = ranges == 0
        x[mask] = 0
        return x, mask


def _save(output, name, value):
    np.save(output / (name + '.npy'), value, allow_pickle=False)


def build_store(grid, output, chunk_size=64):
    """Write standardized memmaps and fit-only scaler; holdout gets no targets."""
    if chunk_size < 1:
        raise ValueError('Positive chunk_size required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError('Feature destination must be empty; never overwrite a cache')
    estimated_ram = len(grid.open_seconds) * 320 + chunk_size * 880 * 10 * 160
    meminfo = Path('/proc/meminfo')
    if meminfo.exists():
        available = next((int(line.split()[1]) * 1024 for line in meminfo.read_text().splitlines() if line.startswith('MemAvailable:')), None)
        if available is not None and available < estimated_ram:
            raise MemoryError(f'Insufficient available RAM: need approximately {estimated_ram} bytes')
    builder = FeatureBuilder(grid)
    indices, exclusions = builder.origin_indices()
    origins = builder.closes[indices]
    shape = (len(indices), 880, 10)
    estimated_bytes = len(indices) * (880 * 10 * 5 + 128) + 1024 * 1024
    if shutil.disk_usage(output).free < estimated_bytes:
        raise OSError(f'Insufficient disk: need approximately {estimated_bytes} bytes')
    if not len(indices):
        raise ValueError('No eligible origins')
    features = np.lib.format.open_memmap(output / 'features.npy', mode='w+', dtype='float32', shape=shape)
    missingness = np.lib.format.open_memmap(output / 'missingness.npy', mode='w+', dtype='bool', shape=shape)
    fit = (origins >= PARTITIONS[0][1]) & (origins < PARTITIONS[0][2])
    count = np.zeros((880, 10), dtype=np.int64)
    mean = np.zeros((880, 10))
    m2 = np.zeros((880, 10))
    for start in range(0, len(indices), chunk_size):
        end = min(start + chunk_size, len(indices))
        values, masks = builder.features(indices[start:end])
        features[start:end] = values
        missingness[start:end] = masks
        # Stable online moments; missing observations never enter either moment.
        for value, mask in zip(values[fit[start:end]], masks[fit[start:end]]):
            valid = ~mask
            count += valid
            delta = value - mean
            mean += np.where(valid, delta / np.maximum(count, 1), 0)
            m2 += np.where(valid, delta * (value - mean), 0)
    if not fit.any():
        raise ValueError('No fit partition origins available to fit preprocessing')
    std = np.sqrt(np.maximum(0, m2 / np.maximum(count, 1)))
    std = np.where(std > 1e-8, std, 1.)
    for start in range(0, len(indices), chunk_size):
        end = min(start + chunk_size, len(indices))
        values = (np.asarray(features[start:end], dtype=np.float64) - mean) / std
        values[missingness[start:end]] = 0
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite standardized features')
        features[start:end] = values
    features.flush()
    missingness.flush()
    targets = np.zeros((len(indices), len(HORIZONS)), dtype=np.float64)
    labels = np.zeros(targets.shape, dtype=bool)
    partitions = np.full(len(indices), -1, dtype=np.int8)
    endpoints = origins[:, None] + np.array(HORIZONS)[None, :] * 3600
    close = grid.candles[:, 3]
    for p, (_, begin, end) in enumerate(PARTITIONS):
        rows = np.flatnonzero((origins >= begin) & (origins < end))
        partitions[rows] = p
        for h, horizon in enumerate(HORIZONS):
            future = indices[rows] + horizon * 12
            mature = (endpoints[rows, h] < end) & (future < len(close))
            selected = rows[mature]
            future = future[mature]
            valid = builder.close_good[future]
            selected, future = selected[valid], future[valid]
            labels[selected, h] = True
            targets[selected, h] = np.log(close[future]) - np.log(close[indices[selected]])
    for name, value in dict(origins=origins, forecasts=origins + LATENCY_SECONDS,
                            targets=targets, validlabels=labels, label_endpoints=endpoints,
                            partitions=partitions, mean=mean, std=std, fit_counts=count).items():
        _save(output, name, value)
    data_hash = hashlib.sha256((_hash_array(grid.open_seconds) + _hash_array(grid.candles)).encode()).hexdigest()
    preprocessing_hash = _preprocessing_hash(mean, std, count)
    metadata = dict(layout=layout_metadata(), layout_hash=LAYOUT_HASH,
        preprocessing_hash=preprocessing_hash, data_hash=data_hash,
        data_version=grid.data_version, source_metadata=grid.metadata,
        shape=list(shape), dtype='float32', missingness_true_means='unavailable',
        exclusions=exclusions, partitions=_partition_contract(),
        holdout='2025H2 availability only; targets zero and validlabels false',
        scaler='per bucket per feature fit-only population std; std<=1e-8 becomes1; missing excluded',
        estimated_disk_bytes=estimated_bytes, estimated_peak_builder_bytes=estimated_ram,
        chunk_size=chunk_size)
    metadata['payloads'] = {name: dict(sha256=_hash_file(output / (name + '.npy')),
        shape=list(expected_shape), dtype=dtype)
        for name,(expected_shape,dtype) in _array_contract(len(indices)).items()}
    metadata['complete'] = True
    # The marker is published last and atomically: partial arrays are never loadable.
    pending = output / '.metadata.json.tmp'
    pending.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    pending.replace(output / 'metadata.json')
    return load_store(output)


def load_store(output):
    """Verify every immutable payload against the completion manifest before use."""
    output = Path(output)
    try:
        metadata = json.loads((output / 'metadata.json').read_text())
        if metadata.get('complete') is not True:
            raise ValueError('Incomplete feature store')
        if (metadata['layout_hash'] != LAYOUT_HASH or metadata['layout'] != layout_metadata()
                or metadata['partitions'] != _partition_contract() or metadata['dtype'] != 'float32'):
            raise ValueError('Feature metadata differs from canonical contract')
        shape = metadata['shape']
        if (not isinstance(shape, list) or len(shape) != 3 or type(shape[0]) is not int
                or shape[0] < 1 or shape[1:] != [880,10]):
            raise ValueError('Invalid feature shape')
        contract = _array_contract(shape[0])
        if set(metadata['payloads']) != set(contract):
            raise ValueError('Missing or unexpected payload manifest entries')
        store = {'metadata': metadata}
        for name,(expected_shape,dtype) in contract.items():
            entry = metadata['payloads'][name]
            if entry['shape'] != list(expected_shape) or entry['dtype'] != dtype:
                raise ValueError(f'Noncanonical payload manifest: {name}')
            path = output / (name + '.npy')
            if _hash_file(path) != entry['sha256']:
                raise ValueError(f'Payload integrity failure: {name}')
            array = np.load(path, mmap_mode='r', allow_pickle=False)
            if array.shape != expected_shape or array.dtype != np.dtype(dtype):
                raise ValueError(f'Payload shape/dtype failure: {name}')
            store[name] = array
        if (not np.isfinite(store['mean']).all() or not np.isfinite(store['std']).all()
                or np.any(store['std'] <= 0) or np.any(store['fit_counts'] < 0)):
            raise ValueError('Invalid preprocessing payload')
        if _preprocessing_hash(store['mean'],store['std'],store['fit_counts']) != metadata['preprocessing_hash']:
            raise ValueError('Preprocessing integrity failure')
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError('Incomplete or malformed feature store') from error
    store['partitionindices'] = {name: np.flatnonzero(store['partitions'] == p) for p,(name,_,_) in enumerate(PARTITIONS)}
    store['partitionindices']['holdout_availability'] = np.flatnonzero(store['partitions'] == -1)
    return store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--chunk-size', type=int, default=64)
    args = parser.parse_args()
    from .coinbase_highres import load_grid
    store = build_store(load_grid(args.cache), args.output, args.chunk_size)
    print(json.dumps(store['metadata'], indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
