"""Versioned own-asset CPU feature stores. No training or network side effects."""
from __future__ import annotations
import argparse
import hashlib
import json
import resource
import shutil
import time
from pathlib import Path
import numpy as np
from . import multiasset_contracts as C
from .highres_features import FeatureBuilder, flatten_inputs, _hash_array, _hash_file

PART_NAMES = tuple(p[0] for p in C.PARTITIONS)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def estimate_resources(source_rows, origin_rows, chunk_size=32):
    """Conservative peak working RAM includes loaded source and FeatureBuilder."""
    if min(source_rows, origin_rows) < 0 or chunk_size < 1:
        raise ValueError('Invalid resource dimensions')
    return dict(estimated_disk_bytes=int(origin_rows * (44000 + 128) + 1048576),
                estimated_peak_ram_bytes=int(source_rows * 320 + chunk_size * 880 * 10 * 160),
                source_rows=int(source_rows), origin_rows=int(origin_rows), chunk_size=chunk_size)


def _identity(grid, product_id):
    identity = C.product_identity(product_id)
    metadata = grid.metadata
    if (metadata.get('product_id') != product_id or metadata.get('asset') != product_id
            or metadata.get('venue') != C.VENUE or metadata.get('verified') is not True
            or not isinstance(metadata.get('provenance'), dict) or not metadata['provenance']):
        raise ValueError('Verified matching registry identity and provenance required')
    first = metadata.get('first_verified_open')
    observed = np.flatnonzero(np.isfinite(grid.candles[:, 3]) & (grid.candles[:, 3] > 0))
    if (type(first) is not int or not len(observed)
            or int(grid.open_seconds[observed[0]]) != first):
        raise ValueError('Verified first observed candle required; cannot invent prelisting history')
    if grid.open_seconds[0] < C.SOURCE_START:
        raise ValueError('Source begins before approved context scope')
    if grid.open_seconds[-1] + C.GRANULARITY > C.SOURCE_END:
        raise ValueError('Source extends beyond approved June 2025 scope')
    return identity


def _candidates(builder):
    times = np.arange(C.START, C.VALIDATION_END, 3600, dtype=np.int64)
    indices = (times - builder.closes[0]) // C.GRANULARITY
    first_open = builder.grid.metadata['first_verified_open']
    full = ((indices >= 17280) & (indices < len(builder.closes))
            & (times >= first_open + C.GRANULARITY + 1440*3600))
    current = np.zeros(len(times), bool)
    coverage = np.zeros(len(times), bool)
    rows = np.flatnonzero(full)
    ix = indices[rows]
    current[rows] = builder.close_good[ix]
    coverage[rows] = (builder.count[ix + 1] - builder.count[ix - 17280 + 1]) / 17280 >= C.MIN_RETURN_COVERAGE
    admitted = full & current & coverage
    counts = {}
    for name, begin, end in C.PARTITIONS:
        part = (times >= begin) & (times < end)
        counts[name] = dict(candidate_origins=int(part.sum()), incomplete_grid=int((part & ~full).sum()),
            current_close_missing=int((part & full & ~current).sum()),
            return_coverage_below_threshold=int((part & full & ~coverage).sum()),
            eligible_origins=int((part & admitted).sum()), exclusion_counts_overlap=True)
    return indices[admitted], counts


def _labels(grid, builder, indices):
    origins = builder.closes[indices]
    endpoints = origins[:, None] + np.asarray(C.HORIZONS)[None, :] * 3600
    available = endpoints + C.LATENCY_SECONDS
    partitions = np.array([PART_NAMES.index(C.partition(int(t))) for t in origins], dtype=np.int8)
    targets = np.zeros(endpoints.shape, dtype=np.float64)
    valid = np.zeros(endpoints.shape, dtype=bool)
    close = grid.candles[:, 3]
    for p, (_, _, cutoff) in enumerate(C.PARTITIONS):
        for h, horizon in enumerate(C.HORIZONS):
            future = indices + horizon * 12
            rows = np.flatnonzero((partitions == p) & (available[:, h] < cutoff) & (future < len(close)))
            rows = rows[builder.close_good[future[rows]]]
            valid[rows, h] = True
            targets[rows, h] = np.log(close[future[rows]]) - np.log(close[indices[rows]])
    return dict(origins=origins, forecast_available_at=origins + C.LATENCY_SECONDS,
                targets=targets, validlabels=valid, label_endpoints=endpoints,
                label_available_at=available, partitions=partitions)


def _array_contract(n):
    return dict(features=((n,880,10),'float32'), missingness=((n,880,10),'bool'),
        origins=((n,),'int64'), forecast_available_at=((n,),'int64'),
        targets=((n,3),'float64'), validlabels=((n,3),'bool'),
        label_endpoints=((n,3),'int64'), label_available_at=((n,3),'int64'),
        partitions=((n,),'int8'), mean=((880,10),'float64'), std=((880,10),'float64'),
        fit_counts=((880,10),'int64'), target_scales=((3,),'float64'), target_counts=((3,),'int64'))


def _publish(path, metadata):
    pending = path / '.metadata.json.tmp'
    pending.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    pending.replace(path / 'metadata.json')


def build_asset_store(grid, output, product_id, chunk_size=32):
    """Persist one verified asset; fit moments use rows with any mature fit label."""
    identity = _identity(grid, product_id)
    if chunk_size < 1:
        raise ValueError('Positive chunk size required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError('Destination must be empty; immutable stores are never overwritten')
    began, cpu = time.monotonic(), time.process_time()
    max_origins = max(0, min(C.VALIDATION_END, int(grid.open_seconds[-1])+300) - max(C.START, int(grid.open_seconds[0])+300+1440*3600)) // 3600 + 1
    estimate = estimate_resources(len(grid.open_seconds), max_origins, chunk_size)
    if shutil.disk_usage(output).free < estimate['estimated_disk_bytes']:
        raise OSError('Insufficient disk for estimated feature store')
    meminfo = Path('/proc/meminfo')
    if meminfo.exists():
        available = next(int(line.split()[1])*1024 for line in meminfo.read_text().splitlines() if line.startswith('MemAvailable:'))
        if available < estimate['estimated_peak_ram_bytes']:
            raise MemoryError('Insufficient RAM for bounded source preprocessing')
    builder = FeatureBuilder(grid)  # reviewed formulas, unchanged
    indices, counts = _candidates(builder)
    arrays = _labels(grid, builder, indices)
    fit = (arrays['partitions'] == 0) & arrays['validlabels'].any(axis=1)
    target_counts = arrays['validlabels'][fit].sum(axis=0, dtype=np.int64)
    base = dict(version=C.VERSION, layout=C.layout_metadata(), layout_hash=C.LAYOUT_HASH,
                partitions=[list(p) for p in C.PARTITIONS],
                identity=identity, source_metadata=grid.metadata, data_version=grid.data_version,
                data_hash=_digest([_hash_array(grid.open_seconds), _hash_array(grid.candles)]),
                estimates=estimate, counts=counts, complete=False)
    for p, name in enumerate(PART_NAMES):
        rows = arrays['partitions'] == p
        cutoff = C.PARTITIONS[p][2]
        future = indices[:,None] + np.asarray(C.HORIZONS)[None,:]*12
        in_source = future < len(grid.open_seconds)
        endpoint_good = np.zeros(in_source.shape, bool)
        endpoint_good[in_source] = builder.close_good[future[in_source]]
        mature = arrays['label_available_at'] < cutoff
        counts[name]['label_exclusion_causes_overlap'] = True
        counts[name]['label_not_mature_before_cutoff'] = (~mature[rows]).sum(axis=0).tolist()
        counts[name]['label_endpoint_outside_source'] = (~in_source[rows]).sum(axis=0).tolist()
        counts[name]['label_endpoint_missing'] = (in_source[rows] & ~endpoint_good[rows]).sum(axis=0).tolist()
        counts[name]['valid_labels_by_horizon'] = arrays['validlabels'][rows].sum(axis=0).tolist()
        counts[name]['invalid_labels_by_horizon'] = (~arrays['validlabels'][rows]).sum(axis=0).tolist()
    if not fit.any() or np.any(target_counts == 0):
        base.update(status='insufficient_fit_or_horizon_labels', target_counts=target_counts.tolist())
        _publish(output, base)
        return {'metadata': base}
    n = len(indices)
    features = np.lib.format.open_memmap(output/'features.npy', mode='w+', dtype='float32', shape=(n,880,10))
    masks = np.lib.format.open_memmap(output/'missingness.npy', mode='w+', dtype='bool', shape=(n,880,10))
    mean, m2 = np.zeros((880,10)), np.zeros((880,10))
    count = np.zeros((880,10), dtype=np.int64)
    for start in range(0,n,chunk_size):
        end = min(start+chunk_size,n)
        values, missing = builder.features(indices[start:end])
        features[start:end], masks[start:end] = values, missing
        for value, mask in zip(values[fit[start:end]], missing[fit[start:end]]):
            valid = ~mask
            count += valid
            delta = value - mean
            mean += np.where(valid, delta/np.maximum(count,1), 0)
            m2 += np.where(valid, delta*(value-mean), 0)
    std = np.sqrt(np.maximum(m2/np.maximum(count,1),0))
    std[std <= 1e-8] = 1
    for start in range(0,n,chunk_size):
        end = min(start+chunk_size,n)
        values = (np.asarray(features[start:end], dtype=np.float64)-mean)/std
        values[masks[start:end]] = 0
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite standardized features')
        features[start:end] = values
    features.flush(); masks.flush()
    target_scales = np.maximum(np.sqrt(np.sum(arrays['targets'][fit]**2 * arrays['validlabels'][fit],axis=0)/target_counts),1e-4)
    arrays.update(mean=mean,std=std,fit_counts=count,target_scales=target_scales,target_counts=target_counts)
    for name, value in arrays.items():
        np.save(output/(name+'.npy'),value,allow_pickle=False)
    base.update(shape=[n,880,10], status='complete', complete=True,
        horizon_scales=target_scales.tolist(),
        preprocessing_fit_rows=int(fit.sum()), scaler_fit_rule='eligible fit rows with at least one matured valid label',
        preprocessing_hash=_digest([_hash_array(arrays[k]) for k in ('mean','std','fit_counts','target_scales','target_counts')]),
        payloads={name:dict(shape=list(shape),dtype=dtype,sha256=_hash_file(output/(name+'.npy')))
                  for name,(shape,dtype) in _array_contract(n).items()},
        metrics=dict(wall_seconds=time.monotonic()-began,cpu_seconds=time.process_time()-cpu,
                     process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                     actual_disk_bytes=sum(p.stat().st_size for p in output.iterdir() if p.is_file())))
    base['manifest_hash'] = _digest(base)
    _publish(output,base)
    return load_asset_store(output,product_id)


def load_asset_store(output, product_id=None):
    """Hash-check canonical schema, registry identity and all payloads before mapping."""
    output = Path(output)
    try:
        meta = json.loads((output/'metadata.json').read_text())
        if meta.get('complete') is not True or meta.get('status') != 'complete':
            raise ValueError('Incomplete or insufficient feature store')
        unsigned = {k:v for k,v in meta.items() if k != 'manifest_hash'}
        if meta['manifest_hash'] != _digest(unsigned):
            raise ValueError('Manifest integrity failure')
        identity = C.product_identity(meta['identity']['product_id'])
        if meta['identity'] != identity or (product_id is not None and identity['product_id'] != product_id):
            raise ValueError('Registry identity mismatch')
        source = meta['source_metadata']
        if (source.get('product_id') != identity['product_id'] or source.get('asset') != identity['product_id']
                or source.get('venue') != C.VENUE or source.get('verified') is not True
                or type(source.get('first_verified_open')) is not int
                or not isinstance(source.get('provenance'),dict) or not source['provenance']):
            raise ValueError('Source registry identity/provenance mismatch')
        if meta['layout_hash'] != C.LAYOUT_HASH or meta['layout'] != C.layout_metadata() or meta['version'] != C.VERSION or meta['partitions'] != [list(p) for p in C.PARTITIONS]:
            raise ValueError('Noncanonical store layout')
        n = meta['shape'][0]
        if type(n) is not int or n < 1 or meta['shape'] != [n,880,10]:
            raise ValueError('Invalid store dimensions')
        contract = _array_contract(n)
        if set(meta['payloads']) != set(contract):
            raise ValueError('Noncanonical payload set')
        store = {'metadata':meta}
        for name,(shape,dtype) in contract.items():
            entry, path = meta['payloads'][name], output/(name+'.npy')
            if entry['shape'] != list(shape) or entry['dtype'] != dtype or entry['sha256'] != _hash_file(path):
                raise ValueError('Payload integrity failure: '+name)
            value = np.load(path,mmap_mode='r',allow_pickle=False)
            if value.shape != shape or value.dtype != np.dtype(dtype):
                raise ValueError('Payload schema failure: '+name)
            store[name] = value
        if _digest([_hash_array(store[k]) for k in ('mean','std','fit_counts','target_scales','target_counts')]) != meta['preprocessing_hash']:
            raise ValueError('Preprocessing integrity failure')
        if (not np.isfinite(store['mean']).all() or not np.isfinite(store['std']).all()
                or np.any(store['std'] <= 0) or np.any(store['fit_counts'] < 0)
                or not np.isfinite(store['target_scales']).all() or np.any(store['target_scales'] < 1e-4)
                or np.any(store['target_counts'] <= 0)):
            raise ValueError('Invalid fitted preprocessing')
        store['partitionindices'] = {name:np.flatnonzero((store['partitions']==p) & store['validlabels'].any(axis=1)) for p,name in enumerate(PART_NAMES)}
        return store
    except (OSError,KeyError,TypeError,IndexError,json.JSONDecodeError) as exc:
        raise ValueError('Malformed or incomplete store') from exc


def load_batch(store, rows, flatten=False):
    """Copy only requested CPU batch; persistent missing flags remain bool."""
    rows = np.asarray(rows,dtype=np.int64)
    if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= len(store['origins'])):
        raise ValueError('Invalid batch rows')
    result = {k:np.asarray(store[k][rows]) for k in ('origins','forecast_available_at','features','missingness','targets','validlabels','label_endpoints','label_available_at')}
    meta = store['metadata']
    result.update(product_id=meta['identity']['product_id'],venue=C.VENUE,data_version=meta['data_version'],layout_hash=C.LAYOUT_HASH,
                  partition=np.asarray(PART_NAMES)[store['partitions'][rows]], eligible=np.ones(len(rows),bool), exclusion_reasons=[[] for _ in rows])
    result['origin'] = result.pop('origins')
    if flatten:
        result['inputs'] = flatten_inputs(result['features'],result['missingness'])
    return result


def balanced_epoch(stores, batch_size=32, seed=7, epoch=0, flatten=False):
    """Uniform asset then uniform eligible fit row WITH replacement per draw."""
    if batch_size < 1 or epoch < 0 or seed < 0:
        raise ValueError('Invalid sampler parameters')
    if any(k != s['metadata']['identity']['product_id'] for k,s in stores.items()):
        raise ValueError('Sampler registry key does not match source asset')
    assets = sorted(k for k,s in stores.items() if len(s['partitionindices']['fit']))
    if not assets:
        raise ValueError('No eligible fit assets')
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,epoch])))
    draws = len(assets)*max(len(stores[k]['partitionindices']['fit']) for k in assets)
    batch = []
    for _ in range(draws):
        asset = assets[int(rng.integers(len(assets)))]
        fit = stores[asset]['partitionindices']['fit']
        row = int(fit[int(rng.integers(len(fit)))])
        batch.append((asset,row))
        if len(batch) == batch_size:
            yield [load_batch(stores[a],[r],flatten) for a,r in batch]
            batch = []
    if batch:
        yield [load_batch(stores[a],[r],flatten) for a,r in batch]


def evaluation_batches(stores, partition, batch_size=32, flatten=False):
    if partition not in PART_NAMES or partition == 'fit' or batch_size < 1:
        raise ValueError('Expected dev/calibration/validation and positive batch size')
    for asset in sorted(stores):
        if asset != stores[asset]['metadata']['identity']['product_id']:
            raise ValueError('Evaluation registry key does not match source asset')
        rows = stores[asset]['partitionindices'][partition]
        for start in range(0,len(rows),batch_size):
            yield load_batch(stores[asset],rows[start:start+batch_size],flatten)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-root',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--products',nargs='+',default=list(C.PRODUCTS))
    parser.add_argument('--chunk-size',type=int,default=32)
    args = parser.parse_args()
    from .multiasset_ingestion import load_asset_grid
    summary = {}
    for product in args.products:
        grid = load_asset_grid(args.cache_root,product)
        store = build_asset_store(grid,Path(args.output)/product,product,args.chunk_size)
        summary[product] = store['metadata']
        del store,grid
    print(json.dumps(summary,indent=2,sort_keys=True))


if __name__ == '__main__':
    main()
