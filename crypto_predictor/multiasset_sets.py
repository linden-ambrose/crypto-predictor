"""Synchronized multi-asset sets over the verified per-asset 60-day stores.

CPU-only, read-only adapter. It reuses the approved own-asset stores
(`multiasset_store`): their standardized [880,10] features and missing flags,
bucket-major 17,600 flattening, fit-only scalers and fit-only target scales,
labels and partitions. It adds no feature, scaler or label computation.

For each hourly forecast origin T every selected asset is looked up at exactly
T. An asset is input-available iff its store holds an admitted row at T; that
admission (60-day grid, observed close at T, >=95% return coverage, no
prelisting window) depends only on candles closing at or before T, and all
information is assumed published by T+60 s. Label validity never feeds the
input mask. Absent assets get zero features and False availability; missing
labels are NaN with False validity, never zero returns. Asset IDs are indices
in an explicit venue:product registry, so identity is independent of array
position; `to_model_inputs` requires the consuming model's registry and rejects
any mismatch (check_registry_binding). Duplicate origins in one batch are
rejected. Target validity only selects scored cells/origins (label_selection
discloses the counts by cause). Only fit/dev/calibration/validation exist; the Jul-Dec 2025 final
holdout is neither materialized nor addressable.

The selected universe is a deliberately chosen set of currently listed
products; it is NOT established to be survivorship-free.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import multiasset_contracts as C
from . import multiasset_store as S
from .highres_features import flatten_inputs, _hash_array, _hash_file

SPLITS = tuple(name for name, _, _ in C.PARTITIONS)
SPLIT_BOUNDS = {name: (begin, end) for name, begin, end in C.PARTITIONS}
INPUT_SIZE = 17600
MAX_BATCH_ORIGINS = 64
# Dataset approval: router task multiasset-artifacts-v1 (verified), QA report
# docs/QA_MULTIASSET_ARTIFACTS.md, approval snapshot binds this index digest.
APPROVED_INDEX_SHA256 = '6d253175387d9e67e5860bec4183e51ea0adb3891d2448316c4f07644123c136'
APPROVED_DATASET_TASK = 'multiasset-artifacts-v1'
APPROVED_QA_REPORT_SHA256 = '751638a667abedeb1e312a09147c130d7f34305116b07f0d9eb6e3f4832a9913'
LARGE_PAYLOADS = ('features', 'missingness')
SURVIVORSHIP = 'selected currently-listed Coinbase USD products; not established to be survivorship-free'


def registry_key(product):
    C.product_identity(product)
    return C.VENUE + ':' + product


def canonical_registry_keys():
    """Stable identity registry: canonical candidate order, never selection order."""
    return tuple(registry_key(p) for p in C.PRODUCTS)


def _npy_header(path):
    with open(path, 'rb') as stream:
        version = np.lib.format.read_magic(stream)
        reader = {(1, 0): np.lib.format.read_array_header_1_0,
                  (2, 0): np.lib.format.read_array_header_2_0}.get(version)
        if reader is None:
            raise ValueError('unsupported .npy version')
        shape, fortran, dtype = reader(stream)
        return tuple(shape), bool(fortran), np.dtype(dtype), stream.tell()


def open_store_evidence(path, product, index_path, *, index_sha256=APPROVED_INDEX_SHA256):
    """Open one store reusing the approved full-hash evidence for large payloads.

    The approved index (bound to the dataset approval) must hash exactly to
    `index_sha256`; the store manifest must match the index; every small payload
    is rehashed. Feature/missingness bytes are NOT rehashed here: their manifest
    hashes must equal the approved index and their .npy headers/sizes must be
    canonical. Use multiasset_store.load_asset_store for a full rehash.
    """
    path, index_path = Path(path), Path(index_path)
    index_bytes = index_path.read_bytes()
    if hashlib.sha256(index_bytes).hexdigest() != index_sha256:
        raise ValueError('artifact index does not match the approved digest')
    index = json.loads(index_bytes)
    if index.get('dataset_version') != C.VERSION or index.get('layout_hash') != C.LAYOUT_HASH:
        raise ValueError('index dataset/layout differs from canonical contract')
    entries = [p for p in index['products'] if p.get('product_id') == product]
    if len(entries) != 1 or entries[0].get('status') != 'complete':
        raise ValueError('product absent from approved index: ' + str(product))
    entry = entries[0]
    meta_bytes = (path / 'metadata.json').read_bytes()
    if hashlib.sha256(meta_bytes).hexdigest() != entry['store_metadata']['sha256']:
        raise ValueError('store manifest differs from approved index: ' + product)
    try:
        meta = json.loads(meta_bytes)
        if meta.get('complete') is not True or meta.get('status') != 'complete':
            raise ValueError('incomplete store')
        if meta['manifest_hash'] != S._digest({k: v for k, v in meta.items() if k != 'manifest_hash'}):
            raise ValueError('manifest integrity failure')
        identity = C.product_identity(product)
        if meta['identity'] != identity or meta['source_metadata'].get('verified') is not True:
            raise ValueError('registry identity mismatch')
        if (meta['layout_hash'] != C.LAYOUT_HASH or meta['layout'] != C.layout_metadata()
                or meta['version'] != C.VERSION or meta['partitions'] != [list(p) for p in C.PARTITIONS]):
            raise ValueError('noncanonical store layout')
        if meta['data_version'] != entry['data_version'] or meta['preprocessing_hash'] != entry['preprocessing_hash']:
            raise ValueError('store provenance differs from approved index')
        n = meta['shape'][0]
        contract = S._array_contract(n)
        if set(meta['payloads']) != set(contract) or set(entry['payloads']) != set(contract):
            raise ValueError('noncanonical payload set')
        store = {'metadata': meta}
        for name, (shape, dtype) in contract.items():
            manifest, approved, file = meta['payloads'][name], entry['payloads'][name], path / (name + '.npy')
            if manifest != approved or manifest['shape'] != list(shape) or manifest['dtype'] != dtype:
                raise ValueError('payload manifest differs from approved index: ' + name)
            if name in LARGE_PAYLOADS:
                header_shape, fortran, header_dtype, offset = _npy_header(file)
                expected = offset + int(np.prod(shape)) * np.dtype(dtype).itemsize
                if header_shape != shape or fortran or header_dtype != np.dtype(dtype) or file.stat().st_size != expected:
                    raise ValueError('large payload header/size failure: ' + name)
            elif _hash_file(file) != manifest['sha256']:
                raise ValueError('payload integrity failure: ' + name)
            value = np.load(file, mmap_mode='r', allow_pickle=False)
            if value.shape != shape or value.dtype != np.dtype(dtype):
                raise ValueError('payload schema failure: ' + name)
            store[name] = value
        if S._digest([_hash_array(store[k]) for k in ('mean', 'std', 'fit_counts', 'target_scales', 'target_counts')]) != meta['preprocessing_hash']:
            raise ValueError('preprocessing integrity failure')
    except (OSError, KeyError, TypeError, IndexError, json.JSONDecodeError) as exc:
        raise ValueError('malformed or incomplete store: ' + product) from exc
    store['verification'] = dict(mode='approved-evidence', index_sha256=index_sha256,
                                 dataset_task=APPROVED_DATASET_TASK, qa_report_sha256=APPROVED_QA_REPORT_SHA256,
                                 large_payloads_rehashed=False)
    return store


def open_stores(store_root, products, *, verify='evidence', index_path=None):
    """Open selected per-asset stores memory-mapped; verify='full' rehashes everything."""
    stores = {}
    for product in products:
        path = Path(store_root) / product
        if verify == 'full':
            store = S.load_asset_store(path, product)
            store['verification'] = dict(mode='full-rehash', large_payloads_rehashed=True)
        elif verify == 'evidence':
            if index_path is None:
                raise ValueError('approved artifact index required for evidence verification')
            store = open_store_evidence(path, product, index_path)
        else:
            raise ValueError("verify must be 'full' or 'evidence'")
        stores[product] = store
    return stores


def _validate_store(product, store):
    """Cheap chronology/label/scale checks on small arrays; rejects tampered dicts."""
    meta = store['metadata']
    if meta['identity']['product_id'] != product or meta['layout_hash'] != C.LAYOUT_HASH:
        raise ValueError('store identity/layout mismatch: ' + product)
    origins = np.asarray(store['origins'], dtype=np.int64)
    n = len(origins)
    if n < 1 or np.any(np.diff(origins) <= 0) or np.any(origins % 3600):
        raise ValueError('origins must be strictly increasing exact UTC hours: ' + product)
    if origins[0] < C.START or origins[-1] >= C.VALIDATION_END:
        raise ValueError('origins outside approved fit..validation scope (holdout never allowed): ' + product)
    if store['features'].shape != (n, 880, 10) or store['missingness'].shape != (n, 880, 10):
        raise ValueError('feature payload shape mismatch: ' + product)
    if not np.array_equal(np.asarray(store['forecast_available_at']), origins + C.LATENCY_SECONDS):
        raise ValueError('forecast availability must be origin+60s: ' + product)
    expected_parts = np.full(n, -1, dtype=np.int64)
    for p, (_, begin, end) in enumerate(C.PARTITIONS):
        expected_parts[(origins >= begin) & (origins < end)] = p
    partitions = np.asarray(store['partitions'], dtype=np.int64)
    if not np.array_equal(partitions, expected_parts):
        raise ValueError('partition assignment differs from origin chronology: ' + product)
    endpoints = origins[:, None] + np.asarray(C.HORIZONS)[None, :] * 3600
    if (not np.array_equal(np.asarray(store['label_endpoints']), endpoints)
            or not np.array_equal(np.asarray(store['label_available_at']), endpoints + C.LATENCY_SECONDS)):
        raise ValueError('label endpoint/availability contract violated: ' + product)
    valid = np.asarray(store['validlabels'], dtype=bool)
    cutoff = np.asarray([C.PARTITIONS[p][2] for p in partitions])[:, None]
    if np.any(valid & (endpoints + C.LATENCY_SECONDS >= cutoff)):
        raise ValueError('valid label not matured before its partition cutoff: ' + product)
    targets = np.asarray(store['targets'], dtype=np.float64)
    if not np.isfinite(targets[valid]).all():
        raise ValueError('nonfinite valid target: ' + product)
    # Target scales are reused, not refit; confirm they come from fit rows only.
    fit = (partitions == 0) & valid.any(axis=1)
    counts = valid[fit].sum(axis=0)
    scales = np.asarray(store['target_scales'], dtype=np.float64)
    if (not np.array_equal(counts, np.asarray(store['target_counts'])) or np.any(counts <= 0)
            or not np.allclose(scales, np.maximum(np.sqrt(np.sum(np.where(valid[fit], targets[fit], 0) ** 2, axis=0) / counts), 1e-4), rtol=1e-12, atol=0)):
        raise ValueError('target scales are not the fit-only scales: ' + product)
    return origins, partitions, valid, scales


class SynchronizedSets:
    """Per-origin synchronized asset sets; deterministic and asset-order independent."""

    def __init__(self, stores, products, *, registry_keys=None, min_available_assets=1):
        products = tuple(products)
        if not products or len(set(products)) != len(products):
            raise ValueError('nonempty unique product selection required')
        if type(min_available_assets) is not int or not 1 <= min_available_assets <= len(products):
            raise ValueError('min_available_assets must be in [1, number of selected assets]')
        keys = tuple(registry_keys) if registry_keys is not None else canonical_registry_keys()
        if len(set(keys)) != len(keys):
            raise ValueError('registry keys must be unique')
        self.products, self.registry_keys = products, keys
        self.asset_keys = tuple(registry_key(p) for p in products)
        missing = [k for k in self.asset_keys if k not in keys]
        if missing:
            raise ValueError('selected assets absent from registry: ' + ','.join(missing))
        self.asset_ids = np.asarray([keys.index(k) for k in self.asset_keys], dtype=np.int64)
        self.min_available_assets = min_available_assets
        self.stores, self._scales, self._validity, self._origins = {}, [], [], []
        for product in products:
            if product not in stores:
                raise ValueError('store missing for selected product: ' + product)
            origins, _, valid, scales = _validate_store(product, stores[product])
            self.stores[product] = stores[product]
            self._origins.append(origins)
            self._validity.append(valid)
            self._scales.append(scales)
        self.target_scales = np.stack(self._scales)
        self._split = {name: self._index_split(name) for name in SPLITS}

    def _lookup(self, times):
        rows = np.full((len(times), len(self.products)), -1, dtype=np.int64)
        for j, origins in enumerate(self._origins):
            position = np.clip(np.searchsorted(origins, times), 0, len(origins) - 1)
            hit = origins[position] == times
            rows[hit, j] = position[hit]
        return rows

    def _index_split(self, name):
        begin, end = SPLIT_BOUNDS[name]
        times = np.arange(begin, end, 3600, dtype=np.int64)
        rows = self._lookup(times)
        available = rows >= 0
        target_valid = np.zeros((len(times), len(self.products), len(C.HORIZONS)), dtype=bool)
        for j, valid in enumerate(self._validity):
            target_valid[available[:, j], j] = valid[rows[available[:, j], j]]
        n_available = available.sum(axis=1)
        any_target = target_valid.any(axis=(1, 2))
        no_input = n_available == 0
        below = ~no_input & (n_available < self.min_available_assets)
        context_ok = n_available >= self.min_available_assets
        no_target = context_ok & ~any_target
        eligible = context_ok & any_target
        e = eligible
        counts = dict(
            split=name, begin=int(begin), end_exclusive=int(end), candidate_origins=int(len(times)),
            excluded_no_input_available=int(no_input.sum()),
            excluded_below_min_available_assets=int(below.sum()),
            excluded_no_valid_target=int(no_target.sum()),
            eligible_origins=int(e.sum()), context_only_origins=int(context_ok.sum()),
            exclusions_exclusive=True, min_available_assets=self.min_available_assets,
            all_selected_available_origins=int((e & (n_available == len(self.products))).sum()),
            available_assets_histogram={str(k): int((e & (n_available == k)).sum()) for k in range(1, len(self.products) + 1)},
            per_asset={p: dict(input_available_origins=int((e & available[:, j]).sum()),
                               context_only_origins=int((e & available[:, j] & ~target_valid[:, j].any(axis=1)).sum()),
                               valid_targets_by_horizon=target_valid[e, j].sum(axis=0).tolist())
                       for j, p in enumerate(self.products)},
            valid_target_cells_by_horizon=target_valid[e].sum(axis=(0, 1)).tolist())
        return dict(times=times, rows=rows, eligible=eligible, context_ok=context_ok, counts=counts,
                    target_valid=target_valid)

    def eligibility(self):
        return {name: self._split[name]['counts'] for name in SPLITS}

    def label_selection(self):
        """Disclose the scored population and the label-availability selection.

        Target validity selects scored cells and drops origins with zero valid
        cells; it never feeds features, identities, input_available or the
        attention mask. A cell of an input-available asset is unscorable either
        because it cannot mature before the split cutoff (a deterministic
        function of T, no future information) or because its matured endpoint
        close was unobserved (depends on data after T). Counts are exhaustive.
        """
        result = {}
        horizons = np.asarray(C.HORIZONS, dtype=np.int64) * 3600
        for name in SPLITS:
            part = self._split[name]
            times, valid, end = part['times'], part['target_valid'], SPLIT_BOUNDS[name][1]
            available = part['rows'] >= 0
            matured = (times[:, None] + horizons[None, :] + C.LATENCY_SECONDS < end)[:, None, :]
            cell_avail = np.broadcast_to(available[:, :, None], valid.shape)
            unmatured = cell_avail & ~matured
            unobserved = cell_avail & matured & ~valid
            ctx, elig = part['context_ok'], part['eligible']
            no_target = ctx & ~elig
            future_dep = no_target & unobserved.any(axis=(1, 2))
            e = elig
            result[name] = dict(
                split=name, context_origins=int(ctx.sum()), scored_origins=int(e.sum()),
                excluded_no_valid_target=int(no_target.sum()),
                excluded_no_valid_target_maturation_only=int((no_target & ~future_dep).sum()),
                excluded_no_valid_target_future_dependent=int(future_dep.sum()),
                scored_valid_cells_by_horizon=valid[e].sum(axis=(0, 1)).tolist(),
                scored_valid_cells_by_asset_horizon={p: valid[e, j].sum(axis=0).tolist() for j, p in enumerate(self.products)},
                unscored_cells_input_unavailable_by_horizon=(~cell_avail[e]).sum(axis=(0, 1)).tolist(),
                unscored_cells_unmatured_by_horizon=unmatured[e].sum(axis=(0, 1)).tolist(),
                unscored_cells_unobserved_endpoint_by_horizon=unobserved[e].sum(axis=(0, 1)).tolist(),
                selection_uses='target validity selects scored cells/origins only; never inputs, identities or attention masks')
        return result

    def eligible_origins(self, split, *, require_targets=True):
        part = self._get_split(split)
        mask = part['eligible'] if require_targets else part['context_ok']
        return part['times'][mask].copy()

    def _get_split(self, split):
        if split not in self._split:
            raise ValueError('split must be one of fit/dev/calibration/validation; final holdout is never addressable')
        return self._split[split]

    def epoch_order(self, split, *, seed, epoch=0):
        """Deterministic permutation of eligible origins (without replacement)."""
        if type(seed) is not int or type(epoch) is not int or seed < 0 or epoch < 0:
            raise ValueError('nonnegative integer seed/epoch required')
        origins = self.eligible_origins(split)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, epoch])))
        return origins[rng.permutation(len(origins))]

    def iter_batches(self, split, batch_size, *, seed, epoch=0, position=0):
        """Yield (resume_state, batch); resume by passing state['position']."""
        if type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH_ORIGINS:
            raise ValueError('batch size must be in [1, %d]' % MAX_BATCH_ORIGINS)
        order = self.epoch_order(split, seed=seed, epoch=epoch)
        if type(position) is not int or not 0 <= position <= len(order):
            raise ValueError('invalid resume position')
        for start in range(position, len(order), batch_size):
            stop = min(start + batch_size, len(order))
            yield (dict(split=split, seed=seed, epoch=epoch, position=stop, total=len(order)),
                   self.batch(split, order[start:stop]))

    def batch(self, split, origins, *, require_targets=True):
        """Bounded CPU batch for exact forecast origins of one split."""
        part = self._get_split(split)
        origins = np.asarray(origins, dtype=np.int64)
        if origins.ndim != 1 or not 1 <= len(origins) <= MAX_BATCH_ORIGINS:
            raise ValueError('between 1 and %d origins required' % MAX_BATCH_ORIGINS)
        if len(np.unique(origins)) != len(origins):
            raise ValueError('duplicate forecast origin in batch (would double-weight the loss)')
        begin, end = SPLIT_BOUNDS[split]
        if np.any(origins < begin) or np.any(origins >= end) or np.any(origins % 3600):
            raise ValueError('origins must be exact hours inside the requested split')
        slot = (origins - begin) // 3600
        allowed = part['eligible'] if require_targets else part['context_ok']
        if not allowed[slot].all():
            raise ValueError('origin not eligible (no available inputs, too few assets or no valid target)')
        rows = part['rows'][slot]
        b, n, h = len(origins), len(self.products), len(C.HORIZONS)
        available = rows >= 0
        values = np.zeros((b, n, 880, 10), dtype=np.float32)
        missing = np.zeros((b, n, 880, 10), dtype=bool)
        raw = np.full((b, n, h), np.nan)
        valid = np.zeros((b, n, h), dtype=bool)
        asset_origin = np.full((b, n), -1, dtype=np.int64)
        asset_available_at = np.full((b, n), -1, dtype=np.int64)
        label_available_at = np.full((b, n, h), -1, dtype=np.int64)
        for j, product in enumerate(self.products):
            sel = np.flatnonzero(available[:, j])
            if not len(sel):
                continue
            store, r = self.stores[product], rows[sel, j]
            order = np.argsort(r, kind='stable')  # ascending memmap reads, bounded rows only
            back = np.empty_like(order)
            back[order] = np.arange(len(order))
            values[sel, j] = np.asarray(store['features'][r[order]])[back]
            missing[sel, j] = np.asarray(store['missingness'][r[order]])[back]
            asset_origin[sel, j] = np.asarray(store['origins'][r])
            asset_available_at[sel, j] = np.asarray(store['forecast_available_at'][r])
            label_available_at[sel, j] = np.asarray(store['label_available_at'][r])
            v = np.asarray(store['validlabels'][r], dtype=bool)
            valid[sel, j] = v
            raw[sel, j] = np.where(v, np.asarray(store['targets'][r]), np.nan)
        if not np.array_equal(asset_origin[available], np.broadcast_to(origins[:, None], (b, n))[available]):
            raise ValueError('asset rows are not synchronized to the forecast origin')
        if np.any(asset_available_at[available] > np.broadcast_to(origins[:, None], (b, n))[available] + C.LATENCY_SECONDS):
            raise ValueError('input information not available by origin+60s')
        if not available.any(axis=1).all():
            raise ValueError('all-unavailable input set')
        if require_targets and not valid.any():
            raise ValueError('zero valid target cells in batch')
        if not np.isfinite(values).all() or np.any(values[missing] != 0):
            raise ValueError('stored features must be finite with masked values zero')
        features = flatten_inputs(values, missing)
        features[~available] = 0
        scaled = (raw / self.target_scales[None]).astype(np.float32)
        return dict(
            split=split, origin=origins, forecast_available_at=origins + C.LATENCY_SECONDS,
            products=self.products, asset_keys=self.asset_keys,
            asset_ids=np.broadcast_to(self.asset_ids, (b, n)).copy(),
            features=features, input_available=available,
            targets=scaled, targets_raw=raw, target_valid=valid,
            target_scales=self.target_scales.copy(), asset_origin=asset_origin,
            asset_forecast_available_at=asset_available_at,
            label_endpoints=origins[:, None] + np.asarray(C.HORIZONS)[None, :] * 3600,
            label_available_at=label_available_at, store_rows=rows, metadata=self.audit_metadata())

    def audit_metadata(self):
        assets = {}
        for product in self.products:
            meta = self.stores[product]['metadata']
            assets[product] = dict(
                registry_key=registry_key(product), data_version=meta['data_version'],
                data_hash=meta['data_hash'], preprocessing_hash=meta['preprocessing_hash'],
                manifest_hash=meta['manifest_hash'], scaler_fit_rule=meta['scaler_fit_rule'],
                preprocessing_fit_rows=meta['preprocessing_fit_rows'],
                target_scales=np.asarray(self.stores[product]['target_scales']).tolist(),
                target_counts=np.asarray(self.stores[product]['target_counts']).tolist(),
                first_verified_open=meta['source_metadata']['first_verified_open'],
                verification=self.stores[product].get('verification', dict(mode='caller-supplied')))
        return dict(dataset_version=C.VERSION, layout_hash=C.LAYOUT_HASH,
                    representation='[880,10] standardized + missing flags, bucket-major 17600; projection to 5120 by model HistoryEncoder',
                    horizons_hours=list(C.HORIZONS), latency_seconds=C.LATENCY_SECONDS,
                    input_mask='store row admitted at origin (past-only rule); never derived from labels',
                    target_mask='store validlabels (matured strictly before split cutoff, observed endpoint)',
                    targets='log return / per-asset fit-only RMS scale; NaN where invalid',
                    partitions=[list(p) for p in C.PARTITIONS], final_holdout='not materialized; not addressable',
                    registry_keys=list(self.registry_keys), min_available_assets=self.min_available_assets,
                    survivorship=SURVIVORSHIP, assets=assets)


def check_registry_binding(batch, model_registry_keys):
    """Pilot-entry guard: adapter registry and identity IDs equal the model's exactly.

    Rejects reordered, extended, truncated or otherwise mismatched registries and
    any asset_ids column that is not the model's index of that asset's key.
    """
    model_keys = tuple(model_registry_keys)
    adapter_keys = tuple(batch['metadata']['registry_keys'])
    if adapter_keys != model_keys:
        raise ValueError('adapter registry differs from model registry (order and keys must match exactly)')
    ids = np.asarray(batch['asset_ids'])
    if ids.ndim != 2 or ids.shape[1] != len(batch['asset_keys']):
        raise ValueError('asset_ids must be [B,N] over the selected assets')
    for j, key in enumerate(batch['asset_keys']):
        if key not in model_keys or not np.all(ids[:, j] == model_keys.index(key)):
            raise ValueError('identity-ID mapping differs from model registry: ' + str(key))
    return True


def to_model_inputs(batch, device='cpu', *, registry_keys):
    """Torch tensors for AssetSetPhi4Model.forward and set_mean_variance_loss.

    `registry_keys` must be the consuming model's registry (model.registry.keys);
    the binding is checked before any tensor is built.
    """
    import torch
    from .asset_set_model import validate_set_timestamps
    check_registry_binding(batch, registry_keys)
    origins = np.asarray(batch['origin'])
    if len(np.unique(origins)) != len(origins):
        raise ValueError('duplicate forecast origin in batch')
    validate_set_timestamps(batch['origin'], batch['asset_origin'], torch.as_tensor(batch['input_available']),
                            batch['asset_forecast_available_at'])
    return dict(features=torch.as_tensor(batch['features'], dtype=torch.float32, device=device),
                asset_ids=torch.as_tensor(batch['asset_ids'], dtype=torch.long, device=device),
                input_available=torch.as_tensor(batch['input_available'], dtype=torch.bool, device=device),
                target=torch.as_tensor(batch['targets'], dtype=torch.float32, device=device),
                target_valid=torch.as_tensor(batch['target_valid'], dtype=torch.bool, device=device))
