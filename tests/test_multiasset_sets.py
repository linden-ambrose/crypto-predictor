"""Synchronized multi-asset set adapter: synthetic correctness checks plus bounded
read-only checks on the approved real stores. No training, GPU or Phi-4 load;
synthetic results establish no forecasting skill."""
import hashlib
import json
import resource
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from crypto_predictor import multiasset_contracts as C
from crypto_predictor import multiasset_sets as M
from crypto_predictor.highres_contracts import HighResGrid
from crypto_predictor.highres_features import flatten_inputs
from crypto_predictor.multiasset_store import build_asset_store, load_asset_store

REPO = Path(__file__).resolve().parents[1]


def shared_root(repo=REPO):
    """Checkout holding the ignored data/: this repo, or the main checkout of a .worktrees/ child."""
    if (repo / 'data').is_dir() or repo.parent.name != '.worktrees':
        return repo
    return repo.parents[1]


# Canonical approved index, resolved relative to the repository (never a worktree path).
REAL_INDEX = REPO / 'docs/MULTIASSET_ARTIFACT_INDEX.json'
REAL_STORE = shared_root() / 'data/multiasset-history-60d-v1'


def ts(*args):
    return int(datetime(*args, tzinfo=timezone.utc).timestamp())


G0, G1 = ts(2024, 4, 20), ts(2024, 7, 10)
T0 = ts(2024, 7, 1, 12)                       # dev origin used for invariance
COMMON_MISSING_CLOSE = ts(2024, 7, 1, 6)      # every asset lacks this close
XRP_GAP = (ts(2024, 7, 2), ts(2024, 7, 5, 12))
PRODUCTS = ('BTC-USD', 'ETH-USD', 'AVAX-USD', 'XRP-USD')


def make_grid(product, seed, *, first=None, gaps=(), perturb_after=None, truncate_after=None):
    opens = np.arange(G0, G1, 300, dtype=np.int64)
    rng = np.random.default_rng(seed)
    close = np.exp(4 + seed * .1 + np.cumsum(rng.normal(0, 1e-3, len(opens))))
    if perturb_after is not None:
        later = opens + 300 > perturb_after
        close[later] *= np.exp(np.random.default_rng(seed + 99).normal(0, .05, later.sum()))
        close[later & (np.arange(len(opens)) % 7 == 0)] = np.nan
    if first is not None:
        close[opens < first] = np.nan
    for a, b in tuple(gaps) + ((COMMON_MISSING_CLOSE - 300, COMMON_MISSING_CLOSE),):
        close[(opens >= a) & (opens < b)] = np.nan
    if product == 'ETH-USD':
        close[np.arange(len(opens)) % 997 == 5] = np.nan   # short interior gaps
    volume = 100 + np.arange(len(opens)) % 23.
    candles = np.column_stack((close * .999, close * 1.001, close, close, np.where(np.isfinite(close), volume, np.nan)))
    if truncate_after is not None:
        keep = opens + 300 <= truncate_after
        opens, candles = opens[keep], candles[keep]
    observed = np.flatnonzero(np.isfinite(candles[:, 3]))
    return HighResGrid(opens, candles, 'fixture-v1', dict(
        product_id=product, asset=product, venue=C.VENUE, verified=True,
        first_verified_open=int(opens[observed[0]]), provenance={'fixture': 'synthetic-only'}))


SPEC = {'BTC-USD': dict(seed=1), 'ETH-USD': dict(seed=2),
        'AVAX-USD': dict(seed=3, first=ts(2024, 4, 22)),
        'XRP-USD': dict(seed=4, gaps=(XRP_GAP,))}


def build(root, **variant):
    stores = {}
    for product in PRODUCTS:
        build_asset_store(make_grid(product, **SPEC[product], **variant), root / product, product)
        stores[product] = load_asset_store(root / product, product)
    return stores


@pytest.fixture(scope='module')
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp('base')
    return root, build(root)


@pytest.fixture(scope='module')
def sets(base):
    return M.SynchronizedSets(base[1], PRODUCTS)


def test_synchronized_origins_identity_and_exact_rows(base, sets):
    stores = base[1]
    origins = sets.eligible_origins('dev')[:6]
    batch = sets.batch('dev', origins)
    canonical = M.canonical_registry_keys()
    assert batch['features'].shape == (6, 4, 17600) and batch['features'].dtype == np.float32
    assert batch['asset_ids'].tolist() == [[canonical.index(C.VENUE + ':' + p) for p in PRODUCTS]] * 6
    avail = batch['input_available']
    assert np.array_equal(batch['asset_origin'][avail], np.broadcast_to(origins[:, None], avail.shape)[avail])
    assert np.all(batch['asset_forecast_available_at'][avail] == np.broadcast_to(origins[:, None] + 60, avail.shape)[avail])
    assert np.array_equal(batch['forecast_available_at'], origins + 60)
    for j, product in enumerate(PRODUCTS):
        store = stores[product]
        for i, t in enumerate(origins):
            hit = np.flatnonzero(np.asarray(store['origins']) == t)
            assert avail[i, j] == (len(hit) == 1)
            if len(hit):
                r = hit[0]
                assert np.array_equal(batch['features'][i, j], flatten_inputs(np.asarray(store['features'][r]), np.asarray(store['missingness'][r])))
                assert np.array_equal(batch['target_valid'][i, j], store['validlabels'][r])
    # Per-asset scales are the stored fit-only scales; targets are raw / scale, NaN if invalid.
    assert np.array_equal(batch['target_scales'], np.stack([stores[p]['target_scales'] for p in PRODUCTS]))
    valid = batch['target_valid']
    assert np.all(np.isnan(batch['targets'][~valid])) and np.all(np.isnan(batch['targets_raw'][~valid]))
    np.testing.assert_allclose(batch['targets'][valid], (batch['targets_raw'] / batch['target_scales'][None])[valid].astype(np.float32))


def test_late_listing_gap_and_all_unavailable(base, sets):
    counts = sets.eligibility()
    avax_first = int(np.asarray(base[1]['AVAX-USD']['origins'])[0])
    assert avax_first >= ts(2024, 4, 22) + 300 + 1440 * 3600            # no prelisting window
    fit = sets.eligible_origins('fit')
    early = fit[fit < avax_first]
    b = sets.batch('fit', early[:5])
    j = PRODUCTS.index('AVAX-USD')
    assert not b['input_available'][:, j].any() and not b['target_valid'][:, j].any()
    assert np.all(b['features'][:, j] == 0) and np.all(np.isnan(b['targets'][:, j]))
    # XRP gap: no bridged rows during or 60 days after a >5% coverage hole.
    xrp = np.asarray(base[1]['XRP-USD']['origins'])
    assert not np.any((xrp > XRP_GAP[0]) & (xrp < G1))
    assert counts['dev']['per_asset']['XRP-USD']['input_available_origins'] < counts['dev']['per_asset']['BTC-USD']['input_available_origins']
    # The common missing close makes one dev origin all-unavailable: excluded and rejected.
    assert counts['dev']['excluded_no_input_available'] >= 1
    assert COMMON_MISSING_CLOSE not in sets.eligible_origins('dev', require_targets=False)
    with pytest.raises(ValueError, match='not eligible'):
        sets.batch('dev', [COMMON_MISSING_CLOSE], require_targets=False)
    # Exclusive reasons partition the candidates.
    for c in counts.values():
        assert (c['excluded_no_input_available'] + c['excluded_below_min_available_assets']
                + c['excluded_no_valid_target'] + c['eligible_origins']) == c['candidate_origins']
        assert sum(c['available_assets_histogram'].values()) == c['eligible_origins']
    strict = M.SynchronizedSets(base[1], PRODUCTS, min_available_assets=4).eligibility()['fit']
    assert strict['excluded_below_min_available_assets'] > 0
    assert strict['eligible_origins'] == counts['fit']['all_selected_available_origins']


def test_future_and_publication_invariance(base, tmp_path):
    reference = M.SynchronizedSets(base[1], PRODUCTS)
    perturbed = M.SynchronizedSets(build(tmp_path / 'p', perturb_after=T0), PRODUCTS)
    truncated = M.SynchronizedSets(build(tmp_path / 't', truncate_after=T0), PRODUCTS)
    for split in ('fit', 'dev'):
        past = reference.eligible_origins(split, require_targets=False)
        past = past[past <= T0]
        for other in (perturbed, truncated):
            o = other.eligible_origins(split, require_targets=False)
            assert np.array_equal(o[o <= T0], past)
        for start in range(0, len(past), 64):
            chunk = past[start:start + 64]
            a = reference.batch(split, chunk, require_targets=False)
            for other in (perturbed, truncated):
                b = other.batch(split, chunk, require_targets=False)
                for key in ('features', 'input_available', 'asset_ids', 'asset_origin', 'target_scales'):
                    assert np.array_equal(a[key], b[key]), key
                # Labels maturing by T0 + 60 s are equal too; later labels may differ.
                early = a['label_available_at'] <= T0
                assert np.array_equal(a['target_valid'][early], b['target_valid'][early])
    after = perturbed.eligible_origins('dev', require_targets=False)
    after = np.intersect1d(after[after > T0], reference.eligible_origins('dev', require_targets=False))[:8]
    assert len(after) and not np.array_equal(reference.batch('dev', after, require_targets=False)['features'],
                                             perturbed.batch('dev', after, require_targets=False)['features'])
    # At T0 itself the truncated source has inputs but no labels: context only.
    t = truncated.batch('dev', [T0], require_targets=False)
    assert t['input_available'].any() and not t['target_valid'].any()
    with pytest.raises(ValueError, match='not eligible'):
        truncated.batch('dev', [T0])


def test_train_only_scales_reused_and_tamper_rejected(base, tmp_path):
    stores = base[1]
    changed = build(tmp_path / 'p', perturb_after=ts(2024, 7, 1))
    for p in PRODUCTS:
        for key in ('target_scales', 'target_counts', 'mean', 'std', 'fit_counts'):
            assert np.array_equal(stores[p][key], changed[p][key])
    # Non-fit targets cannot alter scales; a changed fit target is detected.
    fake = dict(stores['BTC-USD'])
    targets = np.array(fake['targets'])
    dev = np.flatnonzero((np.asarray(fake['partitions']) == 1) & np.asarray(fake['validlabels'])[:, 0])
    targets[dev, 0] *= 50
    fake['targets'] = targets
    s = M.SynchronizedSets(dict(stores, **{'BTC-USD': fake}), PRODUCTS)
    assert np.array_equal(s.target_scales[0], stores['BTC-USD']['target_scales'])
    fit = np.flatnonzero((np.asarray(fake['partitions']) == 0) & np.asarray(fake['validlabels'])[:, 0])
    targets = np.array(stores['BTC-USD']['targets'])
    targets[fit[:20], 0] *= 50
    with pytest.raises(ValueError, match='fit-only scales'):
        M.SynchronizedSets(dict(stores, **{'BTC-USD': dict(stores['BTC-USD'], targets=targets)}), PRODUCTS)


def test_joint_permutation_and_identity_not_position(base, sets):
    order = (2, 0, 3, 1)
    permuted = M.SynchronizedSets(base[1], tuple(PRODUCTS[i] for i in order))
    for split in ('fit', 'dev'):
        assert np.array_equal(sets.eligible_origins(split), permuted.eligible_origins(split))
        a_counts, b_counts = sets.eligibility()[split], permuted.eligibility()[split]
        assert {k: v for k, v in a_counts.items()} == {k: v for k, v in b_counts.items()}
        assert np.array_equal(sets.epoch_order(split, seed=7), permuted.epoch_order(split, seed=7))
        origins = sets.eligible_origins(split)[:8]
        a, b = sets.batch(split, origins), permuted.batch(split, origins)
        for key in ('features', 'input_available', 'asset_ids', 'targets_raw', 'target_valid', 'asset_origin'):
            assert np.array_equal(a[key][:, list(order)], b[key], equal_nan=key == 'targets_raw'), key
        assert np.array_equal(a['target_scales'][list(order)], b['target_scales'])


def test_input_and_target_masks_are_separate(sets):
    # XRP just before its gap: context available, short labels unavailable (NaN).
    t = ts(2024, 7, 2)
    b = sets.batch('dev', [t])
    j = PRODUCTS.index('XRP-USD')
    assert b['input_available'][0, j]
    assert not b['target_valid'][0, j, 0] and np.isnan(b['targets'][0, j, 0])
    assert b['target_valid'][0, PRODUCTS.index('BTC-USD')].all()
    # Context-only assets stay in the set; availability counts ignore labels.
    assert sets.eligibility()['dev']['per_asset']['XRP-USD']['context_only_origins'] >= 0
    ctx = sets.eligible_origins('dev', require_targets=False)
    assert len(ctx) >= len(sets.eligible_origins('dev'))


def test_split_maturation_edges_and_holdout(base, sets):
    fit_end = C.FIT_END
    edge = sets.batch('fit', [fit_end - 4 * 3600], require_targets=False)  # 20:00
    avail = edge['input_available'][0]
    assert edge['target_valid'][0, avail, 0].all() and not edge['target_valid'][0, :, 1:].any()
    late = sets.batch('fit', [fit_end - 3 * 3600], require_targets=False)  # 21:00, 3h avail 00:01
    assert not late['target_valid'].any()
    assert fit_end - 3 * 3600 not in sets.eligible_origins('fit')
    assert sets.eligibility()['fit']['excluded_no_valid_target'] >= 3
    valid = late['label_available_at'][late['target_valid']]
    assert np.all(valid < fit_end)
    dev = sets.batch('dev', [fit_end])
    assert dev['target_valid'].any() and np.all(dev['label_available_at'][dev['target_valid']] < C.DEV_END)
    with pytest.raises(ValueError, match='inside the requested split'):
        sets.batch('fit', [fit_end])
    for bad in ('holdout', 'test', 'final'):
        with pytest.raises(ValueError, match='never addressable'):
            sets.eligible_origins(bad)
    with pytest.raises(ValueError, match='inside the requested split'):
        sets.batch('validation', [C.VALIDATION_END])
    assert sets.eligibility()['validation']['eligible_origins'] == 0
    # Tampered dicts: a label crossing the cutoff, or a holdout-time origin, are rejected.
    store = base[1]['BTC-USD']
    v = np.array(store['validlabels'])
    rows = np.flatnonzero(np.asarray(store['origins']) == fit_end - 3600)
    v[rows, 0] = True
    with pytest.raises(ValueError, match='matured before'):
        M.SynchronizedSets(dict(base[1], **{'BTC-USD': dict(store, validlabels=v)}), PRODUCTS)
    o = np.array(store['origins'])
    o[-1] = C.VALIDATION_END
    with pytest.raises(ValueError, match='holdout'):
        M.SynchronizedSets(dict(base[1], **{'BTC-USD': dict(store, origins=o)}), PRODUCTS)


def test_zero_valid_targets_and_bounds(sets):
    t = C.FIT_END - 3600
    with pytest.raises(ValueError, match='not eligible'):
        sets.batch('fit', [t])
    assert not sets.batch('fit', [t], require_targets=False)['target_valid'].any()
    with pytest.raises(ValueError, match='between 1 and'):
        sets.batch('dev', sets.eligible_origins('dev')[:M.MAX_BATCH_ORIGINS + 1])
    with pytest.raises(ValueError, match='between 1 and'):
        sets.batch('dev', [])
    with pytest.raises(ValueError):
        M.SynchronizedSets({}, PRODUCTS)
    with pytest.raises(ValueError):
        M.SynchronizedSets({'BTC-USD': None}, ('BTC-USD', 'BTC-USD'))


def test_duplicate_origins_rejected(sets):
    t = sets.eligible_origins('dev')[0]
    with pytest.raises(ValueError, match='duplicate forecast origin'):
        sets.batch('dev', [t, t])
    with pytest.raises(ValueError, match='duplicate forecast origin'):
        sets.batch('dev', [t, t + 3600, t], require_targets=False)
    batch = sets.batch('dev', [t])
    forged = dict(batch, origin=np.array([t, t]))
    with pytest.raises(ValueError, match='duplicate forecast origin'):
        M.to_model_inputs(forged, registry_keys=M.canonical_registry_keys())


def test_registry_binding_rejects_mismatch(base, sets):
    canonical = M.canonical_registry_keys()
    batch = sets.batch('dev', sets.eligible_origins('dev')[:2])
    assert M.check_registry_binding(batch, canonical)
    for wrong in (canonical[::-1], canonical[:-1], canonical + ('coinbase_exchange:FAKE-USD',),
                  canonical[1:2] + canonical[0:1] + canonical[2:]):
        with pytest.raises(ValueError, match='registry differs'):
            M.check_registry_binding(batch, wrong)
        with pytest.raises(ValueError, match='registry differs'):
            M.to_model_inputs(batch, registry_keys=wrong)
    # Adapter built on a reordered registry is rejected by a canonical model.
    reordered = M.SynchronizedSets(base[1], PRODUCTS, registry_keys=canonical[::-1])
    with pytest.raises(ValueError, match='registry differs'):
        M.check_registry_binding(reordered.batch('dev', sets.eligible_origins('dev')[:1]), canonical)
    # Equal key lists but forged IDs (identity mapping) are rejected too.
    forged = dict(batch, asset_ids=batch['asset_ids'][:, ::-1].copy())
    with pytest.raises(ValueError, match='identity-ID mapping'):
        M.check_registry_binding(forged, canonical)
    with pytest.raises(TypeError):
        M.to_model_inputs(batch)  # the model registry is mandatory


def test_target_validity_never_feeds_inputs(base, sets):
    """Labels may select scored cells/origins only; inputs, IDs and masks use origin-T information."""
    stores = base[1]
    blanked = {}
    for p in PRODUCTS:
        v = np.array(stores[p]['validlabels'])
        v[np.asarray(stores[p]['partitions']) == 1] = False      # erase every dev label
        blanked[p] = dict(stores[p], validlabels=v)
    other = M.SynchronizedSets(blanked, PRODUCTS)
    ctx = sets.eligible_origins('dev', require_targets=False)
    assert np.array_equal(other.eligible_origins('dev', require_targets=False), ctx)
    assert other.eligibility()['dev']['eligible_origins'] == 0
    for start in range(0, len(ctx), 64):
        chunk = ctx[start:start + 64]
        a = sets.batch('dev', chunk, require_targets=False)
        b = other.batch('dev', chunk, require_targets=False)
        for key in ('features', 'input_available', 'asset_ids', 'asset_origin', 'asset_forecast_available_at'):
            assert np.array_equal(a[key], b[key]), key
        assert not b['target_valid'].any()
        ia = M.to_model_inputs(a, registry_keys=M.canonical_registry_keys())
        ib = M.to_model_inputs(b, registry_keys=M.canonical_registry_keys())
        for key in ('features', 'asset_ids', 'input_available'):
            assert bool((ia[key] == ib[key]).all()), key
    sel = other.label_selection()['dev']
    assert sel['scored_origins'] == 0 and sel['excluded_no_valid_target'] == len(ctx)
    assert sel['excluded_no_valid_target_future_dependent'] > 0   # disclosed as label-dependent


def test_label_selection_disclosure_is_exhaustive(sets):
    counts, selection = sets.eligibility(), sets.label_selection()
    n = len(PRODUCTS)
    for split, s in selection.items():
        c = counts[split]
        assert s['scored_origins'] == c['eligible_origins']
        assert s['excluded_no_valid_target'] == c['excluded_no_valid_target']
        assert (s['excluded_no_valid_target_maturation_only']
                + s['excluded_no_valid_target_future_dependent']) == s['excluded_no_valid_target']
        assert s['scored_valid_cells_by_horizon'] == c['valid_target_cells_by_horizon']
        for h in range(len(C.HORIZONS)):
            assert (s['scored_valid_cells_by_horizon'][h] + s['unscored_cells_input_unavailable_by_horizon'][h]
                    + s['unscored_cells_unmatured_by_horizon'][h]
                    + s['unscored_cells_unobserved_endpoint_by_horizon'][h]) == n * s['scored_origins']
    # Fixture: the FIT_END-3h..-1h origins are excluded by maturation only (deterministic in T).
    assert selection['fit']['excluded_no_valid_target_maturation_only'] >= 3
    # XRP's gap leaves matured-but-unobserved endpoints in dev: disclosed, never imputed.
    assert sum(selection['dev']['unscored_cells_unobserved_endpoint_by_horizon']) > 0


def test_shared_root_resolution(tmp_path):
    child = tmp_path / 'repo' / '.worktrees' / 'w'
    child.mkdir(parents=True)
    assert shared_root(child) == tmp_path / 'repo'
    (child / 'data').mkdir()
    assert shared_root(child) == child
    assert shared_root(tmp_path / 'repo') == tmp_path / 'repo'


def test_deterministic_sampler_and_resume(sets):
    a = sets.epoch_order('fit', seed=7, epoch=0)
    assert np.array_equal(a, sets.epoch_order('fit', seed=7, epoch=0))
    assert not np.array_equal(a, sets.epoch_order('fit', seed=7, epoch=1))
    assert np.array_equal(np.sort(a), sets.eligible_origins('fit'))
    full = [(s, b['origin']) for s, b in sets.iter_batches('fit', 16, seed=7)]
    assert np.array_equal(np.concatenate([o for _, o in full]), a)
    resume = full[2][0]['position']
    tail = [b['origin'] for _, b in sets.iter_batches('fit', 16, seed=7, position=resume)]
    assert all(np.array_equal(x, y[1]) for x, y in zip(tail, full[3:])) and len(tail) == len(full) - 3


def test_evidence_mode_verification(base, tmp_path):
    root, stores = base
    entries = []
    for p in PRODUCTS:
        meta_bytes = (root / p / 'metadata.json').read_bytes()
        meta = json.loads(meta_bytes)
        entries.append(dict(product_id=p, status='complete', data_version=meta['data_version'],
                            preprocessing_hash=meta['preprocessing_hash'], payloads=meta['payloads'],
                            store_metadata=dict(sha256=hashlib.sha256(meta_bytes).hexdigest())))
    index = tmp_path / 'index.json'
    index.write_text(json.dumps(dict(dataset_version=C.VERSION, layout_hash=C.LAYOUT_HASH, products=entries)))
    digest = hashlib.sha256(index.read_bytes()).hexdigest()
    store = M.open_store_evidence(root / 'BTC-USD', 'BTC-USD', index, index_sha256=digest)
    assert store['verification']['large_payloads_rehashed'] is False
    with pytest.raises(ValueError, match='approved digest'):
        M.open_store_evidence(root / 'BTC-USD', 'BTC-USD', index)
    copy = tmp_path / 'copy' / 'BTC-USD'
    shutil.copytree(root / 'BTC-USD', copy)
    targets = np.load(copy / 'targets.npy')
    targets[5, 0] += 1e-3
    np.save(copy / 'targets.npy', targets)
    with pytest.raises(ValueError, match='integrity'):
        M.open_store_evidence(copy, 'BTC-USD', index, index_sha256=digest)
    shutil.copy(root / 'BTC-USD' / 'targets.npy', copy / 'targets.npy')
    with open(copy / 'features.npy', 'ab') as stream:
        stream.write(b'\0' * 4)
    with pytest.raises(ValueError, match='header/size'):
        M.open_store_evidence(copy, 'BTC-USD', index, index_sha256=digest)
    # Same-size in-place feature corruption is only caught by a full rehash (documented).
    shutil.copy(root / 'BTC-USD' / 'features.npy', copy / 'features.npy')
    with open(copy / 'features.npy', 'r+b') as stream:
        stream.seek(-4, 2)
        stream.write(b'\1\2\3\4')
    M.open_store_evidence(copy, 'BTC-USD', index, index_sha256=digest)
    with pytest.raises(ValueError, match='integrity'):
        load_asset_store(copy, 'BTC-USD')


# ---------------------------------------------------------------- CPU model

def tiny_model(rank=8, seed=5):
    pytest.importorskip('transformers', reason='asset-set model needs Transformers 4.51.3 (.venv-backbone)')
    import torch
    from torch import nn
    from transformers import Phi3Config, Phi3Model
    from crypto_predictor.asset_set_model import AssetRegistry, AssetSetConfig, AssetSetPhi4Model
    torch.manual_seed(seed)
    config = Phi3Config(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, vocab_size=32,
                        pad_token_id=0, bos_token_id=1, eos_token_id=2,
                        max_position_embeddings=32, original_max_position_embeddings=32,
                        resid_pdrop=0., embd_pdrop=0., attention_dropout=0.)
    config._attn_implementation = 'eager'
    base = Phi3Model(config).float().eval()
    return AssetSetPhi4Model(base, AssetRegistry(M.canonical_registry_keys()),
                             AssetSetConfig(input_size=M.INPUT_SIZE, hidden_size=16, adapter_rank=rank),
                             encoder=nn.Linear(M.INPUT_SIZE, 16), test_only=True).eval()


def run_loss(model, inputs):
    from crypto_predictor.asset_set_model import set_mean_variance_loss
    model.zero_grad(set_to_none=True)
    mu, rho = model(inputs['features'], inputs['asset_ids'], inputs['input_available'])
    mu.retain_grad()
    result = set_mean_variance_loss(mu, rho, inputs['target'], inputs['target_valid'], inputs['input_available'])
    result['total'].backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return mu, rho, result, grads


def test_cpu_model_consumes_batch_with_valid_label_normalization(sets):
    import torch
    from crypto_predictor.asset_set_model import set_mean_variance_loss
    model = tiny_model()
    batch = sets.batch('dev', [ts(2024, 7, 2), ts(2024, 7, 3)])   # XRP: context-only, then absent
    inputs = M.to_model_inputs(batch, registry_keys=model.registry.keys)
    assert not torch.cuda.is_initialized()
    assert not inputs['input_available'][1, PRODUCTS.index('XRP-USD')]
    assert not inputs['target_valid'].all() and torch.isnan(inputs['target'][~inputs['target_valid']]).all()
    mu, rho, result, grads = run_loss(model, inputs)
    avail = inputs['input_available']
    assert torch.isfinite(mu).all() and (mu[~avail] == 0).all()
    valid = inputs['target_valid'] & avail[..., None]
    expected = .5 * (inputs['target'][valid] - mu.detach()[valid]).square().mean()
    torch.testing.assert_close(result['point'], expected)
    assert result['valid_cells'] == int(valid.sum())
    assert (mu.grad[~valid] == 0).all() and torch.isfinite(mu.grad).all()
    for name in ('encoder.weight', 'head.mean_head.weight', 'asset_embedding.weight'):
        assert torch.isfinite(grads[name]).all() and grads[name].abs().sum() > 0, name
    assert any(n.startswith('attention.adapters') and g.abs().sum() > 0 for n, g in grads.items())
    # Invalid-cell targets cannot contaminate loss or gradients.
    for fill in (1e6, float('inf'), 0.):
        dirty = dict(inputs, target=torch.where(inputs['target_valid'], inputs['target'], torch.full_like(inputs['target'], fill)))
        _, _, other, other_grads = run_loss(model, dirty)
        torch.testing.assert_close(other['total'], result['total'], rtol=0, atol=0)
        assert all(torch.equal(other_grads[n], g) for n, g in grads.items())
    # Zero valid cells: deterministic None, never a zero-return label.
    none = set_mean_variance_loss(mu, rho, inputs['target'], torch.zeros_like(inputs['target_valid']), avail)
    assert none is None
    # Joint permutation of features, IDs and masks permutes outputs.
    order = [3, 1, 0, 2]
    perm = {k: v[:, order] for k, v in inputs.items()}
    with torch.no_grad():
        a = model(inputs['features'], inputs['asset_ids'], inputs['input_available'])[0]
        b = model(perm['features'], perm['asset_ids'], perm['input_available'])[0]
    torch.testing.assert_close(a[:, order], b, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------- real stores

def test_canonical_index_is_the_approved_index():
    if not REAL_INDEX.is_file():
        pytest.skip('canonical approved index not present in this checkout')
    assert hashlib.sha256(REAL_INDEX.read_bytes()).hexdigest() == M.APPROVED_INDEX_SHA256


@pytest.fixture(scope='module')
def real():
    if not REAL_INDEX.is_file() or not all((REAL_STORE / p / 'metadata.json').is_file() for p in C.PRODUCTS):
        pytest.skip('approved real multiasset stores/index not present')
    assert hashlib.sha256(REAL_INDEX.read_bytes()).hexdigest() == M.APPROVED_INDEX_SHA256
    stores = M.open_stores(REAL_STORE, C.PRODUCTS, verify='evidence', index_path=REAL_INDEX)
    return stores, M.SynchronizedSets(stores, C.PRODUCTS)


# Independently reproduced by QA (docs/QA_MULTIASSET_ADAPTER.md): candidates, no input,
# no target, eligible, all-12-available.
REAL_COUNTS = dict(fit=(48192, 16, 3, 48173, 5254), dev=(2208, 0, 3, 2205, 2188),
                   calibration=(2208, 1, 3, 2204, 2199), validation=(4344, 0, 3, 4341, 4331))
PAIR = ('BTC-USD', 'ETH-USD')


def test_real_reported_eligibility_and_pair_label_selection(real):
    stores, sets = real
    for split, c in sets.eligibility().items():
        assert (c['candidate_origins'], c['excluded_no_input_available'], c['excluded_no_valid_target'],
                c['eligible_origins'], c['all_selected_available_origins']) == REAL_COUNTS[split]
    for split, s in sets.label_selection().items():
        assert s['excluded_no_valid_target_future_dependent'] == 0
    pair = M.SynchronizedSets({p: stores[p] for p in PAIR}, PAIR,
                              registry_keys=tuple(M.registry_key(p) for p in PAIR))
    counts, selection = pair.eligibility(), pair.label_selection()
    assert {k: (v['eligible_origins'], v['all_selected_available_origins']) for k, v in counts.items()} == dict(
        fit=(48173, 48169), dev=(2205, 2205), calibration=(2204, 2204), validation=(4341, 4340))
    assert selection['fit']['scored_valid_cells_by_horizon'] == [96308, 96264, 95976]
    assert selection['fit']['unscored_cells_unobserved_endpoint_by_horizon'] == [34, 36, 36]
    assert selection['fit']['unscored_cells_unmatured_by_horizon'] == [0, 42, 330]
    assert selection['dev']['scored_valid_cells_by_horizon'] == [4410, 4368, 4080]
    assert all(s['excluded_no_valid_target_maturation_only'] == 3 and s['excluded_no_valid_target_future_dependent'] == 0
               for s in selection.values())


def test_real_store_eligibility_and_bounded_reads(real):
    stores, sets = real
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    counts = sets.eligibility()
    for j, p in enumerate(C.PRODUCTS):
        assert isinstance(stores[p]['features'], np.memmap)
        origins = np.asarray(stores[p]['origins'])
        assert origins.max() < C.VALIDATION_END
        meta = stores[p]['metadata']['counts']
        for split in M.SPLITS:
            rows = sets._split[split]['rows'][:, j]
            assert int((rows >= 0).sum()) == meta[split]['eligible_origins']
    for split in M.SPLITS:
        c = counts[split]
        assert c['eligible_origins'] > 0 and c['excluded_no_valid_target'] >= 3
        origins = sets.eligible_origins(split)
        pick = origins[np.linspace(0, len(origins) - 1, 8).astype(int)]
        batch = sets.batch(split, pick)
        begin, end = M.SPLIT_BOUNDS[split]
        assert batch['features'].shape == (8, 12, 17600) and np.isfinite(batch['features']).all()
        assert np.all(batch['label_available_at'][batch['target_valid']] < end)
        for j, p in enumerate(C.PRODUCTS):
            for i in np.flatnonzero(batch['input_available'][:, j])[:2]:
                r = batch['store_rows'][i, j]
                assert np.array_equal(batch['features'][i, j], flatten_inputs(
                    np.asarray(stores[p]['features'][r]), np.asarray(stores[p]['missingness'][r])))
    # XRP's 905-day hole and late listings are unavailable, never bridged.
    gap = sets.batch('fit', [ts(2022, 6, 1)])
    assert not gap['input_available'][0, C.PRODUCTS.index('XRP-USD')]
    early = sets.batch('fit', [ts(2020, 6, 1)])
    assert not early['input_available'][0, C.PRODUCTS.index('AVAX-USD')]
    assert ((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) * 1024) < 512 * 2 ** 20


def test_real_batch_through_cpu_model(real):
    import torch
    _, sets = real
    model = tiny_model(rank=0)
    batch = sets.batch('dev', sets.eligible_origins('dev')[:2])
    mu, _, result, grads = run_loss(model, M.to_model_inputs(batch, registry_keys=model.registry.keys))
    assert mu.shape == (2, 12, 3) and torch.isfinite(result['total'])
    assert grads['encoder.weight'].abs().sum() > 0
