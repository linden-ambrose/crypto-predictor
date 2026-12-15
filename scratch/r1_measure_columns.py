"""CPU-only measurement of the preprocessed encoder input columns of the two recorded 256-origin FIT batches.

Task pair-update-r1-v1 (model role), Task 1/2 of the R1 brief. Inputs I1-I5 of
docs/PAIR_UPDATE_ANALYSIS.md section 3 (rev 3) plus the K1 accounting against the recorded unmoved counts.

Discipline
- CPU only: CUDA_VISIBLE_DEVICES is cleared before torch is imported and the script refuses to run if CUDA
  is visible. No Phi-4 weights, checkpoints or .env are read. No network.
- FIT split only. The batches are rebuilt with the reviewed code (bound by sha256 to the v2 manifest):
  multiasset_sets.open_stores(verify='evidence') -> SynchronizedSets methods epoch_order / batch ->
  pair_diagnostic.build_plan -> pair_preflight.arm_inputs (joint context). The only deviation from
  SynchronizedSets.__init__ is that the split index is built for 'fit' only, so no dev / calibration /
  validation label or validity VALUE is parsed into memory (the approved evidence-mode opener still hashes
  small payload FILES byte-wise for integrity; that is provenance checking, not use). The fit-only index is
  accepted only if pair_diagnostic.build_plan on it reproduces the frozen plan digest recorded in the
  manifest (plan_sha256), which binds the fit eligibility counts, the seed-7 epoch-0 order, both batch
  origin lists (086a54ea..., 800a2d69...) and their valid-cell counts.
- Nothing is fitted: no scaler, no example substitution. Values are the stored standardized features as
  the model consumes them (features of unavailable assets zeroed; here every asset is available).
- Writes ONLY small aggregates (per-column counts, flags, mean|x|, mean x^2; per-presentation L1/L2) and a
  hash manifest to docs/PAIR_UPDATE_R1_COLUMNS.json. No raw feature array leaves the process.

Usage (from the worktree root):
    CUDA_VISIBLE_DEVICES= /home/linde/Desktop/crypto-predictor/.venv/bin/python -I scratch/r1_measure_columns.py
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np  # noqa: E402
import torch  # noqa: E402

if torch.cuda.is_available():
    raise SystemExit('refusing to run: CUDA is visible; this measurement is CPU-only')

ROOT = Path('/home/linde/Desktop/crypto-predictor')          # read-only source of the bound code and stores
WORKTREE = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'runs/pair-diagnostic-v2/actual-diagnostic/manifest.json'
OUTPUT = WORKTREE / 'docs/PAIR_UPDATE_R1_COLUMNS.json'
ACTOR = os.environ.get('R1_ACTOR', 'model-role pair-update-r1-v1 (claude-code subagent)')
sys.path.insert(0, str(ROOT))

HIDDEN = 5120
INPUT = 17600
BUCKETS, CHANNELS = 880, 10
ENCODER_ELEMENTS = 100629504
BLOCKS = (('E', 120), ('D', 184), ('C', 96), ('B', 192), ('A', 288))  # highres_contracts.BLOCKS order
CHANNEL_NAMES = ('first_return', 'last_return', 'min', 'max', 'sum_returns', 'realized_vol', 'mean_volume',
                 'coverage', 'width_hours', 'mean_range')
NEVER_MASKED = (7, 8)
MASKABLE = (0, 1, 2, 3, 4, 5, 6, 9)
# Pre-registered (fixed before the count, per N1): the only non-column allowance is the 288 block-A width
# columns x 5120 = 1,474,560. No other population is named in advance.
ALLOWANCE_NEAR_CONSTANT = 288 * HIDDEN


def sha256_file(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def array_sha(a, dtype):
    a = np.ascontiguousarray(np.asarray(a, dtype=dtype))
    return hashlib.sha256(a.astype(a.dtype.newbyteorder('<'), copy=False).tobytes()).hexdigest()


def column_index():
    """Per flattened column: bucket, block, kind ('value'/'flag'), channel (flatten_inputs layout)."""
    j = np.arange(INPUT)
    bucket, within = j // 20, j % 20
    kind = np.where(within < 10, 0, 1)            # 0 value, 1 flag
    channel = within % 10
    block = np.empty(BUCKETS, dtype='<U1')
    start = 0
    for name, n in BLOCKS:
        block[start:start + n] = name
        start += n
    return bucket, kind, channel, block[bucket]


def verify_sources(bound):
    """Every crypto_predictor module imported here must match its manifest binding byte-for-byte."""
    result, unbound = {}, []
    for name, module in sorted(sys.modules.items()):
        if not name.startswith('crypto_predictor') or getattr(module, '__file__', None) is None:
            continue
        rel = str(Path(module.__file__).resolve().relative_to(ROOT))
        actual = sha256_file(ROOT / rel)
        if rel in bound:
            if actual != bound[rel]:
                raise SystemExit('STOP: bound source differs from the manifest binding: ' + rel)
            result[rel] = actual
        else:
            unbound.append(dict(path=rel, sha256=actual))
    return result, unbound


def fit_only_sets(M, P, stores):
    """SynchronizedSets with the FIT index only (same methods; no other split's values parsed)."""
    s = object.__new__(M.SynchronizedSets)
    s.products, s.registry_keys = P.PAIR, P.PAIR_REGISTRY
    s.asset_keys = tuple(M.registry_key(p) for p in s.products)
    s.asset_ids = np.asarray([s.registry_keys.index(k) for k in s.asset_keys], dtype=np.int64)
    s.min_available_assets = 1
    s.stores = {p: stores[p] for p in s.products}
    s._origins = [np.asarray(stores[p]['origins'], dtype=np.int64) for p in s.products]   # timestamps only
    s._validity = [stores[p]['validlabels'] for p in s.products]       # memmap; indexed at fit rows only
    begin, end = M.SPLIT_BOUNDS['fit']
    scale_checks = {}
    for p in s.products:   # fit-only scale check on fit rows only (cf. _validate_store, restricted to fit)
        o = np.asarray(stores[p]['origins'], dtype=np.int64)
        rows = np.flatnonzero((o >= begin) & (o < end))
        part = np.asarray(stores[p]['partitions'][rows], dtype=np.int64)
        valid = np.asarray(stores[p]['validlabels'][rows], dtype=bool)
        targets = np.asarray(stores[p]['targets'][rows], dtype=np.float64)
        fit = (part == 0) & valid.any(axis=1)
        counts = valid[fit].sum(axis=0)
        scales = np.asarray(stores[p]['target_scales'], dtype=np.float64)
        expect = np.maximum(np.sqrt(np.sum(np.where(valid[fit], targets[fit], 0) ** 2, axis=0) / counts), 1e-4)
        ok = bool(np.all(part == 0) and np.array_equal(counts, np.asarray(stores[p]['target_counts']))
                  and np.allclose(scales, expect, rtol=1e-12, atol=0))
        if not ok:
            raise SystemExit('STOP: fit-only target scale check failed: ' + p)
        scale_checks[p] = dict(fit_rows=int(len(rows)), fit_only_scales_verified=True)
    s.target_scales = np.stack([np.asarray(stores[p]['target_scales'], dtype=np.float64) for p in s.products])
    s._split = {'fit': s._index_split('fit')}
    s.eligibility = lambda: {'fit': s._split['fit']['counts']}
    return s, scale_checks


def gather(sets, P, M, origins):
    """[2*256, 17600] float32 as consumed by the encoder (origin-major, asset-minor) plus label validity."""
    xs, valid, avail = [], [], []
    for start in range(0, len(origins), M.MAX_BATCH_ORIGINS):
        chunk = origins[start:start + M.MAX_BATCH_ORIGINS]
        inputs = P.arm_inputs(sets.batch('fit', chunk), 'joint', P.PAIR_REGISTRY)
        feats, available = inputs['features'], inputs['input_available']
        clean = torch.where(available[..., None], feats, torch.zeros_like(feats))   # AssetSetPhi4Model.forward
        xs.append(clean.reshape(-1, INPUT).numpy().copy())
        valid.append((inputs['target_valid'] & available[..., None]).numpy())
        avail.append(available.numpy())
    return np.concatenate(xs), np.concatenate(valid), np.concatenate(avail)


def column_stats(x):
    nonzero = (x != 0).sum(axis=0).astype(np.int32)
    srt = np.sort(x, axis=0)
    distinct = (1 + (np.diff(srt, axis=0) != 0).sum(axis=0)).astype(np.int32)
    xd = x.astype(np.float64)
    return dict(nonzero=nonzero, distinct=distinct,
                mean_abs=np.abs(xd).mean(axis=0), mean_sq=(xd * xd).mean(axis=0),
                max_abs=np.abs(xd).max(axis=0), l1=np.abs(xd).sum(axis=1), l2=np.sqrt((xd * xd).sum(axis=1)))


def classify(st, n):
    zero = st['nonzero'] == 0
    const_nonzero = (st['distinct'] == 1) & (st['nonzero'] == n)
    varying = st['distinct'] > 1
    assert int(zero.sum() + const_nonzero.sum() + varying.sum()) == INPUT
    return zero, const_nonzero, varying


def breakdown(mask, kind, channel, block):
    out = {}
    for k, kname in ((0, 'value'), (1, 'flag')):
        for c in range(CHANNELS):
            sel = mask & (kind == k) & (channel == c)
            if sel.any():
                per = {b: int((sel & (block == b)).sum()) for b, _ in BLOCKS}
                out['%s_ch%d_%s' % (kname, c, CHANNEL_NAMES[c])] = dict(total=int(sel.sum()),
                                                                     by_block={b: v for b, v in per.items() if v})
    return out


def missingness_patterns(x, kind, channel, block):
    """Observed flag patterns (flags are exact 0/1 by construction)."""
    n = len(x)
    flags = x[:, kind == 1].reshape(n, BUCKETS, CHANNELS) != 0
    values = x[:, kind == 0].reshape(n, BUCKETS, CHANNELS)
    out = dict(flag_values_are_0_or_1=bool(np.isin(x[:, kind == 1], (0., 1.)).all()),
               masked_values_are_zero=bool(np.all(values[flags] == 0)))
    out['flags_set_by_channel'] = {CHANNEL_NAMES[c]: int(flags[..., c].sum()) for c in range(CHANNELS)}
    out['channels_0_5_flags_identical'] = bool(np.all(flags[..., :6] == flags[..., :1]))
    m05, m6, m9 = flags[..., 0], flags[..., 6], flags[..., 9]
    combos = {}
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                combos['m0_5=%d,m6=%d,m9=%d' % (a, b, c)] = int(((m05 == a) & (m6 == b) & (m9 == c)).sum())
    out['bucket_presentation_flag_combinations'] = combos
    any_flag = flags.any(axis=(1, 2))
    out['presentations_with_any_flag'] = int(any_flag.sum())
    out['flags_per_presentation'] = dict(min=int(flags.sum(axis=(1, 2)).min()),
                                         max=int(flags.sum(axis=(1, 2)).max()),
                                         mean=float(flags.sum(axis=(1, 2)).mean()))
    bucket_block = np.repeat([b for b, k in BLOCKS], [k for _, k in BLOCKS])
    out['flagged_bucket_presentations_by_block'] = {b: int(flags[:, bucket_block == b, :].any(axis=2).sum())
                                                     for b, _ in BLOCKS}
    # value columns that are zero although not masked (exact standardized zero)
    out['unmasked_exact_zero_values_by_channel'] = {CHANNEL_NAMES[c]: int(((values[..., c] == 0) & ~flags[..., c]).sum())
                                                    for c in range(CHANNELS)}
    per_column = flags.sum(axis=0)                                 # [880,10] presentations with flag set
    hist = {}
    for c in MASKABLE:
        counts = per_column[:, c]
        hist[CHANNEL_NAMES[c]] = dict(columns_with_any=int((counts > 0).sum()),
                                      quantiles_of_nonzero=[int(q) for q in np.quantile(counts[counts > 0], (0, .5, .9, 1))]
                                      if (counts > 0).any() else [])
    out['maskable_flag_columns_with_missingness'] = hist
    return out


def fmt_floats(a, digits=7):
    return [float('%.*g' % (digits, v)) for v in np.asarray(a, dtype=np.float64)]


def main():
    t0 = time.time()
    manifest_sha = sha256_file(MANIFEST)
    m = json.load(open(MANIFEST))
    bound = m['bindings']['sources']
    from crypto_predictor import multiasset_sets as M
    from crypto_predictor import pair_preflight as P
    from crypto_predictor import pair_diagnostic as D
    sources, unbound = verify_sources(bound)

    stores = M.open_stores(ROOT / P.STORE, P.PAIR, verify='evidence', index_path=ROOT / P.INDEX)
    sets, scale_checks = fit_only_sets(M, P, stores)
    data_record = P.preprocessing_record(sets)
    if data_record != m['bindings']['data']:
        raise SystemExit('STOP: store provenance differs from the manifest data binding')
    plan = D.build_plan(sets, expected_batch_sha256=D.EXPECTED_BATCH_SHA256)
    plan_sha = P.digest(plan)
    if plan_sha != m['plan_sha256']:
        raise SystemExit('STOP: rebuilt plan digest %s differs from manifest plan_sha256 %s' % (plan_sha, m['plan_sha256']))
    recorded = {b: [u['origins_sha256'] for u in m['branches'][b]['updates']] for b in ('A', 'B')}
    if any(v != list(D.EXPECTED_BATCH_SHA256) for v in recorded.values()):
        raise SystemExit('STOP: manifest update batches differ from the expected batch hashes')

    bucket, kind, channel, block = column_index()
    batches, stats, classes = [], [], []
    for u, record in enumerate(plan['batches'], 1):
        origins = np.asarray(record['origins'], dtype=np.int64)
        if P._array_sha(origins) != D.EXPECTED_BATCH_SHA256[u - 1]:
            raise SystemExit('STOP: batch %d origins hash mismatch' % u)
        x, valid, avail = gather(sets, P, M, origins)
        trainer = m['branches']['A']['updates'][u - 1]['trainer']
        vc_by = {p: valid[:, j].sum(axis=0).tolist() for j, p in enumerate(P.PAIR)}
        if (int(valid.sum()) != trainer['valid_cells'] or vc_by != trainer['valid_cells_by_asset_horizon']
                or int(avail.sum()) != trainer['asset_presentations']):
            raise SystemExit('STOP: batch %d valid-label counts differ from the recorded trainer counts' % u)
        st = column_stats(x)
        cl = classify(st, len(x))
        batches.append(dict(
            update=u, origins_sha256=record['origins_sha256'], origins=len(origins),
            plan_positions=[record['start_position'], record['end_position']],
            input_shape=list(x.shape), dtype=str(x.dtype), presentations=int(len(x)),
            asset_presentations=int(avail.sum()), valid_label_cells=int(valid.sum()),
            valid_label_cells_by_asset_horizon=vc_by,
            input_sha256=hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),
            input_sha256_note='sha256 of the [512,17600] float32 C-order encoder input (origin-major, asset-minor); '
                              'a reproducibility key, not stored data',
            finite=bool(np.isfinite(x).all()),
            missingness=missingness_patterns(x, kind, channel, block)))
        stats.append(st)
        classes.append(cl)
        del x

    # ---------------------------------------------------------------- structural vs batch-specific
    s_flag78 = (kind == 1) & np.isin(channel, NEVER_MASKED)
    s_width0 = (kind == 0) & (channel == 8) & (block != 'A')
    s_widthA = (kind == 0) & (channel == 8) & (block == 'A')
    structural = s_flag78 | s_width0
    (z1, c1, v1), (z2, c2, v2) = classes
    zi, zu = z1 & z2, z1 | z2
    ci = c1 & c2
    structural_check = dict(
        never_set_flag_columns_ch7_8=int(s_flag78.sum()),
        exact_zero_width_value_columns_blocks_EDCB=int(s_width0.sum()),
        structural_zero_columns=int(structural.sum()),
        structural_all_zero_in_batch1=bool(np.all(z1[structural])),
        structural_all_zero_in_batch2=bool(np.all(z2[structural])),
        near_constant_width_columns_block_A=int(s_widthA.sum()),
        block_A_width_constant_nonzero_in_both=bool(np.all(ci[s_widthA])),
        block_A_width_values=sorted(set(float(stats[0]['mean_abs'][j]) for j in np.flatnonzero(s_widthA)) |
                                    set(float(stats[1]['mean_abs'][j]) for j in np.flatnonzero(s_widthA))))

    def pop(mask):
        return dict(columns=int(mask.sum()), columns_share=float(mask.sum() / INPUT),
                    projection_weights=int(mask.sum()) * HIDDEN,
                    projection_weight_share=float(mask.sum() / INPUT),
                    encoder_share=float(mask.sum() * HIDDEN / ENCODER_ELEMENTS),
                    breakdown=breakdown(mask, kind, channel, block))

    populations = dict(
        batch1=dict(all_zero=pop(z1), constant_nonzero=pop(c1), varying=pop(v1)),
        batch2=dict(all_zero=pop(z2), constant_nonzero=pop(c2), varying=pop(v2)),
        union=dict(all_zero_in_either=pop(zu), constant_nonzero_in_either=pop(c1 | c2)),
        intersection=dict(all_zero_in_both=pop(zi), constant_nonzero_in_both=pop(ci)),
        batch_specific=dict(
            zero_batch1_not_structural=pop(z1 & ~structural), zero_batch2_not_structural=pop(z2 & ~structural),
            zero_both_not_structural=pop(zi & ~structural),
            zero_batch1_only=pop(z1 & ~z2), zero_batch2_only=pop(z2 & ~z1),
            constant_nonzero_not_block_A_width_batch1=pop(c1 & ~s_widthA),
            constant_nonzero_not_block_A_width_batch2=pop(c2 & ~s_widthA)))

    # ---------------------------------------------------------------- K1 accounting (hard bounds, N1)
    enc = {}
    for b in ('A', 'B'):
        for u in m['branches'][b]['updates']:
            e = u['instrumentation']['families']['encoder']
            moved = round(e['moved_fraction'] * e['elements'])
            assert e['elements'] == ENCODER_ELEMENTS and abs(moved / e['elements'] - e['moved_fraction']) < 1e-15
            enc['%s%d' % (b, u['update'])] = dict(unmoved=e['elements'] - moved, moved=moved,
                                                 learning_rate=e['learning_rate'])
    Z1, Z12 = int(z1.sum()), int(zi.sum())
    U1, U12 = enc['B1']['unmoved'], enc['B2']['unmoved']
    E1, E12 = U1 - HIDDEN * Z1, U12 - HIDDEN * Z12
    bounds_hold = E1 >= 0 and E12 >= 0
    split_ok = bool(np.all(z1[structural]) and np.all(zi[structural]))
    k1 = dict(
        rule='docs/PAIR_UPDATE_ANALYSIS.md rev 3, section 1.6 / K1 (N1): consistent iff 5120*Z1 <= U_B1, '
             '5120*Z12 <= U_B2, E <= 1,474,560 (288 block-A width columns x 5120; no other population named in '
             'advance) and the split does not contradict the structural counts; refuted otherwise. Consistency '
             'is not proof of attribution.',
        Z1_zero_columns_batch1=Z1, Z12_zero_columns_both=Z12,
        U_B1=U1, U_B2=U12, bound_B1=dict(lhs=HIDDEN * Z1, rhs=U1, holds=HIDDEN * Z1 <= U1),
        bound_B2=dict(lhs=HIDDEN * Z12, rhs=U12, holds=HIDDEN * Z12 <= U12),
        E1=E1, E12=E12, allowance=ALLOWANCE_NEAR_CONSTANT,
        E1_within_allowance=0 <= E1 <= ALLOWANCE_NEAR_CONSTANT,
        E12_within_allowance=0 <= E12 <= ALLOWANCE_NEAR_CONSTANT,
        structural_split_ok=split_ok,
        verdict=('consistent' if bounds_hold and E1 <= ALLOWANCE_NEAR_CONSTANT and E12 <= ALLOWANCE_NEAR_CONSTANT
                 and split_ok else 'refuted'),
        unmoved_counts_all_rows=enc,
        A_unmoved_note='at rate A every nonzero fp32 weight moves by >= 1 ulp of decay; zero-column weights '
                       '(nonzero init) therefore move at A; the A unmoved counts are outside the column mechanism')
    implied = dict(
        rev3_implied_maskable_flags_with_missingness_batch1='708-709',
        measured_maskable_flags_with_missingness_batch1=int(((kind == 1) & np.isin(channel, MASKABLE) & ~z1).sum()),
        rev3_implied_union='about 1,105',
        measured_maskable_flags_with_missingness_union=int(((kind == 1) & np.isin(channel, MASKABLE) & ~zi).sum()))

    # ---------------------------------------------------------------- I1-I4 aggregates and I5 manifest
    arrays = {}
    for u, st in enumerate(stats, 1):
        arrays['I1_nonzero_count_b%d' % u] = (st['nonzero'], '<i4')
        arrays['I2_distinct_count_b%d' % u] = (st['distinct'], '<i4')
        arrays['I3_mean_abs_b%d' % u] = (st['mean_abs'].astype(np.float32), '<f4')
        arrays['I3_mean_sq_b%d' % u] = (st['mean_sq'].astype(np.float32), '<f4')
        arrays['I4_l1_b%d' % u] = (st['l1'].astype(np.float32), '<f4')
        arrays['I4_l2_b%d' % u] = (st['l2'].astype(np.float32), '<f4')
    flags = dict(zero_b1=z1, zero_b2=z2, const_nonzero_b1=c1, const_nonzero_b2=c2, structural=structural,
                 block_A_width=s_widthA)
    i5 = {k: array_sha(a, d) for k, (a, d) in arrays.items()}
    i5.update({'flag_' + k: array_sha(v, '<i1') for k, v in flags.items()})
    sigma = {}
    for u, st in enumerate(stats, 1):
        sigma['b%d' % u] = dict(
            sigma_pre_init_estimate=float(1e-3 * np.sqrt(st['mean_sq'].sum())),
            sigma_pre_rule='0.001*sqrt(sum_j mean x_j^2) (N(0,1e-3) input weights, zero bias; an estimate)',
            l1=dict(min=float(st['l1'].min()), median=float(np.median(st['l1'])), max=float(st['l1'].max())),
            l2=dict(min=float(st['l2'].min()), median=float(np.median(st['l2'])), max=float(st['l2'].max())),
            max_abs_over_columns=float(st['max_abs'].max()))
    tiny = {}
    for u, (st, (z, c, v)) in enumerate(zip(stats, classes), 1):
        nz = ~z
        tiny['b%d' % u] = {('nonzero_columns_max_abs_below_%g' % t): int((nz & (st['max_abs'] < t)).sum())
                           for t in (1e-12, 1e-8, 1e-6, 1e-4, 1e-2)}
    out = dict(
        schema='pair_update_r1_columns_v1', task='pair-update-r1-v1', actor=ACTOR,
        labels=dict(M='measured on the reproduced FIT batches or read from the manifest',
                    D='derived arithmetic'),
        produced_by=dict(script='scratch/r1_measure_columns.py', script_sha256=sha256_file(Path(__file__)),
                         python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__,
                         cuda_visible=torch.cuda.is_available()),
        bindings=dict(manifest=str(MANIFEST.relative_to(ROOT)), manifest_sha256=manifest_sha,
                      plan_sha256_rebuilt=plan_sha, plan_sha256_manifest=m['plan_sha256'],
                      config_sha256=m['config_sha256'], sources_verified=sources, unbound_imported_modules=unbound,
                      data=data_record, fit_only_index=dict(split_bounds=list(M.SPLIT_BOUNDS['fit']),
                                                             eligibility=sets.eligibility()['fit'],
                                                             target_scale_checks=scale_checks),
                      sampler=dict(seed=7, epoch=0, rule='SynchronizedSets.epoch_order fit permutation; update u = '
                                   '[(u-1)*256, u*256)', expected_batch_sha256=list(D.EXPECTED_BATCH_SHA256),
                                   manifest_batch_sha256=recorded)),
        batches=batches, structural_check=structural_check, populations=populations, k1_accounting=k1,
        rev3_implied_vs_measured=implied, input_scale=sigma, tiny_magnitude_nonzero_columns=tiny,
        column_layout='column j: bucket j//20 (blocks E120,D184,C96,B192,A288 in order), j%20<10 value channel '
                      'j%20, else flag of channel j%20-10',
        I5_hash_manifest=dict(rule='sha256 of the little-endian array bytes in the stated dtype (int32 / float32; '
                                   'flags int8 0/1); per-column arrays [17600], per-presentation arrays [512]',
                              sha256=i5),
        arrays={k: (a.tolist() if d == '<i4' else fmt_floats(a)) for k, (a, d) in arrays.items()},
        flags={k: np.flatnonzero(v).tolist() if v.sum() < INPUT / 2 else dict(complement=np.flatnonzero(~v).tolist())
               for k, v in flags.items()})
    OUTPUT.write_text(json.dumps(out, separators=(',', ':')) + '\n')
    summary = dict(out_bytes=OUTPUT.stat().st_size, plan_ok=plan_sha == m['plan_sha256'],
                   batches=[{k: b[k] for k in ('update', 'origins_sha256', 'input_shape', 'valid_label_cells',
                                                'input_sha256')} for b in batches],
                   structural_check=structural_check, k1=k1, implied=implied, sigma=sigma, tiny=tiny,
                   counts={'%s_%s' % (g, n): v['columns'] for g, d in populations.items() for n, v in d.items()},
                   seconds=round(time.time() - t0, 2))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
