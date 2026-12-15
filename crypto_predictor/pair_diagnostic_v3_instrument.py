"""Lightweight, read-only additions to the reviewed v2 diagnostic instrumentation (v3: branches B and C).

Everything here is computed on the CPU from values the unchanged v2 code already holds:
  * per RATE GROUP (encoder / mean / variance) aggregates of the v2 per-family optimizer record
    (crypto_predictor/pair_diagnostic.DiagnosticSetAdamW._record): post-clip gradient norm (measured on the
    CPU accumulators), pre-clip norm (post-clip / the coefficient of its clip group; the existing clip call
    scales a whole clip group by ONE coefficient, so this is exact up to float rounding), a cross-check of
    the derived pre-clip norms against the clip call's own totals, update norms, RMS update / lr and
    finiteness flags;
  * prediction summaries of one measurement: predicted-mean spread across origins (population std, min,
    max, range per asset/horizon and pooled), residual bias, target spread and pooled variance summaries;
  * prediction change between two measurements of the SAME origins (RMS / max |d mu|, d variance).
No device tensor is created, copied or read here; no full tensor, gradient or per-microstep log is stored.
Inputs are [n, N, H] arrays (origins x assets x horizons) and a boolean valid-cell mask of the same shape;
invalid cells never enter any arithmetic.
"""
from __future__ import annotations

import math

import numpy as np

RATE_GROUP_CLIP = dict(encoder='mean_shared', mean='mean_shared', variance='variance')
CLIP_CHECK_TOLERANCE = 1e-4        # relative; derived pre-clip totals vs the clip call (float32 rounding only)


def _finite(value):
    return value is not None and math.isfinite(value)


# ---------------------------------------------------------------- optimizer record: rate groups

def family_rate_groups(group_names, family):
    """family -> rate group, from the optimizer's own group membership (never from a name list here)."""
    result = {}
    for group, names in group_names.items():
        for name in names:
            f = family(name)
            if result.setdefault(f, group) != group:
                raise ValueError('family %s spans two rate groups' % f)
    return result


def rate_group_summary(record, rates, family_group):
    """Aggregate the v2 per-family record into the three AdamW rate groups (CPU arithmetic only)."""
    families, clip = record['families'], record['clip']
    groups = {}
    for group, lr in rates.items():
        members = sorted(f for f, g in family_group.items() if g == group and f in families)
        if not members:
            raise ValueError('rate group without a recorded family: ' + group)
        e = [families[f] for f in members]
        clip_group = RATE_GROUP_CLIP[group]
        if any(x['clip_group'] != clip_group for x in e):
            raise ValueError('family clip group differs from its rate group clip group')
        coefficient = clip[clip_group]['coefficient']
        elements = sum(x['elements'] for x in e)
        post = math.sqrt(sum(x['gradient_norm_post_clip'] ** 2 for x in e))
        pre = post / coefficient if coefficient > 0 else None
        update = math.sqrt(sum(x['update_norm'] ** 2 for x in e))
        before = math.sqrt(sum(x['parameter_norm_before'] ** 2 for x in e))
        after = math.sqrt(sum(x['parameter_norm_after'] ** 2 for x in e))
        moved = sum(round(x['moved_fraction'] * x['elements']) for x in e)
        groups[group] = dict(
            families=members, tensors=sum(x['tensors'] for x in e), elements=elements, learning_rate=lr,
            clip_group=clip_group, clip_coefficient=coefficient,
            gradient_norm_pre_clip=pre, gradient_norm_post_clip=post,
            update_norm=update, parameter_norm_before=before, parameter_norm_after=after,
            relative_update=None if max(before, after) == 0 else update / max(before, after),
            update_rms=update / math.sqrt(elements), update_rms_over_lr=update / math.sqrt(elements) / lr,
            update_max_abs=max(x['update_max_abs'] for x in e),
            update_max_abs_over_lr=max(x['update_max_abs'] for x in e) / lr,
            moved_fraction=moved / elements,
            finite=all(_finite(v) for v in (post, update, before, after)) and (pre is None or _finite(pre)))
    checks = {}
    for clip_group, members in (('mean_shared', ('encoder', 'mean')), ('variance', ('variance',))):
        derived = math.sqrt(sum((groups[g]['gradient_norm_pre_clip'] or 0.) ** 2 for g in members))
        reported = clip[clip_group]['pre_clip_norm']
        relative = abs(derived - reported) / max(abs(reported), 1e-30)
        checks[clip_group] = dict(derived_pre_clip_norm=derived, clip_call_pre_clip_norm=reported,
                                  relative_difference=relative, consistent=relative <= CLIP_CHECK_TOLERANCE)
    return dict(groups=groups, clip_consistency=checks,
                definition=('per AdamW rate group: post-clip norm measured on the CPU accumulators; pre-clip norm = '
                            'post-clip / clip coefficient of the group (one coefficient per clip group); '
                            'clip_consistency compares the derived totals with the existing clip call; update '
                            'norms from the v2 CPU master snapshot'))


def record_finiteness(record, gradient_sumsq):
    families = record['families']
    gradients = all(math.isfinite(v) for v in gradient_sumsq.values())
    updates = all(_finite(f['update_norm']) and _finite(f['parameter_norm_after']) for f in families.values())
    clip = all(_finite(c['pre_clip_norm']) for c in record['clip'].values())
    return dict(post_clip_gradients=gradients, masters_and_updates=updates, clip_norms=clip,
                all_finite=gradients and updates and clip,
                note='from the chunked float64 CPU reductions; any nonfinite element makes its sum nonfinite')


# ---------------------------------------------------------------- predictions

def _variance(rho, floor):
    import torch
    from .mean_variance import variance_from_rho
    rho = np.asarray(rho, dtype=np.float32)
    safe = np.where(np.isfinite(rho), rho, 0.).astype(np.float32)
    return variance_from_rho(torch.from_numpy(safe), floor).numpy().astype(np.float64)


def _per_cell(values, valid, products, reducer):
    out = {}
    for j, p in enumerate(products):
        row = []
        for k in range(values.shape[2]):
            sel = valid[:, j, k]
            row.append(reducer(values[:, j, k][sel]) if sel.any() else None)
        out[p] = row
    return out


def _std(x):
    return float(np.sqrt(np.mean((x - x.mean()) ** 2)))


def prediction_summary(mu, rho, target, valid, products, floor):
    """Spread of predicted means across origins and variance summaries over valid cells (float64)."""
    mu = np.asarray(mu, dtype=np.float64); valid = np.asarray(valid, dtype=bool)
    y = np.asarray(target, dtype=np.float64)
    variance = _variance(rho, floor)
    if mu.shape != valid.shape or y.shape != valid.shape or variance.shape != valid.shape:
        raise ValueError('prediction, target and mask shapes differ')
    total = int(valid.sum())
    if not total:
        raise ValueError('no valid cell')
    m, v, r = mu[valid], variance[valid], (y - mu)[valid]
    # pooled within-cell spread: sqrt(mean over asset/horizon cells of the across-origin variance), cells weighted
    # by their valid counts; separates origin-to-origin spread from fixed per-horizon offsets.
    within, count = 0., 0
    for j in range(valid.shape[1]):
        for k in range(valid.shape[2]):
            sel = valid[:, j, k]
            if sel.any():
                x = mu[:, j, k][sel]
                within += float(((x - x.mean()) ** 2).sum()); count += int(sel.sum())
    finite = bool(np.isfinite(m).all() and np.isfinite(v).all())
    return dict(
        valid_cells=total,
        predicted_mean_std_by_asset_horizon=_per_cell(mu, valid, products, _std),
        predicted_mean_min_by_asset_horizon=_per_cell(mu, valid, products, lambda x: float(x.min())),
        predicted_mean_max_by_asset_horizon=_per_cell(mu, valid, products, lambda x: float(x.max())),
        target_std_by_asset_horizon=_per_cell(y, valid, products, _std),
        residual_mean_by_asset_horizon=_per_cell(y - mu, valid, products, lambda x: float(x.mean())),
        predicted_mean_within_cell_std=math.sqrt(within / count),
        predicted_mean_pooled=dict(mean=float(m.mean()), std=_std(m), min=float(m.min()), max=float(m.max()),
                                   mean_abs=float(np.abs(m).mean())),
        residual_pooled=dict(mean=float(r.mean()), rms=float(np.sqrt((r ** 2).mean()))),
        predicted_variance_pooled=dict(min=float(v.min()), median=float(np.median(v)), max=float(v.max()),
                                       mean=float(v.mean()), log_std=_std(np.log(v))),
        finite=finite,
        definitions=dict(std='population std across origins of the valid cells of one asset/horizon',
                         within_cell_std='sqrt(sum of squared deviations from each asset/horizon mean / valid cells)',
                         variance='softplus(rho) + floor (the objective variance)'))


def prediction_change(before, after, valid, products, floor):
    """Change of predictions between two measurements of the SAME origins (same order, same valid cells)."""
    mu0, rho0 = (np.asarray(a) for a in before)
    mu1, rho1 = (np.asarray(a) for a in after)
    valid = np.asarray(valid, dtype=bool)
    if mu0.shape != mu1.shape or mu0.shape != valid.shape or rho0.shape != rho1.shape:
        raise ValueError('prediction change needs measurements of the same origins')
    dmu = (mu1.astype(np.float64) - mu0.astype(np.float64))
    dvar = _variance(rho1, floor) - _variance(rho0, floor)
    d, w = dmu[valid], dvar[valid]
    return dict(
        valid_cells=int(valid.sum()),
        mean_change_rms=float(np.sqrt((d ** 2).mean())), mean_change_max_abs=float(np.abs(d).max()),
        mean_change_signed_mean=float(d.mean()),
        mean_change_rms_by_asset_horizon=_per_cell(dmu, valid, products, lambda x: float(np.sqrt((x ** 2).mean()))),
        mean_change_signed_by_asset_horizon=_per_cell(dmu, valid, products, lambda x: float(x.mean())),
        variance_change_mean=float(w.mean()), variance_change_max_abs=float(np.abs(w).max()),
        identical=bool((dmu[valid] == 0).all() and (dvar[valid] == 0).all()),
        finite=bool(np.isfinite(d).all() and np.isfinite(w).all()),
        note='after minus before on identical origins, labels and masks (eval-mode predictions)')
