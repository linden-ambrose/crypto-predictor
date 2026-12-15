"""Independent six-origin selected-checkpoint oracle; no GPU launch capability."""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

TOLERANCE = 1e-4
Z80 = 1.2815515655446004
HORIZONS = (3, 24, 168)


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _rows(store, partition, all_horizons=False):
    rows = np.asarray(store['partitionindices'][partition], dtype=np.int64)
    expected = 2 if partition == 'calibration' else 3
    if np.any(np.asarray(store['partitions'])[rows] != expected):
        raise ValueError('Oracle partition index disagrees with actual partition')
    valid = np.asarray(store['validlabels'][rows], dtype=bool)
    times = np.asarray(store['origins'][rows])
    begin, end = (1727740800, 1735689600) if partition == 'calibration' else (1735689600, 1751328000)
    if np.any(times % 3600) or np.any(times < begin) or np.any(times >= end):
        raise ValueError('Oracle rows are outside exact chronological hourly phase')
    endpoints = times[:, None] + np.asarray(HORIZONS)[None, :] * 3600
    if (not np.array_equal(store['label_endpoints'][rows], endpoints)
            or np.any(valid & (endpoints >= end))):
        raise ValueError('Oracle row label endpoint/maturity disagreement')
    return rows[valid.all(axis=1) if all_horizons else valid.any(axis=1)]


def _ledger(path, store, rows, partition):
    """Check the complete saved population, while replaying only sampled values."""
    origins = {int(store['origins'][r]): int(r) for r in rows}
    expected_modes = ('raw',) if partition == 'calibration' else ('raw', 'calibrated')
    expected = {(t, h, mode) for t, r in origins.items()
                for j, h in enumerate(HORIZONS) if store['validlabels'][r, j]
                for mode in expected_modes}
    ledger = {}
    with Path(path).open() as stream:
        for line in stream:
            record = json.loads(line)
            key = (record['origin_timestamp'], record['horizon'], record['mode'])
            if key not in expected or key in ledger:
                raise ValueError('Unexpected/duplicate oracle prediction cell')
            t, h, mode = key
            r = origins[t]
            j = HORIZONS.index(h)
            if any(type(record[k]) is not int for k in
                   ('origin_timestamp', 'forecast_timestamp', 'label_endpoint', 'label_available', 'horizon')):
                raise ValueError('Oracle requires exact integer prediction timestamps')
            if (record['asset'] != 'LTC-USD' or record['label_valid'] is not True
                    or record['split_id'] != partition + ('-2024Q4' if partition == 'calibration' else '-2025H1')
                    or record['forecast_timestamp'] != t + 60
                    or record['label_endpoint'] != int(store['label_endpoints'][r, j])
                    or record['label_available'] != record['label_endpoint'] + 60
                    or record['dataset_id'] != store['metadata']['data_version']
                    or record['training_cutoff'] != 1719792000 or record['fit_cutoff'] != 1719792000
                    or record['selection_cutoff'] != 1727740800
                    or record['model_id'] != 'highres-phi4-seed7-' + mode
                    or record['distribution'] != 'gaussian' or record['gaussian'] is not True
                    or record['valid_horizons'] != np.asarray(store['validlabels'][r], dtype=bool).tolist()):
                raise ValueError('Oracle prediction chronology/provenance disagrees')
            for k in ('mean', 'center', 'sigma', 'lower', 'upper', 'target', 'raw_sigma',
                      'raw_standardized_variance', 'target_scale', 'calibration_factor'):
                if not math.isfinite(record[k]):
                    raise ValueError('Nonfinite oracle prediction field')
            if record['center'] != record['mean'] or record['sigma'] <= 0 or record['raw_sigma'] <= 0:
                raise ValueError('Invalid mean/sigma declaration')
            if abs(record['target'] - float(store['targets'][r, j])) > 1e-12:
                raise ValueError('Oracle canonical target disagreement')
            ledger[key] = record
    if set(ledger) != expected:
        raise ValueError('Oracle saved prediction population is incomplete')
    return ledger


def _independent_output(model, store, row, device):
    """Rebuild flattening, encoder formula, two tokens and both linear heads."""
    values = np.array(store['features'][[row]], dtype=np.float32, copy=True)
    missing = np.array(store['missingness'][[row]], dtype=bool, copy=True)
    if values.shape != (1, 880, 10) or not np.isfinite(values[~missing]).all():
        raise ValueError('Oracle requires finite observed 880x10 input')
    values[missing] = 0
    flat = np.concatenate((values, missing.astype(np.float32)), axis=-1).reshape(1, 17600)
    e = model.encoder
    x = torch.as_tensor(flat, device=device, dtype=e.input_projection.weight.dtype)
    u = F.gelu(F.linear(x, e.input_projection.weight, e.input_projection.bias))
    inner = F.layer_norm(u, e.inner_norm.normalized_shape, e.inner_norm.weight, e.inner_norm.bias, e.inner_norm.eps)
    residual = F.linear(F.gelu(F.linear(inner, e.residual_in.weight, e.residual_in.bias)),
                        e.residual_out.weight, e.residual_out.bias)
    encoded = F.layer_norm(u + residual, e.final_norm.normalized_shape,
                           e.final_norm.weight, e.final_norm.bias, e.final_norm.eps)
    tokens = torch.stack((encoded + model.asset_embedding.weight[0],
                          model.readout_queries.weight[0].expand(1, -1)), dim=1)
    floating = next((p for p in model.backbone.parameters() if p.is_floating_point()), None)
    if floating is not None:
        tokens = tokens.to(floating.dtype)
    hidden = model.backbone(inputs_embeds=tokens,
                            attention_mask=torch.ones(1, 2, dtype=torch.long, device=device),
                            use_cache=False, return_dict=True).last_hidden_state
    if hidden.shape != (1, 2, encoded.shape[-1]):
        raise ValueError('Oracle backbone did not return two hidden positions')
    query = hidden[:, -1].float()
    mu = F.linear(query, model.head.mean_head.weight, model.head.mean_head.bias)
    rho = F.linear(query.detach(), model.head.variance_head.weight, model.head.variance_head.bias)
    variance = F.softplus(rho.float()) + model.head.variance_floor
    if not torch.isfinite(mu).all() or not torch.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError('Oracle nonfinite mean/variance')
    return mu[0].float().cpu().numpy(), variance[0].float().cpu().numpy()


def verify_predictions(model, store, scales, selected_checkpoint, calibration_path,
                       validation_path, output_path, caps, device):
    """Reload into the same backbone and independently check six origins, micro1."""
    caps.check()
    destination = Path(output_path)
    if destination.exists():
        raise FileExistsError('Never reuse a previous oracle receipt')
    scales = np.asarray(scales, dtype=np.float64)
    if scales.shape != (3,) or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError('Oracle requires positive fit-only target scales')
    backbone_id = id(model.backbone)
    payload = torch.load(selected_checkpoint, map_location='cpu', weights_only=False)
    identity = payload['identity']
    if (payload.get('format') != 'ltc-highres-full-v1' or not payload['selected']
            or identity['data'] != store['metadata']):
        raise ValueError('Oracle selected-checkpoint data identity mismatch')
    np.testing.assert_array_equal(identity['scales'], scales)
    np.testing.assert_array_equal(identity['mean'], np.asarray(store['mean']))
    np.testing.assert_array_equal(identity['std'], np.asarray(store['std']))
    if identity['model'] != model.checkpoint_metadata():
        raise ValueError('Oracle selected-checkpoint model/layout mismatch')
    source_root = Path(__file__).resolve().parents[1]
    for name, digest in identity['source_hashes'].items():
        if _sha(source_root / name) != digest:
            raise ValueError('Oracle selected-checkpoint source identity mismatch')
    custom = {name for name in model.state_dict() if not name.startswith('backbone.')}
    if set(payload['model']) != custom:
        raise ValueError('Oracle selected custom weights incomplete')
    model.load_state_dict(payload['model'], strict=False)
    selected_update = int(payload['state']['best_update'])
    del payload
    if id(model.backbone) != backbone_id:
        raise ValueError('Oracle must reuse the same backbone')
    model.eval()
    model.backbone.eval()
    calibration_rows = _rows(store, 'calibration')
    validation_rows = _rows(store, 'validation', all_horizons=True)
    if min(len(calibration_rows), len(validation_rows)) < 3:
        raise ValueError('Oracle needs three distinct origins in each population')
    cal = _ledger(calibration_path, store, calibration_rows, 'calibration')
    val = _ledger(validation_path, store, validation_rows, 'validation')
    fitted = []
    ratio_inputs = []
    for h in HORIZONS:
        ratios = [abs(r['target'] - r['mean']) / r['sigma'] for (t, horizon, mode), r in cal.items() if horizon == h]
        if not ratios:
            raise ValueError('Missing calibration horizon')
        ratio_inputs.append(ratios)
        fitted.append(max(float(np.quantile(ratios, .8)) / Z80, 1e-6))
    calibration_meta = json.loads((Path(calibration_path).parent / 'calibration.json').read_text())
    if calibration_meta['source_sha256'] != _sha(calibration_path):
        raise ValueError('Oracle calibration-factor source mismatch')
    if (calibration_meta['quantile'] != .8 or calibration_meta['quantile_method'] != 'linear'
            or calibration_meta['gaussian_z80'] != Z80 or calibration_meta['factor_floor'] != 1e-6
            or calibration_meta['counts'] != [len(r) for r in ratio_inputs]):
        raise ValueError('Oracle calibration convention/count mismatch')
    for h, ratios in zip(HORIZONS, ratio_inputs):
        np.testing.assert_allclose(calibration_meta['ratios'][str(h)], ratios, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(calibration_meta['factors'], fitted, rtol=1e-12, atol=1e-15)
    checked = []
    maximum = 0.
    with torch.no_grad():
        for partition, population, ledger in [('calibration', calibration_rows, cal), ('validation', validation_rows, val)]:
            for row in (population[0], population[len(population) // 2], population[-1]):
                caps.check()
                mu, variance = _independent_output(model, store, int(row), device)
                sigma = np.sqrt(variance).astype(np.float32).astype(np.float64) * scales
                mean = mu.astype(np.float64) * scales
                origin = int(store['origins'][row])
                comparisons = 0
                for j, h in enumerate(HORIZONS):
                    if not store['validlabels'][row, j]:
                        continue
                    for mode in ('raw',) if partition == 'calibration' else ('raw', 'calibrated'):
                        r = ledger[(origin, h, mode)]
                        factor = fitted[j] if mode == 'calibrated' else 1.
                        sd = sigma[j] * factor
                        expect = {'center': mean[j], 'mean': mean[j], 'raw_sigma': sigma[j],
                                  'sigma': sd, 'lower': mean[j] - Z80 * sd, 'upper': mean[j] + Z80 * sd}
                        for field, value in expect.items():
                            error = abs(r[field] - float(value)) / scales[j]
                            maximum = max(maximum, error)
                            if error > TOLERANCE:
                                raise ValueError('Oracle selected numerical prediction mismatch: ' + field)
                        if (abs(r['raw_standardized_variance'] - float(variance[j])) > TOLERANCE
                                or abs(r['target_scale'] - scales[j]) > 1e-15
                                or abs(r['calibration_factor'] - factor) > 1e-12
                                or r['variance_floor'] != model.head.variance_floor):
                            raise ValueError('Oracle variance/scale/factor metadata mismatch')
                        saturated = bool(variance[j] <= model.head.variance_floor * 1.001)
                        if (r['raw_variance_floor_saturated'] is not saturated
                                or r['variance_floor_saturated'] is not saturated):
                            raise ValueError('Oracle raw floor-saturation declaration mismatch')
                        comparisons += 1
                checked.append({'partition': partition, 'row': int(row), 'origin': origin, 'records_checked': comparisons})
                del mu, variance, mean, sigma
                caps.check()
    receipt = {'status': 'PASS', 'selected_update': selected_update,
               'selected_checkpoint_sha256': _sha(selected_checkpoint),
               'calibration_sha256': _sha(calibration_path), 'validation_sha256': _sha(validation_path),
               'oracle_source_sha256': _sha(__file__), 'microbatch': 1, 'origins_checked': checked,
               'standardized_tolerance': TOLERANCE, 'max_standardized_prediction_error': float(maximum),
               'same_backbone': True, 'no_grad': True,
               'scope': 'six-origin selected-checkpoint parity; full ledger chronology/targets; not full CUDA trajectory or full numerical replay'}
    caps.check()
    temporary = destination.with_name(destination.name + '.tmp')
    with temporary.open('x') as stream:
        json.dump(receipt, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, destination)
    descriptor = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    caps.check()
    if json.loads(destination.read_text()) != receipt:
        raise ValueError('Oracle returned/written receipt mismatch')
    return receipt
