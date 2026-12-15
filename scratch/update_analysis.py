"""CPU-only update-stability analysis for task pair-update-analysis-v1 (model role).

Scope and discipline
- Reads ONE small existing evidence file: the pair-diagnostic-v2 manifest (JSON). It never reads
  weights, checkpoints, Phi-4 shards, data stores or .env, and never touches a GPU
  (CUDA_VISIBLE_DEVICES is cleared before torch is imported; the script refuses to run if CUDA
  is visible).
- Sections tagged MANIFEST/DERIVED are arithmetic on manifest numbers and on initialization
  rules copied from the code (crypto_predictor/highres_model.py, asset_set_attention.py,
  asset_set_optim.py, highres_memory.ADAMW_PRESET).
- Sections tagged SYNTHETIC use random tensors only. They demonstrate floating-point and
  AdamW mechanics. They say nothing about forecasting and make no predictive claim.

Usage (CPU only, from the worktree root):
    CUDA_VISIBLE_DEVICES= ../../.venv/bin/python -I scratch/update_analysis.py [manifest.json]
Prints one JSON document.
"""
import json
import math
import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np  # noqa: E402
import torch  # noqa: E402

if torch.cuda.is_available():
    raise SystemExit('refusing to run: CUDA is visible; this analysis is CPU-only')

DEFAULT_MANIFEST = '/home/linde/Desktop/crypto-predictor/runs/pair-diagnostic-v2/actual-diagnostic/manifest.json'

# Copied from code (not read from weights).
WD, BETAS, EPS = 1e-4, (0.9, 0.999), 1e-8          # highres_memory.ADAMW_PRESET / asset_set_optim
RATES = {'A': 3e-4, 'B': 0.1 * 3e-4}               # encoder rate group; B is the exact IEEE product
INPUT, HIDDEN, BOTTLENECK = 17600, 5120, 1024       # highres_model.HistoryEncoder
INPUT_INIT_STD, RESIDUAL_INIT_STD = 1e-3, 1e-5
LORA_A_BOUND = 1 / math.sqrt(5120)                  # kaiming_uniform_(a=sqrt(5)), fan_in 5120
LINEAR_DEFAULT_BOUND = 1 / math.sqrt(HIDDEN)        # residual_in weight keeps nn.Linear default init


def f32(x):
    return float(np.float32(x))


def ulp32(x):
    return float(np.spacing(np.float32(abs(x))))


def ulp_bf16(x):
    e = math.floor(math.log2(abs(x)))
    return 2.0 ** (e - 7)


# ------------------------------------------------------------------ MANIFEST / DERIVED

def manifest_section(path):
    m = json.load(open(path))
    out = {}
    fams = {}
    for b in ('A', 'B'):
        for u in m['branches'][b]['updates']:
            fams[(b, u['update'])] = u['instrumentation']['families']
    enc = {k: v['encoder'] for k, v in fams.items()}
    elements = enc[('A', 1)]['elements']
    composition = dict(
        input_projection_weight=INPUT * HIDDEN, input_projection_bias=HIDDEN,
        inner_norm=2 * HIDDEN, residual_in_weight=HIDDEN * BOTTLENECK, residual_in_bias=BOTTLENECK,
        residual_out_weight=BOTTLENECK * HIDDEN, residual_out_bias=HIDDEN, final_norm=2 * HIDDEN)
    flag_columns = INPUT // 2                       # flatten_inputs: per bucket 10 values then 10 flags
    out['encoder_family'] = dict(
        elements_manifest=elements, tensors_manifest=enc[('A', 1)]['tensors'],
        elements_from_code=sum(composition.values()), composition=composition,
        input_projection_share=composition['input_projection_weight'] / elements,
        missing_flag_columns=flag_columns,
        missing_flag_column_elements=flag_columns * HIDDEN,
        missing_flag_column_share=flag_columns * HIDDEN / elements)
    # expected init norm from the init rules (no weights read)
    var_sum = (composition['input_projection_weight'] * INPUT_INIT_STD ** 2
               + composition['residual_in_weight'] * LINEAR_DEFAULT_BOUND ** 2 / 3
               + composition['residual_out_weight'] * RESIDUAL_INIT_STD ** 2
               + 2 * HIDDEN * 1.0)                  # two LayerNorm weight vectors of ones; biases zero
    out['encoder_init_norm'] = dict(expected_from_init_rules=math.sqrt(var_sum),
                                    manifest_parameter_norm_before=enc[('A', 1)]['parameter_norm_before'])
    rows = {}
    for (b, k), e in sorted(enc.items()):
        lr = e['learning_rate']
        moved = round(e['moved_fraction'] * elements)
        unmoved = elements - moved
        q = (e['update_rms_over_lr'] ** 2) / e['moved_fraction'] if e['moved_fraction'] else None
        rows['%s%d' % (b, k)] = dict(
            learning_rate=lr, moved_elements=moved, unmoved_elements=unmoved,
            unmoved_over_5120=unmoved / HIDDEN,
            unmoved_minus_floor_cols_x5120=unmoved - (unmoved // HIDDEN) * HIDDEN,
            update_norm=e['update_norm'],
            update_norm_if_moving_elements_step_lr=lr * math.sqrt(moved),
            mean_sq_step_over_lr_among_moved=q,
            update_rms_over_lr=e['update_rms_over_lr'], update_max_abs_over_lr=e['update_max_abs_over_lr'])
    out['encoder_rows'] = rows
    # in-run control: LoRA A gets exactly zero gradient at update 1 (B zero-initialized)
    ctrl = {}
    for b in ('A', 'B'):
        qa = fams[(b, 1)]['Q_A']
        ctrl[b] = {k: qa[k] for k in ('gradient_norm_post_clip', 'moved_fraction', 'update_max_abs',
                                      'relative_update', 'update_rms_over_lr')}
    out['zero_gradient_control_Q_A_update1'] = ctrl
    # loss response exponent dL ~ eta^p (same examples, eval mode)
    loss = {}
    for b in ('A', 'B'):
        u1 = m['branches'][b]['updates'][0]
        loss[b] = dict(subset_before=u1['subset_before']['point'], subset_after=u1['subset_after']['point'],
                       monitor_after=u1['monitor_after']['point'])
    mon_before = 1.1429  # QA table value (monitor_initial point); used only for the ratio below
    try:
        mon_before = m['branches']['A']['monitor_initial']['point']
    except (KeyError, TypeError):
        pass
    dA = loss['A']['subset_after'] - loss['A']['subset_before']
    dB = loss['B']['subset_after'] - loss['B']['subset_before']
    mA = loss['A']['monitor_after'] - mon_before
    mB = loss['B']['monitor_after'] - mon_before
    out['loss_response_update1'] = dict(
        point_losses=loss, monitor_before=mon_before,
        subset_increase=dict(A=dA, B=dB, B_over_A=dB / dA, exponent_p=math.log10(dA / dB)),
        monitor_increase=dict(A=mA, B=mB, B_over_A=mB / mA, exponent_p=math.log10(mA / mB)),
        note='dL ~ eta^p: p=2 for a curvature-dominated quadratic, p=1 linear; p<1 means saturation')
    return out


# Copied from crypto_predictor/highres_contracts.BLOCKS (name, left, right, width_seconds, buckets) and
# highres_features.FeatureBuilder.features: flags are written only for channels 0-5, 6 and 9; channel 8
# is the bucket width in hours, constant per bucket. QA C1 (docs/QA_PAIR_UPDATE_ANALYSIS.md).
BLOCKS = (('E', 21600, 120), ('D', 10800, 184), ('C', 3600, 96), ('B', 900, 192), ('A', 300, 288))
NEVER_MASKED_CHANNELS = (7, 8)
MASKABLE_CHANNELS = (0, 1, 2, 3, 4, 5, 6, 9)


def structural_columns_section(unmoved_b1, unmoved_b2, elements=100629504):
    """DERIVED from code constants (no data read): input columns that are zero/constant by construction."""
    buckets = sum(n for _, _, n in BLOCKS)
    width_values = {}
    for name, width, n in BLOCKS:
        c = (width // 300) * 300 / 3600          # x[...,8] = (b-a)*GRANULARITY/3600, b-a = width/300
        # store: Welford mean of a constant is exactly c, m2 = 0 -> std set to 1;
        # value = (float64(float32(c)) - c) / 1, then cast to float32 for storage
        standardized = float(np.float32(float(np.float32(c)) - c))
        width_values[name] = dict(width_hours=c, buckets=n, standardized_value=standardized)
    zero_width_cols = sum(v['buckets'] for v in width_values.values() if v['standardized_value'] == 0.0)
    const_width_cols = sum(v['buckets'] for v in width_values.values() if v['standardized_value'] != 0.0)
    never_masked_flags = len(NEVER_MASKED_CHANNELS) * buckets
    structural = never_masked_flags + zero_width_cols
    maskable_flags = len(MASKABLE_CHANNELS) * buckets
    z1, z2 = unmoved_b1 // HIDDEN, unmoved_b2 // HIDDEN
    return dict(
        buckets=buckets, channel8=width_values,
        never_masked_flag_columns=never_masked_flags, exact_zero_width_value_columns=zero_width_cols,
        near_constant_width_value_columns=const_width_cols,
        structural_zero_columns=structural, structural_zero_share=structural * HIDDEN / elements,
        constant_input_share_incl_near_constant=(structural + const_width_cols) * HIDDEN / elements,
        maskable_flag_columns=maskable_flags,
        ceiling_no_missingness_columns=structural + maskable_flags,
        ceiling_no_missingness_share=(structural + maskable_flags) * HIDDEN / elements,
        b1_zero_columns_floor=z1, b2_zero_columns_floor=z2,
        b1_maskable_flags_with_missingness=maskable_flags - (z1 - structural),
        b2_maskable_flags_with_missingness_union=maskable_flags - (z2 - structural),
        caveat='assumes every non-structural zero column is a maskable flag; a channel-7 value column '
               'constant over FIT (data-dependent) would raise both counts; per-column counts on the two '
               'recorded FIT batches are UNMEASURED (pending data role)')


def prediction_dispersion_section(path):
    """MANIFEST/DERIVED: cross-origin spread of predicted means, std = sqrt(rms^2 - mean^2) (QA C3)."""
    m = json.load(open(path))
    out = {}
    for b in ('A', 'B'):
        u = m['branches'][b]['updates'][0]
        for s in ('subset_before', 'subset_after', 'monitor_after'):
            mean, rms = u[s]['predicted_mean_by_asset_horizon'], u[s]['predicted_mean_rms_by_asset_horizon']
            out['%s_%s' % (b, s)] = {a: dict(abs_mean=[round(abs(x), 3) for x in mean[a]], rms=[round(x, 3) for x in rms[a]],
                                             std=[round(math.sqrt(max(r * r - x * x, 0.)), 3) for x, r in zip(mean[a], rms[a])])
                                     for a in mean}
    return out


def family_amplitude_section(path):
    """MANIFEST: update-1 rms/lr and max/lr per family, with gradient rms vs eps (QA C2)."""
    m = json.load(open(path))
    out = {}
    for b in ('A', 'B'):
        for f, e in m['branches'][b]['updates'][0]['instrumentation']['families'].items():
            out.setdefault(f, {})[b] = dict(
                update_rms_over_lr=e['update_rms_over_lr'], update_max_abs_over_lr=e['update_max_abs_over_lr'],
                moved_fraction=e['moved_fraction'],
                gradient_rms_post_clip=e['gradient_norm_post_clip'] / math.sqrt(e['elements']),
                gradient_rms_over_eps=e['gradient_norm_post_clip'] / math.sqrt(e['elements']) / EPS,
                gradient_rms_over_eps_moved_set=(e['gradient_norm_post_clip'] / math.sqrt(e['moved_fraction'] * e['elements']) / EPS
                                                 if e['moved_fraction'] else None))
    return out


def rare_event_step_section():
    """DERIVED closed form + SYNTHETIC torch check: first nonzero gradient at step k after k-1 zero steps."""
    out = {}
    for k in (1, 2, 10, 100, 1000, 10000):
        closed = (1 - BETAS[0]) / (1 - BETAS[0] ** k) / math.sqrt((1 - BETAS[1]) / (1 - BETAS[1] ** k))
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.AdamW([p], lr=1.0, weight_decay=0., betas=BETAS, eps=EPS, foreach=False)
        for i in range(k):
            p.grad = torch.tensor([1e-3 if i == k - 1 else 0.])
            before = float(p.detach())
            opt.step()
        out['k=%d' % k] = dict(closed_form=closed, torch=abs(float(p.detach()) - before))
    out['limit'] = (1 - BETAS[0]) / math.sqrt(1 - BETAS[1])
    return out


def resolution_section():
    out = {}
    for b, lr in RATES.items():
        factor = 1 - lr * WD
        out[b] = dict(lr=lr, decay_factor_python=factor, decay_factor_fp32=f32(factor),
                      decay_factor_fp32_is_one=f32(factor) == 1.0,
                      fp32_one_minus_2pow_minus24=f32(factor) == 1 - 2 ** -24,
                      # fp32: Adam step lr is lost (below half-ulp) only if |w| >= threshold
                      fp32_min_abs_w_where_step_below_half_ulp=2.0 ** math.ceil(math.log2(lr * 2 ** 24)),
                      bf16_min_abs_w_where_step_below_half_ulp_hypothetical=2.0 ** math.ceil(math.log2(lr * 2 ** 8)))
    # hypothetical bf16 masters: expected unmoved share at B from the init distributions
    thr = out['B']['bf16_min_abs_w_where_step_below_half_ulp_hypothetical']
    p_res_in = max(0., 1 - thr / LINEAR_DEFAULT_BOUND)
    p_inproj = math.erfc(thr / INPUT_INIT_STD / math.sqrt(2))
    elements = 100629504
    unmoved_bf16 = (HIDDEN * BOTTLENECK * p_res_in + INPUT * HIDDEN * p_inproj + 2 * HIDDEN)
    out['hypothetical_bf16_masters_unmoved_share_B'] = unmoved_bf16 / elements
    out['note'] = ('trainables are FP32 by contract (asset_set_optim.set_parameter_groups) and the '
                   'CPU shadows are fp32 copies; the bf16 line is a counterfactual check only')
    return out


# ------------------------------------------------------------------ SYNTHETIC demonstrations

def adamw(params, lr):
    return torch.optim.AdamW(params, lr=lr, weight_decay=WD, betas=BETAS, eps=EPS, foreach=False)


def synthetic_decay_control(seed=0):
    """SYNTHETIC: zero-gradient LoRA-A-like tensor, decay only. Compare with manifest Q_A u1."""
    g = torch.Generator().manual_seed(seed)
    w0 = (torch.rand(1638400, generator=g) * 2 - 1) * LORA_A_BOUND
    res = {}
    for b, lr in RATES.items():
        p = torch.nn.Parameter(w0.clone())
        p.grad = torch.zeros_like(p)
        adamw([p], lr).step()
        d = (p.detach() - w0).double()
        res[b] = dict(moved_fraction=float((d != 0).double().mean()), update_max_abs=float(d.abs().max()),
                      relative_update=float(d.norm() / w0.double().norm()),
                      update_rms_over_lr=float(d.norm() / math.sqrt(d.numel()) / lr))
    return res


def synthetic_zero_columns(seed=1, rows=512, buckets=220, channels=10, batch=64, missing_rate=0.0015):
    """SYNTHETIC: Linear layer on bucket-major [values, flags] inputs; flags mostly zero.

    Zero input columns give exactly zero weight gradients. Real torch AdamW with the approved
    preset is stepped twice at both rates; moved = exact inequality on the fp32 master, as in
    pair_diagnostic._delta_stats.
    """
    g = torch.Generator().manual_seed(seed)
    d_in = buckets * channels * 2

    def batch_inputs():
        values = torch.randn(batch, buckets, channels, generator=g)
        missing = torch.rand(batch, buckets, channels, generator=g) < missing_rate
        values = values.masked_fill(missing, 0.)
        return torch.cat((values, missing.float()), dim=-1).reshape(batch, d_in)

    xs = [batch_inputs(), batch_inputs()]
    init = torch.randn(rows, d_in, generator=g) * INPUT_INIT_STD
    target = torch.randn(batch, rows, generator=g)
    res = dict(d_in=d_in, rows=rows)
    zero_cols = [int(((x != 0).sum(0) == 0).sum()) for x in xs]
    res['zero_input_columns_per_batch'] = zero_cols
    res['zero_input_columns_both_batches'] = int((((xs[0] != 0).sum(0) + (xs[1] != 0).sum(0)) == 0).sum())
    res['predicted_unmoved_share'] = [zero_cols[0] / d_in, res['zero_input_columns_both_batches'] / d_in]
    for b, lr in RATES.items():
        w = torch.nn.Parameter(init.clone())
        opt = adamw([w], lr)
        moved = []
        for x in xs:
            opt.zero_grad()
            loss = 0.5 * ((torch.nn.functional.gelu(x @ w.T) - target) ** 2).mean()
            loss.backward()
            zero_grad = float((w.grad == 0).double().mean())
            before = w.detach().clone()
            opt.step()
            moved.append(dict(zero_gradient_share=zero_grad,
                              moved_fraction=float(((w.detach() - before) != 0).double().mean())))
        res[b] = moved
    return res


def synthetic_first_step_amplitude():
    """SYNTHETIC: bias-corrected first AdamW step |dw|/lr versus gradient scale (clip coefficient)."""
    out = {}
    w0 = torch.full((4,), 0.001)
    for scale in (1.0, 6.55e-3, 1e-4, 1e-6, 1e-8, 1e-9, 1e-10):
        res = {}
        for b, lr in RATES.items():
            p = torch.nn.Parameter(w0.clone())
            p.grad = torch.tensor([1., -1., 0.5, -2.]) * scale
            adamw([p], lr).step()
            res[b] = [round(v, 6) for v in ((p.detach() - w0) / lr).double().abs().tolist()]
        out['grad_scale_%g' % scale] = res
    out['closed_form'] = '|dw|/lr = |g|/(|g|+eps) on step 1 (m_hat=g, v_hat=g^2), plus the decay term'
    return out


def synthetic_sign_coherence(seed=2, d_in=8800, rows=256, batch=512):
    """SYNTHETIC: preactivation shift from one sign-like step of a Linear layer.

    Two input regimes bound the real case: iid standardized inputs (low cross-sample sign
    agreement) and inputs with a shared per-column component (high agreement, as for strongly
    autocorrelated lagged features). Shift is compared with the init preactivation std.
    """
    g = torch.Generator().manual_seed(seed)
    out = dict(d_in=d_in, batch=batch)
    common = torch.randn(1, d_in, generator=g)
    regimes = dict(iid=torch.randn(batch, d_in, generator=g),
                   shared_component=0.8 * common + 0.6 * torch.randn(batch, d_in, generator=g))
    w = torch.randn(rows, d_in, generator=g) * INPUT_INIT_STD
    for name, x in regimes.items():
        delta = torch.randn(batch, rows, generator=g)          # upstream gradient per sample
        delta = delta + 1.5 * torch.randn(1, rows, generator=g)  # partly shared error direction
        grad = delta.T @ x / batch
        sign_step = torch.sign(grad)                              # first-step Adam direction
        pre_std = float((x @ w.T).std())
        shift = (x @ sign_step.T)                                 # per lr unit
        out[name] = dict(
            init_preactivation_std=pre_std,
            mean_abs_shift_per_unit_lr=float(shift.abs().mean()),
            l1_bound_per_unit_lr=float(x.abs().sum(1).mean()),
            shift_over_init_std={b: float(shift.abs().mean()) * lr / pre_std for b, lr in RATES.items()})
    out['note'] = ('|dpre_i| <= lr*||x||_1 exactly on step 1; an SGD step of the same norm would give '
                   'about lr*||x||_2-scale shifts. Synthetic regimes only; real sign agreement unknown.')
    return out


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MANIFEST
    rows = manifest_section(path)
    unmoved = [rows['encoder_rows'][k]['unmoved_elements'] for k in ('B1', 'B2')]
    report = dict(
        labels=dict(MANIFEST='measured values from the v2 manifest', DERIVED='arithmetic on them / code rules',
                    SYNTHETIC='random tensors; mechanics only; no predictive claim'),
        torch_version=torch.__version__, cuda_visible=torch.cuda.is_available(),
        manifest_path=path,
        MANIFEST_DERIVED=rows,
        DERIVED_structural_columns=structural_columns_section(*unmoved),
        MANIFEST_prediction_dispersion=prediction_dispersion_section(path),
        MANIFEST_family_amplitude=family_amplitude_section(path),
        DERIVED_SYNTHETIC_rare_event_step=rare_event_step_section(),
        DERIVED_resolution=resolution_section(),
        SYNTHETIC_decay_control=synthetic_decay_control(),
        SYNTHETIC_zero_columns=synthetic_zero_columns(),
        SYNTHETIC_first_step_amplitude=synthetic_first_step_amplitude(),
        SYNTHETIC_sign_coherence=synthetic_sign_coherence())
    print(json.dumps(report, indent=1, sort_keys=False))


if __name__ == '__main__':
    main()
