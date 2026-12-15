"""CPU-only R1 replay (mechanics only) of the warm-up + per-tensor update-cap proposal.

Task pair-update-r1-v1 (model role), Task 3. Design: docs/PAIR_UPDATE_ANALYSIS.md rev 3, section 3 (R1),
checks K2-K7; K1 is the data count in scratch/r1_measure_columns.py. K8/K9 (surrogate loss) and K10 (R2)
are NOT run here: this run validates optimizer mechanics only and supports no claim about full-model
sensitivity, prediction spread, forecasting or a stable policy.

Discipline: CPU only (CUDA hidden, refuses if visible); synthetic gradients only (no recorded gradient
exists; none is recreated or inferred from norms); real data enter only as the small measured aggregates in
docs/PAIR_UPDATE_R1_COLUMNS.json (zero/constant column pattern, I3/I4 for the K7 arithmetic). No weights,
checkpoints, stores, .env or network. The only file written outside stdout is a temporary checkpoint in the
directory given by --tmp (deleted at the end).

PRE-REGISTERED SETTINGS (fixed before the first run; never tuned on results)
  base rates           A: encoder group 3e-4, mean 3e-4, variance 1e-4; B = 0.1 x A (IEEE double product)
  AdamW preset         betas (0.9, 0.999), eps 1e-8, weight_decay 1e-4, foreach=False, fp32 masters
  warm-up              lr_k = lr * min(1, k / N_w), N_w = 4 (fixture value chosen only to exercise both
                       phases inside 10 steps; NOT a proposed production value); decay uses lr_k
  per-tensor cap (P1)  Adam displacement u_t (decoupled decay excluded and applied uncapped):
                       ||s_t u_t||_2 <= cap_t,  cap_t = RHO * lr_base,t * sqrt(n_t), RHO = 0.5,
                       s_t = min(1, cap_t / ||u_t||) and s_t = 1 when ||u_t|| = 0. Absolute per tensor (an RMS
                       displacement of at most 0.5 lr_base per element); it uses no parameter norm, so no
                       LayerNorm-dominated norm enters any cap
  elementwise cap (P2) P1 plus a clamp of every Adam displacement element to [-GAMMA lr_k, GAMMA lr_k],
                       GAMMA = 1.0, applied before the per-tensor scale
  moments              m, v and the step count evolve exactly as plain AdamW from the clipped gradient; the
                       cap changes only the parameter displacement (no feedback into the moments)
  negative control     revision-1 family-relative cap ||du_f|| <= TAU ||theta_f||, TAU = 2e-4 (rejected by C7),
                       evaluated as a factor only
  tolerances           intended ||s u|| <= cap (1 + 1e-6); realized fp32 displacement <= cap (1 + 1e-4);
                       first-step closed form rel. err <= 1e-6 (zero-initialized, no decay) and
                       <= 1.5 ulp(w_new) realized with decay; K6 reference
                       |ratio - closed form| <= 1e-3; K7 kappa = 0.1 (placeholder from rev 3)
  seeds                fixture init seed 0; gradient seed 1000 + step; C5 demonstration seeds 11, 12

CHANGES AFTER THE FIRST RUN (disclosed; no cap, warm-up, gamma, tau or kappa value was changed)
  1. T1 realized metric: deviations were first expressed in ulp(w_new), which explodes when w + step nearly
     cancels (w_new ~ 1e-9); now ulp(max(|w_old|, |w_new|)) plus 1e-6 |closed-form step| (metric bug).
  2. T4 adds a rounding-aware realized check, ||realized - intended|| <= ||0.5 ulp(w_new)||_2 + 1e-6 ||intended||;
     the pre-registered realized tolerance cap (1 + 1e-4) is still evaluated and reported as is.
  3. T5 'passed' no longer requires the fixture negative control to throttle >= 10x (it is a demonstration).
  4. Coverage configurations P1_nowarm / P2_nowarm (N_w = 1, same RHO and GAMMA) were added because with the
     pre-registered N_w = 4 the per-tensor cap binds only rarely inside 10 steps; they are labelled post hoc.

Usage (from the worktree root):
    CUDA_VISIBLE_DEVICES= /home/linde/Desktop/crypto-predictor/.venv/bin/python -I scratch/r1_replay.py --tmp DIR
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np  # noqa: E402
import torch  # noqa: E402

if torch.cuda.is_available():
    raise SystemExit('refusing to run: CUDA is visible; this replay is CPU-only')
torch.set_num_threads(4)

WORKTREE = Path(__file__).resolve().parents[1]
COLUMNS = WORKTREE / 'docs/PAIR_UPDATE_R1_COLUMNS.json'
WD, BETAS, EPS = 1e-4, (0.9, 0.999), 1e-8
RATES = {'A': dict(encoder=3e-4, mean=3e-4, variance=1e-4)}
RATES['B'] = {k: float(v * 0.1) for k, v in RATES['A'].items()}
N_W, RHO, GAMMA, TAU, KAPPA = 4, 0.5, 1.0, 2e-4, 0.1
INIT_SEED, GRAD_SEED = 0, 1000
STEPS = 10
# Per-element post-clip gradient rms at update 1 (manifest family norm / sqrt(elements); [M]/[D]).
GRAD_RMS = dict(encoder_moved=0.9971682441709605 / math.sqrt(56168441), identity=0.0007421306218020618 / math.sqrt(10240),
                token_norm=0.0013168 / math.sqrt(10240), Q_B=3.334e-05 / math.sqrt(1638400),
                K_B=2.976e-05 / math.sqrt(409600), mean=0.07519 / math.sqrt(15363), variance=1.0 / math.sqrt(15363),
                Q_A_u2=2.189e-05 / math.sqrt(1638400), K_A_u2=9.598e-06 / math.sqrt(1638400))
TARGET_MEAN_SQ_STEP = 0.967     # rev 3 [H]: moved encoder elements excluding near-constant columns
HID, BOT, RANK, KV = 256, 64, 8, 64
TINY_BUCKETS = np.arange(0, 880, 10)        # 88 buckets, every 10th, block composition preserved


def sha(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()


# ---------------------------------------------------------------- fixture

def tiny_columns(cols):
    """Tiny 1,760-column pattern subsampled from the measured 17,600-column pattern (both batches)."""
    real = np.concatenate([b * 20 + np.arange(20) for b in TINY_BUCKETS])
    flags = cols['flags']

    def as_mask(entry):
        m = np.zeros(17600, dtype=bool)
        if isinstance(entry, dict):
            m[:] = True
            m[entry['complement']] = False
        else:
            m[entry] = True
        return m
    z1, z2 = as_mask(flags['zero_b1']), as_mask(flags['zero_b2'])
    near = as_mask(flags['block_A_width'])
    struct = as_mask(flags['structural'])
    const = float(np.float32(cols['structural_check']['block_A_width_values'][0]))
    return dict(real_columns=real, zero=[z1[real], z2[real]], near=near[real], structural=struct[real],
                near_value=const)


def build_fixture():
    g = torch.Generator().manual_seed(INIT_SEED)
    d_in = len(TINY_BUCKETS) * 20
    t = {}
    t['encoder.input_projection.weight'] = torch.randn(HID, d_in, generator=g) * 1e-3
    t['encoder.input_projection.bias'] = torch.zeros(HID)
    t['encoder.inner_norm.weight'] = torch.ones(HID)
    t['encoder.inner_norm.bias'] = torch.zeros(HID)
    t['encoder.residual_in.weight'] = (torch.rand(BOT, HID, generator=g) * 2 - 1) / math.sqrt(HID)
    t['encoder.residual_in.bias'] = torch.zeros(BOT)
    t['encoder.residual_out.weight'] = torch.randn(HID, BOT, generator=g) * 1e-5
    t['encoder.residual_out.bias'] = torch.zeros(HID)
    t['encoder.final_norm.weight'] = torch.ones(HID)
    t['encoder.final_norm.bias'] = torch.zeros(HID)
    t['identity.weight'] = torch.randn(2, HID, generator=g)
    t['token_norm.weight'] = torch.ones(HID)
    t['token_norm.bias'] = torch.zeros(HID)
    t['Q_A'] = (torch.rand(RANK, HID, generator=g) * 2 - 1) / math.sqrt(HID)   # kaiming-uniform-like, nonzero
    t['Q_B'] = torch.zeros(HID, RANK)                                         # zero-initialized LoRA B
    t['K_A'] = (torch.rand(RANK, HID, generator=g) * 2 - 1) / math.sqrt(HID)
    t['K_B'] = torch.zeros(KV, RANK)
    t['mean.weight'] = torch.randn(3, HID, generator=g) / math.sqrt(HID)
    t['mean.bias'] = torch.zeros(3)
    t['variance.weight'] = torch.randn(3, HID, generator=g) / math.sqrt(HID)
    t['variance.bias'] = torch.zeros(3)
    t['test.zero_init_zero_grad'] = torch.zeros(64)        # zero-initialized tensor that never gets a gradient
    t['test.nonzero_zero_grad'] = torch.randn(64, generator=g) * 1e-3   # nonzero tensor that never gets one
    return {k: v.float().contiguous() for k, v in t.items()}


def group_of(name):
    return 'mean' if name.startswith('mean') else 'variance' if name.startswith('variance') else 'encoder'


def calibrate_lognormal(rms, target, n=400000, seed=7):
    """log-sd s with E[g^2] = rms^2 and E[(|g|/(|g|+eps))^2] = target (fixed calibration sample)."""
    z = torch.randn(n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)

    def f(s):
        mag = torch.exp(math.log(rms) - s * s + s * z)
        return float(((mag / (mag + EPS)) ** 2).mean())
    lo, hi = 0.01, 8.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > target else (lo, mid)
    s = 0.5 * (lo + hi)
    return s, f(s)


def make_gradients(params, pattern, step, log_sd):
    """Synthetic clipped gradients for one step (deterministic per step). Exact zeros on zero columns."""
    g = torch.Generator().manual_seed(GRAD_SEED + step)
    zero = torch.as_tensor(pattern['zero'][0 if step % 2 == 1 else 1])        # b1, b2, b1, ...
    near = torch.as_tensor(pattern['near'])
    out = {}
    r = GRAD_RMS['encoder_moved']
    gb = torch.randn(HID, generator=g, dtype=torch.float64) * r
    w = params['encoder.input_projection.weight']
    sign = torch.where(torch.rand(w.shape, generator=g) < 0.5, -1.0, 1.0).double()
    mag = torch.exp(math.log(r) - log_sd ** 2 + log_sd * torch.randn(w.shape, generator=g, dtype=torch.float64))
    G = sign * mag
    G[:, near] = pattern['near_value'] * gb[:, None]           # constant input c: G_ij = c * g_bias_i
    G[:, zero] = 0.0                                           # identically zero input column: exact zero
    out['encoder.input_projection.weight'] = G.float()
    out['encoder.input_projection.bias'] = gb.float()
    for name, p in params.items():
        if name in out:
            continue
        if name.startswith('encoder.'):
            sd = r
        elif name.startswith('identity'):
            sd = GRAD_RMS['identity']
        elif name.startswith('token_norm'):
            sd = GRAD_RMS['token_norm']
        elif name in ('Q_A', 'K_A'):
            sd = 0.0 if step == 1 else GRAD_RMS[name + '_u2']    # zero at step 1 (B factors are zero)
        elif name in ('Q_B', 'K_B'):
            sd = GRAD_RMS[name]
        elif name.startswith('mean'):
            sd = GRAD_RMS['mean']
        elif name.startswith('variance'):
            sd = GRAD_RMS['variance']
        else:
            sd = 0.0                                             # test.* tensors never get a gradient
        out[name] = (torch.randn(p.shape, generator=g) * sd).float() if sd else torch.zeros_like(p)
    return out


# ---------------------------------------------------------------- C-opt reference wrapper

class CappedAdamW:
    """AdamW (torch 2.6 _single_tensor_adamw order, fp32) plus warm-up and optional caps.

    Cap-inactive path (s == 1, no clamp) issues exactly the torch ops, so it is bitwise plain AdamW.
    """

    def __init__(self, params, rates, *, warmup=1, rho=math.inf, gamma=math.inf):
        self.params = params
        self.lr = {n: rates[group_of(n)] for n in params}
        self.config = dict(rates=dict(rates), warmup=warmup, rho=rho if math.isfinite(rho) else 'inf',
                           gamma=gamma if math.isfinite(gamma) else 'inf', weight_decay=WD, betas=list(BETAS), eps=EPS,
                           caps={n: (rho * self.lr[n] * math.sqrt(p.numel()) if math.isfinite(rho) else 'inf')
                                 for n, p in params.items()},
                           moments='plain AdamW from the clipped gradient; caps change displacement only')
        self.config_sha256 = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()
        self.warmup, self.rho, self.gamma = warmup, rho, gamma
        self.k = 0
        self.state = {n: dict(step=torch.tensor(0.0), exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
                      for n, p in params.items()}
        self.log = []

    def factor(self, k):
        return min(1.0, k / self.warmup)

    def step(self, grads):
        self.k += 1
        f = self.factor(self.k)
        b1, b2 = BETAS
        entry = dict(k=self.k, factor=f, tensors={})
        for n, p in self.params.items():
            st, g = self.state[n], grads[n]
            lr_k = self.lr[n] * f
            st['step'] += 1
            before = p.clone()
            p.mul_(1 - lr_k * WD)
            decayed = p.clone()
            st['exp_avg'].lerp_(g, 1 - b1)
            st['exp_avg_sq'].mul_(b2).addcmul_(g, g, value=1 - b2)
            step = st['step'].item()
            step_size = lr_k / (1 - b1 ** step)
            denom = (st['exp_avg_sq'].sqrt() / ((1 - b2 ** step) ** 0.5)).add_(EPS)
            u = torch.addcdiv(torch.zeros_like(p), st['exp_avg'], denom, value=-step_size)   # fp32 displacement
            u_norm = float(u.double().norm())
            clamped = 0
            if math.isfinite(self.gamma):
                bound = self.gamma * lr_k
                clamped = int((u.abs() > bound).sum())
                u_c = u.clamp(-bound, bound)
            else:
                u_c = u
            uc_norm = float(u_c.double().norm())
            cap = self.rho * self.lr[n] * math.sqrt(p.numel()) if math.isfinite(self.rho) else math.inf
            s = 1.0 if (uc_norm == 0.0 or uc_norm <= cap) else cap / uc_norm
            if s == 1.0 and clamped == 0:
                p.addcdiv_(st['exp_avg'], denom, value=-step_size)          # exactly the torch op
                applied = u
            else:
                applied = u_c * s if s != 1.0 else u_c
                p.add_(applied)
            realized_vec = p.double() - decayed.double()
            realized = realized_vec.norm().item()
            half_ulp = 0.5 * torch.from_numpy(np.spacing(np.abs(p.numpy()))).double()
            rounding_gap = float((realized_vec - applied.double()).norm())
            rounding_bound = float(half_ulp.norm()) + 1e-6 * float(applied.double().norm())
            entry['tensors'][n] = dict(
                lr_k=lr_k, cap=cap if math.isfinite(cap) else None, unconstrained_norm=u_norm,
                after_clamp_norm=uc_norm, scale=s, clamped_elements=clamped,
                intended_applied_norm=float(applied.double().norm()), realized_adam_norm=realized,
                realized_total_norm=float((p.double() - before.double()).norm()),
                rounding_gap=rounding_gap, rounding_bound=rounding_bound,
                active=bool(s < 1.0 or clamped > 0),
                finite=bool(torch.isfinite(p).all() and math.isfinite(s)))
        self.log.append(entry)
        return entry

    def state_dict(self):
        return dict(config=copy.deepcopy(self.config), config_sha256=self.config_sha256, k=self.k,
                    state={n: {key: v.clone() for key, v in st.items()} for n, st in self.state.items()},
                    log=copy.deepcopy(self.log))

    def load_state_dict(self, sd):
        if sd['config_sha256'] != self.config_sha256 or sd['config'] != self.config:
            raise ValueError('cap/warm-up configuration differs from the checkpoint')
        if set(sd['state']) != set(self.state):
            raise ValueError('tensor set differs from the checkpoint')
        self.k = sd['k']
        self.state = {n: {key: v.clone() for key, v in st.items()} for n, st in sd['state'].items()}
        self.log = copy.deepcopy(sd['log'])


def torch_adamw(params, rates):
    groups = {}
    for n, p in params.items():
        groups.setdefault(group_of(n), []).append(p)
    return torch.optim.AdamW([dict(params=v, lr=rates[k], name=k) for k, v in groups.items()],
                             betas=BETAS, eps=EPS, weight_decay=WD, foreach=False)


def clone(params):
    return {k: v.clone() for k, v in params.items()}


def bitwise(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def run_torch(params, rates, grads, warmup=1):
    """Plain torch.optim.AdamW, group lr set to lr*min(1,k/N_w) before each step; returns per-step snapshots."""
    leaves = {n: torch.nn.Parameter(p.clone()) for n, p in params.items()}
    opt = torch_adamw(leaves, rates)
    snaps = []
    for k, g in enumerate(grads, 1):
        for grp in opt.param_groups:
            grp['lr'] = rates[grp['name']] * min(1.0, k / warmup)
        for n, p in leaves.items():
            p.grad = g[n].clone()
        opt.step()
        snaps.append(dict(params={n: p.detach().clone() for n, p in leaves.items()},
                          state={n: {key: v.clone() for key, v in opt.state[p].items()} for n, p in leaves.items()}))
    return snaps


def run_wrapper(params, rates, grads, **kw):
    p = clone(params)
    opt = CappedAdamW(p, rates, **kw)
    snaps = []
    for g in grads:
        opt.step(g)
        snaps.append(dict(params=clone(p), state={n: {key: v.clone() for key, v in st.items()}
                                                  for n, st in opt.state.items()}))
    return opt, snaps


def states_equal(a, b):
    return all(torch.equal(a[n][key], b[n][key]) for n in a for key in ('step', 'exp_avg', 'exp_avg_sq'))


# ---------------------------------------------------------------- checks

def t1_first_step(params, grads):
    """First-step arithmetic: closed form -lr g/(|g|+eps) on zero-initialized copies without decay."""
    out = {}
    for rate in ('A', 'B'):
        worst = 0.0
        for n, p in params.items():
            g = grads[0][n]
            if not g.abs().sum():
                continue
            lr = RATES[rate][group_of(n)]
            q = torch.nn.Parameter(torch.zeros_like(p))
            q.grad = g.clone()
            torch.optim.AdamW([q], lr=lr, betas=BETAS, eps=EPS, weight_decay=0.0, foreach=False).step()
            gd = g.double()
            closed = -lr * gd / (gd.abs() + EPS)
            err = ((q.detach().double() - closed).abs() / closed.abs().clamp_min(1e-300))[gd != 0]
            worst = max(worst, float(err.max()))
        out[rate] = dict(max_relative_error_vs_closed_form=worst, passed=worst <= 1e-6)
    # realized first step on the nonzero fixture (decay included): two fp32 roundings (mul_, addcdiv_), each
    # <= 0.5 ulp of its result, and ulp(w') <= 2 ulp(w_new) at a binade crossing -> bound 1.5 ulp(w_new)
    snaps = run_torch(params, RATES['A'], grads[:1])
    worst_ulp = 0.0
    for n, p in params.items():
        lr = RATES['A'][group_of(n)]
        g = grads[0][n].double()
        expect = p.double() * (1 - float(np.float32(1 - lr * WD))) * -1 + (-lr * g / (g.abs() + EPS))
        new = snaps[0]['params'][n]
        big = torch.maximum(p.abs(), new.abs())
        ulp = torch.from_numpy(np.spacing(big.numpy())).double()
        closed = (-lr * g / (g.abs() + EPS)).abs()
        dev = (((new.double() - p.double()) - expect).abs() - 1e-6 * closed).clamp_min(0) / ulp
        worst_ulp = max(worst_ulp, float(dev.max()))
    out['A_realized_with_decay_max_deviation_ulps_of_max_abs_w'] = worst_ulp
    out['A_realized_passed'] = worst_ulp <= 1.5 + 1e-6
    return out


def t2_decay(params, grads, pattern):
    """K2: zero-gradient elements move at A (one ulp of decay) and stay bit-identical at B."""
    out = {}
    z1 = torch.as_tensor(pattern['zero'][0])
    for rate in ('A', 'B'):
        lr = RATES[rate]['encoder']
        snaps = run_torch(params, RATES[rate], grads[:1])
        new = snaps[0]['params']
        res = {}
        for name, sel in (('Q_A', None), ('K_A', None), ('test.nonzero_zero_grad', None),
                          ('encoder.input_projection.weight', z1), ('test.zero_init_zero_grad', None),
                          ('Q_B', None), ('K_B', None)):
            a, b = params[name], new[name]
            if sel is not None:
                a, b = a[:, sel], b[:, sel]
            moved = (a != b)
            res[name + ('[zero columns b1]' if sel is not None else '')] = dict(
                elements=int(a.numel()), nonzero_init=int((a != 0).sum()), moved=int(moved.sum()),
                moved_fraction=float(moved.double().mean()), max_abs_change=float((b.double() - a.double()).abs().max()),
                stays_zero=bool(torch.equal(b[a == 0], a[a == 0])) if bool((a == 0).any()) else None)
        out[rate] = dict(lr=lr, decay_factor_fp32=float(np.float32(1 - lr * WD)),
                         decay_factor_is_one=float(np.float32(1 - lr * WD)) == 1.0, tensors=res)
    A, B = out['A']['tensors'], out['B']['tensors']
    zg = ('Q_A', 'K_A', 'test.nonzero_zero_grad', 'encoder.input_projection.weight[zero columns b1]')
    out['passed'] = bool(all(A[k]['moved_fraction'] == 1.0 for k in zg) and all(B[k]['moved'] == 0 for k in zg)
                         and A['test.zero_init_zero_grad']['moved'] == 0 and B['test.zero_init_zero_grad']['moved'] == 0
                         and A['Q_B']['moved_fraction'] == 1.0 and B['Q_B']['moved_fraction'] == 1.0)
    out['boundary'] = {('%.3g' % lr): float(np.float32(1 - lr * WD)) == 1.0 for lr in (2.9e-4, 2.98e-4, 3e-4, 3e-5)}
    return out


def t2b_c5_ratio(near_value):
    """SYNTHETIC C5 mechanics at real shape [5120 x 288]: G_ij = c g_bias_i. Counts B-unmoved vs A-unmoved.

    [D] If steps are ulp-scale with a locally smooth density, B-unmoved needs |step_A| < 5 ulp (window 10)
    and A-unmoved needs step_A in (0.5, 1.5) ulp against the decay (window 1): ratio about 10. The g_bias
    scales below are ASSUMED (no recorded gradient exists); only the ratio is examined.
    """
    out = {}
    for seed, sd in ((11, 1e-4), (12, 3e-4)):
        g = torch.Generator().manual_seed(seed)
        w0 = torch.randn(5120, 288, generator=g) * 1e-3
        gb = torch.randn(5120, 1, generator=g, dtype=torch.float64) * sd
        G = (near_value * gb).expand(5120, 288).float().contiguous()
        unmoved = {}
        for rate in ('A', 'B'):
            p = torch.nn.Parameter(w0.clone())
            p.grad = G.clone()
            torch.optim.AdamW([p], lr=RATES[rate]['encoder'], betas=BETAS, eps=EPS, weight_decay=WD,
                              foreach=False).step()
            unmoved[rate] = int((p.detach() == w0).sum())
        out['g_bias_sd_%g' % sd] = dict(elements=5120 * 288, unmoved_B=unmoved['B'], unmoved_A=unmoved['A'],
                                        ratio_B_over_A=unmoved['B'] / unmoved['A'] if unmoved['A'] else None,
                                        unmoved_B_fraction=unmoved['B'] / (5120 * 288))
    return out


def t3_warmup(params, grads):
    """K3: realized factor = min(1, k/N_w) exactly; wrapper bitwise equal to torch AdamW with lr set per step."""
    opt, w = run_wrapper(params, RATES['A'], grads, warmup=N_W)
    ref = run_torch(params, RATES['A'], grads, warmup=N_W)
    factors_ok = all(e['factor'] == min(1.0, e['k'] / N_W) and
                     all(t['lr_k'] == opt.lr[n] * min(1.0, e['k'] / N_W) for n, t in e['tensors'].items())
                     for e in opt.log)
    eq = [bitwise(a['params'], b['params']) and states_equal(a['state'], b['state']) for a, b in zip(w, ref)]
    return dict(N_w=N_W, factors=[e['factor'] for e in opt.log], factors_exact=factors_ok,
                bitwise_equal_to_torch_each_step=eq, passed=factors_ok and all(eq))


def t8_inactive(params, grads):
    """Cap-inactive equivalence: rho = gamma = inf, N_w = 1 -> bitwise plain torch AdamW (params and state)."""
    out = {}
    for rate in ('A', 'B'):
        opt, w = run_wrapper(params, RATES[rate], grads)
        ref = run_torch(params, RATES[rate], grads)
        eq = [bitwise(a['params'], b['params']) and states_equal(a['state'], b['state']) for a, b in zip(w, ref)]
        out[rate] = dict(bitwise_equal_each_step=eq, any_active=any(t['active'] for e in opt.log
                                                                    for t in e['tensors'].values()))
    out['passed'] = all(all(v['bitwise_equal_each_step']) and not v['any_active'] for v in out.values())
    return out


def t4_caps(params, grads, rate):
    """K4/K5/K6-adjacent: P1 and P2 against plain AdamW with identical init, gradients and fresh state."""
    ref = run_torch(params, RATES[rate], grads, warmup=N_W)
    res = {}
    refs = {N_W: ref, 1: run_torch(params, RATES[rate], grads, warmup=1)}
    for label, kw in (('P1_per_tensor', dict(warmup=N_W, rho=RHO)),
                      ('P2_per_tensor_plus_elementwise', dict(warmup=N_W, rho=RHO, gamma=GAMMA)),
                      ('P1_nowarm_posthoc_coverage', dict(warmup=1, rho=RHO)),
                      ('P2_nowarm_posthoc_coverage', dict(warmup=1, rho=RHO, gamma=GAMMA))):
        ref = refs[kw['warmup']]
        opt, w = run_wrapper(params, RATES[rate], grads, **kw)
        rounding_ok, worst_gap = True, 0.0
        activations = 0
        intended_ok = realized_ok = True
        worst_int = worst_real = 0.0
        never_capped = {n: True for n in params}
        uncapped_bitwise = True
        moments_bitwise = True
        table = {}
        for k, (e, snap, r) in enumerate(zip(opt.log, w, ref), 1):
            moments_bitwise &= states_equal(snap['state'], r['state'])
            for n, t in e['tensors'].items():
                if t['cap'] is not None and t['cap'] > 0:
                    worst_int = max(worst_int, t['intended_applied_norm'] / t['cap'])
                    worst_real = max(worst_real, t['realized_adam_norm'] / t['cap'])
                    intended_ok &= t['intended_applied_norm'] <= t['cap'] * (1 + 1e-6)
                    realized_ok &= t['realized_adam_norm'] <= t['cap'] * (1 + 1e-4)
                rounding_ok &= t['rounding_gap'] <= t['rounding_bound']
                worst_gap = max(worst_gap, t['rounding_gap'] / t['rounding_bound'] if t['rounding_bound'] else 0.0)
                activations += int(t['active'])
                if t['active']:
                    never_capped[n] = False
                if never_capped[n]:
                    uncapped_bitwise &= torch.equal(snap['params'][n], r['params'][n])
                if k in (1, 2, 5, 10):
                    table.setdefault(n, {})['k%d' % k] = dict(
                        lr_k=t['lr_k'], cap=t['cap'], unconstrained=t['unconstrained_norm'],
                        unconstrained_over_cap=(t['unconstrained_norm'] / t['cap']) if t['cap'] else None,
                        applied=t['intended_applied_norm'], realized=t['realized_adam_norm'], scale=t['scale'],
                        clamped=t['clamped_elements'], active=t['active'])
        finite = all(t['finite'] for e in opt.log for t in e['tensors'].values())
        res[label] = dict(intended_within_cap=intended_ok, realized_within_cap_preregistered=realized_ok,
                          realized_rounding_aware_ok=rounding_ok, max_rounding_gap_over_bound=worst_gap,
                          tensor_step_activations=activations, tensor_steps=len(params) * len(grads),
                          max_intended_over_cap=worst_int, max_realized_over_cap=worst_real,
                          never_capped_tensors=[n for n, v in never_capped.items() if v],
                          never_capped_bitwise_equal_to_plain=uncapped_bitwise,
                          moments_bitwise_equal_to_plain_every_step=moments_bitwise, all_finite=finite,
                          per_tensor=table,
                          passed_preregistered=intended_ok and realized_ok and uncapped_bitwise and moments_bitwise and finite,
                          passed_rounding_aware=intended_ok and rounding_ok and uncapped_bitwise and moments_bitwise and finite)
    return res


def t5_throttling(params, grads, caps_result):
    """K5: per-tensor factors; negative control = revision-1 family-relative cap (C7)."""
    out = {}
    p1 = caps_result['P1_per_tensor']['per_tensor']
    factors = {n: v['k1']['scale'] for n, v in p1.items()}
    out['P1_step1_scale_by_tensor'] = factors
    out['P1_family_aggregation_used'] = False
    # rev-1 control on the fixture: encoder family, ||du_f|| <= TAU ||theta_f||, step 1 at A
    enc = [n for n in params if n.startswith('encoder.')]
    theta = math.sqrt(sum(float(params[n].double().pow(2).sum()) for n in enc))
    du = math.sqrt(sum(p1[n]['k1']['unconstrained'] ** 2 for n in enc))
    lnshare = sum(float(params[n].double().pow(2).sum()) for n in enc if 'norm' in n) / theta ** 2
    out['rev1_family_control_fixture'] = dict(theta_norm=theta, layernorm_share_of_theta_sq=lnshare,
                                              unconstrained_family_norm_step1=du,
                                              absolute_cap=TAU * theta, factor=min(1.0, TAU * theta / du))
    # same control at real shapes from manifest numbers ([M]/[D] arithmetic, rate A update 1)
    out['rev1_family_control_real_A_u1'] = dict(theta_norm=103.30343845672911, absolute_cap=TAU * 103.30343845672911,
                                                measured_update_norm=2.1819724651878025,
                                                factor=TAU * 103.30343845672911 / 2.1819724651878025)
    worst = min(factors.values())
    out['P1_min_step1_scale'] = worst
    out['passed'] = bool(not out['P1_family_aggregation_used'] and worst >= 0.1)
    out['negative_control_real_shape_would_fail_K5'] = out['rev1_family_control_real_A_u1']['factor'] < 0.1
    out['note'] = ('K5 asks that no tensor is throttled >= 10x harder than its own per-tensor setting; P1 uses only '
                   'per-tensor absolute caps, so the realized factor IS the per-tensor setting (step-1 scales listed). '
                   'The family-relative control shows the C7 failure mode the check must detect (factor < 0.1).')
    return out


def t6_rare_event():
    """K6: a column whose first nonzero gradient arrives at step k (after k-1 zero steps)."""
    closed = {k: (1 - BETAS[0]) / (1 - BETAS[0] ** k) / math.sqrt((1 - BETAS[1]) / (1 - BETAS[1] ** k))
              for k in (2, 10, 100, 1000)}
    expected_rev3 = {2: 0.744, 10: 0.484, 100: 0.976, 1000: 2.51}
    out = {}
    lr = RATES['A']['encoder']
    for k in closed:
        res = {}
        for label, kw in (('plain', {}), ('P1', dict(warmup=N_W, rho=RHO)), ('P2', dict(warmup=N_W, rho=RHO, gamma=GAMMA))):
            # isolated rare column: its own tensor [256,1]; embedded: column 0 of a [256,64] tensor whose
            # other 63 columns get a dense gradient every step
            for shape in ('isolated', 'embedded'):
                cols = 1 if shape == 'isolated' else 64
                p = {'x': torch.zeros(256, cols)}
                opt = CappedAdamW(p, dict(encoder=lr, mean=lr, variance=lr), **kw)
                gen = torch.Generator().manual_seed(5)
                for i in range(1, k + 1):
                    gr = torch.zeros(256, cols)
                    if cols > 1:
                        gr[:, 1:] = torch.randn(256, cols - 1, generator=gen) * 1e-3
                    if i == k:
                        gr[:, 0] = 1e-3
                    before = p['x'][:, 0].clone()
                    e = opt.step({'x': gr})
                step_col = float((p['x'][:, 0].double() - before.double() * float(np.float32(1 - lr * WD))).abs().max())
                t = e['tensors']['x']
                res['%s_%s' % (label, shape)] = dict(step_over_lr=step_col / lr, tensor_scale=t['scale'],
                                                     tensor_applied=t['intended_applied_norm'], tensor_cap=t['cap'])
        res['closed_form'] = closed[k]
        res['plain_reference_matches_rev3'] = abs(res['plain_isolated']['step_over_lr'] - expected_rev3[k]) <= 1e-3 + 5e-3 * (k == 1000)
        res['plain_reference_matches_closed_form'] = abs(res['plain_isolated']['step_over_lr'] - closed[k]) <= 1e-3
        out['k=%d' % k] = res
    ok = all(v['plain_reference_matches_closed_form'] for v in out.values())
    ok_cap = all(v['P1_isolated']['tensor_applied'] <= v['P1_isolated']['tensor_cap'] * (1 + 1e-6) and
                 v['P2_embedded']['step_over_lr'] <= GAMMA * (1 + 1e-6) for v in out.values())
    out['passed_reference'] = ok
    out['passed_bounded_isolated_P1_and_embedded_P2'] = ok_cap
    out['P1_embedded_unbounded_elementwise'] = {k: v['P1_embedded']['step_over_lr'] for k, v in out.items()
                                                 if k.startswith('k=')}
    return out


def t7_functional_bound(cols):
    """K7 arithmetic at real shape from measured I3/I4: |dpre_i| <= lr_eff * max_b ||x_b||_1 <= kappa sigma_pre."""
    lr = RATES['A']['encoder']
    out = {}
    for b in ('b1', 'b2'):
        s = cols['input_scale'][b]
        l1max, l2max, sigma = s['l1']['max'], s['l2']['max'], s['sigma_pre_init_estimate']
        cap_p1 = RHO * lr * math.sqrt(17600 * 5120)
        out[b] = dict(max_l1=l1max, max_l2=l2max, sigma_pre=sigma,
                      bound_no_warmup_elementwise=lr * l1max, bound_over_sigma=lr * l1max / sigma,
                      P1_per_tensor_cap_bound=cap_p1 * l2max, P1_bound_over_sigma=cap_p1 * l2max / sigma,
                      min_N_w_for_kappa=math.ceil(lr * l1max / (KAPPA * sigma)),
                      passed_at_N_w_fixture=lr / N_W * l1max <= KAPPA * sigma)
    out['note'] = ('first step |dW_ij| <= lr_eff (|g|/(|g|+eps) < 1, also under P2 gamma = 1) gives |dpre_i| <= '
                   'lr_eff ||x||_1; a per-tensor L2 cap only gives ||dW_i||_2 ||x||_2 <= cap ||x||_2, which is not '
                   'a useful functional bound at real shape. min_N_w is arithmetic for the placeholder kappa, not '
                   'a recommended value.')
    return out


def t9_resume(params, grads, tmp, kw=None):
    """Checkpoint after step 3 (inside warm-up), resume in a fresh wrapper, compare with the continuous run."""
    kw = dict(warmup=N_W, rho=RHO, gamma=GAMMA) if kw is None else kw
    cont_opt, cont = run_wrapper(params, RATES['A'], grads, **kw)
    p = clone(params)
    opt = CappedAdamW(p, RATES['A'], **kw)
    for g in grads[:3]:
        opt.step(g)
    path = Path(tmp) / 'r1_resume_checkpoint.pt'
    torch.save(dict(params=p, optimizer=opt.state_dict()), path)
    ck = torch.load(path, weights_only=True)
    ck_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    path.unlink()
    p2 = {k: v.clone() for k, v in ck['params'].items()}
    opt2 = CappedAdamW(p2, RATES['A'], **kw)
    opt2.load_state_dict(ck['optimizer'])
    eq = []
    for k, g in enumerate(grads[3:], 4):
        opt2.step(g)
        eq.append(bitwise(p2, cont[k - 1]['params']) and states_equal(opt2.state, cont[k - 1]['state']))
    logs_equal = json.dumps(opt2.log, sort_keys=True) == json.dumps(cont_opt.log, sort_keys=True)
    mismatch_refused = False
    try:
        CappedAdamW(clone(params), RATES['A'], **dict(kw, rho=RHO * 2)).load_state_dict(ck['optimizer'])
    except ValueError:
        mismatch_refused = True
    active_after_resume = sum(int(t['active']) for e in opt2.log[3:] for t in e['tensors'].values())
    return dict(config=dict(kw), checkpoint_after_step=3, checkpoint_sha256=ck_sha, k_restored=ck['optimizer']['k'],
                cap_activations_after_resume=active_after_resume,
                introduced_state=['k (warm-up counter)', 'config incl. caps/N_w/rho/gamma + sha256', 'per-tensor step, '
                                  'exp_avg, exp_avg_sq', 'cap activation log'],
                bitwise_equal_steps_4_to_10=eq, logs_equal=logs_equal, mismatched_config_refused=mismatch_refused,
                passed=all(eq) and logs_equal and mismatch_refused)


def t7b_zero_norms(caps_result):
    """Zero-norm denominators: zero-gradient tensors (||u|| = 0) and zero-initialized tensors (||theta|| = 0)."""
    rows = {}
    for label in ('P1_per_tensor', 'P2_per_tensor_plus_elementwise'):
        tab = caps_result[label]['per_tensor']
        rows[label] = {n: tab[n]['k1'] for n in ('Q_A', 'K_A', 'Q_B', 'K_B', 'test.zero_init_zero_grad',
                                                  'test.nonzero_zero_grad')}
    ok = all(v['scale'] == 1.0 for lab in rows.values() for n, v in lab.items() if v['unconstrained'] == 0.0)
    return dict(step1=rows, zero_update_gives_scale_one=ok,
                all_finite=all(caps_result[l]['all_finite'] for l in caps_result), passed=ok and all(
                    caps_result[l]['all_finite'] for l in caps_result))


def eps_regime(params, grads, pattern, log_sd, achieved):
    """Informational: step-1 rms/lr at rate B for the synthetic gradients vs the recorded statistics."""
    snaps = run_torch(params, RATES['B'], grads[:1])
    lr = RATES['B']['encoder']
    out = {}
    w0, w1 = params['encoder.input_projection.weight'], snaps[0]['params']['encoder.input_projection.weight']
    d = (w1.double() - w0.double()) / lr
    moved = d != 0
    out['input_projection_moved_fraction'] = float(moved.double().mean())
    out['input_projection_mean_sq_step_over_lr_moved'] = float((d[moved] ** 2).mean())
    nonnear = moved & ~torch.as_tensor(pattern['near'])[None, :].expand_as(moved)
    out['mean_sq_excluding_near_constant'] = float((d[nonnear] ** 2).mean())
    out['recorded'] = dict(mean_sq_moved=0.942, mean_sq_excluding_near_constant_H=0.967)
    for n in ('Q_B', 'K_B'):
        dd = (snaps[0]['params'][n].double() - params[n].double()) / lr
        out[n + '_rms_over_lr'] = float(dd.pow(2).mean().sqrt())
    out['recorded'].update(Q_B_rms_over_lr=0.5066, K_B_rms_over_lr=0.6226)
    out['lognormal_log_sd'] = log_sd
    out['calibration_achieved_mean_sq'] = achieved
    out['tiny_zero_columns'] = dict(b1=int(pattern['zero'][0].sum()), b2=int(pattern['zero'][1].sum()),
                                    near_constant=int(pattern['near'].sum()), structural=int(pattern['structural'].sum()),
                                    total=int(len(pattern['near'])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmp', required=True, help='directory for the temporary resume checkpoint (deleted)')
    args = ap.parse_args()
    t0 = time.time()
    cols_bytes = COLUMNS.read_bytes()
    cols = json.loads(cols_bytes)
    pattern = tiny_columns(cols)
    params = build_fixture()
    log_sd, achieved = calibrate_lognormal(GRAD_RMS['encoder_moved'], TARGET_MEAN_SQ_STEP)
    grads = [make_gradients(params, pattern, k, log_sd) for k in range(1, STEPS + 1)]
    caps_A = t4_caps(params, grads, 'A')
    caps_B = t4_caps(params, grads, 'B')
    report = dict(
        schema='pair_update_r1_replay_v1', task='pair-update-r1-v1',
        labels=dict(S='synthetic gradients / fixture; mechanics only', D='derived arithmetic',
                    M='measured aggregates from docs/PAIR_UPDATE_R1_COLUMNS.json'),
        produced_by=dict(script='scratch/r1_replay.py', script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         columns_json_sha256=hashlib.sha256(cols_bytes).hexdigest(), torch=torch.__version__,
                         numpy=np.__version__, cuda_visible=torch.cuda.is_available()),
        preregistered=dict(N_w=N_W, rho=RHO, gamma=GAMMA, tau_negative_control=TAU, kappa=KAPPA, steps=STEPS,
                           init_seed=INIT_SEED, grad_seed_base=GRAD_SEED, rates=RATES,
                           target_mean_sq_step=TARGET_MEAN_SQ_STEP, grad_rms=GRAD_RMS),
        fixture=dict(tensors={n: list(p.shape) for n, p in params.items()},
                     elements=sum(p.numel() for p in params.values()),
                     init_sha256=hashlib.sha256(b''.join(sha(p).encode() for p in params.values())).hexdigest(),
                     grads_sha256=[hashlib.sha256(b''.join(sha(g[n]).encode() for n in params)).hexdigest()
                                   for g in grads]),
        eps_regime_S=eps_regime(params, grads, pattern, log_sd, achieved),
        T1_first_step=t1_first_step(params, grads),
        T2_K2_decay=t2_decay(params, grads, pattern),
        T2b_C5_ratio_S=t2b_c5_ratio(pattern['near_value']),
        T3_K3_warmup=t3_warmup(params, grads),
        T4_K4_caps=dict(A=caps_A, B=caps_B),
        T5_K5_throttling=t5_throttling(params, grads, caps_A),
        T6_K6_rare_event=t6_rare_event(),
        T7_K7_functional_bound=t7_functional_bound(cols),
        T7b_zero_norms=t7b_zero_norms(caps_A),
        T8_inactive_equivalence=t8_inactive(params, grads),
        T9_resume=t9_resume(params, grads, args.tmp),
        T9b_resume_nowarm_posthoc_coverage=t9_resume(params, grads, args.tmp, dict(warmup=1, rho=RHO, gamma=GAMMA)),
        not_run=dict(K8_K9='surrogate loss checks: outside the mechanics-only scope of this task',
                     K10='needs recorded gradients (R2); none exist and none are recreated'))
    report['seconds'] = round(time.time() - t0, 1)
    print(json.dumps(report, indent=1, default=float))


if __name__ == '__main__':
    main()
