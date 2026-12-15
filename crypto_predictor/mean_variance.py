"""Accuracy-first mean and detached heteroscedastic uncertainty objectives."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def variance_from_rho(rho, floor=1e-4):
    if not math.isfinite(floor) or floor <= 0:
        raise ValueError('variance floor must be finite and positive')
    return F.softplus(rho.float()) + floor


class MeanVarianceHead(nn.Module):
    def __init__(self, hidden, n_horizons=3, initial_variance=1., variance_floor=1e-4):
        super().__init__()
        self.variance_floor = variance_floor
        self.mean_head = nn.Linear(hidden, n_horizons)
        self.variance_head = nn.Linear(hidden, n_horizons)
        variance = torch.as_tensor(initial_variance, dtype=torch.float32).expand(n_horizons)
        variance_from_rho(torch.zeros(1), variance_floor)
        if not torch.isfinite(variance).all() or (variance <= 0).any():
            raise ValueError('initial variance must be finite and positive')
        # Stable inverse softplus, including near-constant fit targets.
        positive = (variance - variance_floor).clamp_min(torch.finfo(torch.float32).eps)
        rho = positive + torch.log(-torch.expm1(-positive))
        with torch.no_grad():
            self.variance_head.weight.zero_()
            self.variance_head.bias.copy_(rho)

    def forward(self, hidden):
        return self.mean_head(hidden.float()), self.variance_head(hidden.detach().float())


def mean_variance_loss(mu, rho, target, valid, uncertainty_weight=1., variance_floor=1e-4):
    """MSE trains mean/features; detached residual surrogate trains variance only."""
    if not all(t.shape == target.shape for t in (mu, rho, valid)):
        raise ValueError('mean/rho/target/valid must share shape')
    if not math.isfinite(uncertainty_weight) or uncertainty_weight < 0:
        raise ValueError('uncertainty weight must be finite and nonnegative')
    mask = valid.bool()
    if not mask.any():
        raise ValueError('loss requires at least one valid target')
    # Selection precedes subtraction, squaring, softplus and division: invalid
    # NaN/Inf cells cannot poison either forward values or backward gradients.
    mean, raw, y = (t[mask].float() for t in (mu, rho, target))
    if not all(torch.isfinite(t).all() for t in (mean, raw, y)):
        raise ValueError('valid predictions and targets must be finite')
    residual = y - mean
    point = .5 * residual.square().mean()
    variance = variance_from_rho(raw, variance_floor)
    uncertainty = .5 * (variance.log() + residual.detach().square() / variance).mean()
    total = point + uncertainty_weight * uncertainty
    if not torch.isfinite(total):
        raise ValueError('nonfinite mean/variance objective')
    return dict(total=total, point=point, uncertainty=uncertainty)
