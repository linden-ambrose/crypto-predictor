"""Small CPU forecasting reference; no pretrained weights or downloads.

One numerical token represents each asset. The local frozen backbone mixes
each token with the mean of all assets using bidirectional context. This is
explicitly a small-model experiment, not a causal pretrained wrapper.
The point head targets a median through absolute error.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class NumericalEncoder(nn.Module):
    """Encode the ordered scale/feature grid into one asset token."""

    def __init__(self, n_scales, n_features, hidden=16):
        super().__init__()
        self.projection = nn.Linear(n_scales * n_features, hidden)

    def forward(self, features):
        return torch.tanh(self.projection(features.flatten(-2)))


class OrderedIntervalHead(nn.Module):
    def __init__(self, hidden, n_horizons):
        super().__init__()
        self.projection = nn.Linear(hidden, n_horizons * 3)
        self.n_horizons = n_horizons

    def forward(self, tokens):
        raw = self.projection(tokens).reshape(*tokens.shape[:-1], self.n_horizons, 3)
        center = raw[..., 0]
        lower = center - F.softplus(raw[..., 1])
        upper = center + F.softplus(raw[..., 2])
        return center, lower, upper


class SmallForecaster(nn.Module):
    def __init__(self, n_scales, n_features, n_horizons, hidden=16,
                 backbone_identifier="small-local"):
        super().__init__()
        if backbone_identifier != "small-local":
            raise ValueError("Only small-local is implemented; exact external backbone needs a separate measured integration")
        self.backbone_identifier = backbone_identifier
        self.encoder = NumericalEncoder(n_scales, n_features, hidden)
        self.backbone = nn.Linear(hidden * 2, hidden)
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.head = OrderedIntervalHead(hidden, n_horizons)

    def forward(self, features):
        if features.ndim != 4:
            raise ValueError("features must have shape [batch, assets, scales, features]")
        tokens = self.encoder(features)
        context = tokens.mean(dim=1, keepdim=True).expand_as(tokens)
        # Frozen parameters still participate in autograd for encoder gradients.
        encoded = torch.tanh(self.backbone(torch.cat((tokens, context), dim=-1)))
        return self.head(encoded)


def fit_horizon_scales(target, valid, minimum=1e-4):
    """Fit RMS scales using ONLY targets from the caller's purged training fold."""
    if target.shape != valid.shape or target.ndim < 2:
        raise ValueError("targets and validity must share a shape ending in horizons")
    if minimum <= 0:
        raise ValueError("minimum must be positive")
    mask = valid.bool()
    if not torch.isfinite(target[mask]).all():
        raise ValueError("valid training targets must be finite")
    axes = tuple(range(target.ndim - 1))
    count = mask.sum(dim=axes)
    if (count == 0).any():
        raise ValueError("every horizon requires valid training labels")
    squares = torch.where(mask, target, torch.zeros_like(target)).square().sum(dim=axes)
    return (squares / count).sqrt().clamp_min(minimum).detach()


def interval_loss(center, lower, upper, target, valid, scales=None, alpha=0.2):
    """Proper central (1-alpha) interval score plus absolute median error.

    Average valid outcomes within each horizon, then average horizons so label
    counts do not set their relative weights. Horizon scales must be fitted on
    training data only. Masked NaN labels are excluded before arithmetic.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if not all(t.shape == target.shape for t in (center, lower, upper, valid)):
        raise ValueError("prediction, target and mask shapes must match")
    mask = valid.bool()
    if not mask.any():
        raise ValueError("loss requires at least one valid label")
    if not all(torch.isfinite(t[mask]).all() for t in (center, lower, upper, target)):
        raise ValueError("valid predictions and targets must be finite")
    if ((lower > center) | (center > upper))[mask].any():
        raise ValueError("interval bounds must bracket center")
    if scales is None:
        scales = torch.ones(target.shape[-1], device=target.device, dtype=target.dtype)
    scales = torch.as_tensor(scales, device=target.device, dtype=target.dtype).detach()
    if scales.shape != (target.shape[-1],) or not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("scales must be finite positive horizon vector")
    safe = [torch.where(mask, t, torch.zeros_like(t)) for t in (center, lower, upper, target)]
    c, lo, hi, y = safe
    score = hi - lo + (2 / alpha) * (F.relu(lo - y) + F.relu(y - hi)) + (c - y).abs()
    score = torch.where(mask, score / scales, torch.zeros_like(score))
    axes = tuple(range(score.ndim - 1))
    count = mask.sum(dim=axes)
    active = count > 0
    return (score.sum(dim=axes)[active] / count[active]).mean()


def zero_return_baseline(features, n_horizons):
    """Zero return is the last-price point prediction; degenerate interval."""
    center = features.new_zeros(*features.shape[:2], n_horizons)
    return center, center.clone(), center.clone()


def trailing_volatility_baseline(past_log_returns, horizons=(3, 24, 168), alpha=0.2):
    """Normal-reference interval from causal trailing hourly return volatility.

    Caller supplies only available historical returns [B,A,T]; this baseline
    assumes independent increments and is not a calibrated probability model.
    """
    if past_log_returns.ndim != 3 or past_log_returns.shape[-1] < 2:
        raise ValueError("past returns must have shape [B,A,T] with T >= 2")
    if not torch.isfinite(past_log_returns).all() or not 0 < alpha < 1:
        raise ValueError("returns must be finite and alpha between zero and one")
    if any(h <= 0 for h in horizons):
        raise ValueError("horizons must be positive")
    quantile = torch.distributions.Normal(0., 1.).icdf(torch.tensor(1 - alpha / 2)).item()
    hourly_sigma = past_log_returns.std(dim=-1, unbiased=True)
    widths = hourly_sigma[..., None] * past_log_returns.new_tensor([math.sqrt(h) * quantile for h in horizons])
    center = torch.zeros_like(widths)
    return center, -widths, widths
