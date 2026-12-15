"""Matched numerical attention models: only asset attention masks differ."""
import torch
from torch import nn
from torch.nn import functional as F
from .mean_variance import MeanVarianceHead


class OrderedQuantileHead(nn.Module):
    """Median and ordered .1/.9 quantiles, not a complete distribution."""
    def __init__(self, hidden, n_horizons=3):
        super().__init__()
        self.projection = nn.Linear(hidden, 3 * n_horizons)
        self.n_horizons = n_horizons

    def forward(self, hidden):
        raw = self.projection(hidden).reshape(*hidden.shape[:-1], self.n_horizons, 3)
        median = raw[..., 0]
        return median, median - F.softplus(raw[..., 1]), median + F.softplus(raw[..., 2])


def numerical_values(features, missingness):
    if features.shape != missingness.shape or features.ndim != 4:
        raise ValueError('features and missingness must share [B,A,S,F] shape')
    missing = missingness.bool()
    if not torch.isfinite(features[~missing]).all():
        raise ValueError('observed numerical features must be finite')
    return torch.where(missing, torch.zeros_like(features), features), missing


def identity_indices(asset_ids, batch, assets, n_assets, device):
    if asset_ids is None:
        result = torch.arange(assets, device=device).expand(batch, -1)
    else:
        result = torch.as_tensor(asset_ids, device=device, dtype=torch.long)
        if result.shape == (assets,):
            result = result.expand(batch, -1)
        if result.shape != (batch, assets):
            raise ValueError('asset_ids must be integer IDs with shape [A] or [B,A]')
    if (result < 0).any() or (result >= n_assets).any():
        raise ValueError('asset identity outside configured embedding vocabulary')
    return result


class NumericalAttentionModel(nn.Module):
    def __init__(self, n_scales=3, n_features=10, n_assets=2, hidden=32,
                 n_heads=4, variant='independent', output_mode='quantile', initial_variance=1.,
                 variance_floor=1e-4):
        super().__init__()
        if variant not in ('independent', 'joint'):
            raise ValueError('variant must be independent or joint')
        if min(n_scales, n_features, n_assets, hidden, n_heads) <= 0 or hidden % n_heads:
            raise ValueError('dimensions must be positive and hidden divisible by heads')
        self.variant = variant
        self.n_heads = n_heads
        self.n_assets = n_assets
        self.n_scales = n_scales
        self.n_features = n_features
        self.encoder = nn.Linear(n_scales * n_features * 2, hidden)
        self.asset_embedding = nn.Embedding(n_assets, hidden)
        self.attention = nn.MultiheadAttention(hidden, n_heads, dropout=0., batch_first=True)
        self.norm1 = nn.LayerNorm(hidden)
        self.feedforward = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.GELU(),
                                         nn.Linear(hidden * 2, hidden))
        self.norm2 = nn.LayerNorm(hidden)
        if output_mode not in ('quantile', 'mean_variance'):
            raise ValueError('output_mode must be quantile or mean_variance')
        self.output_mode = output_mode
        self.head = (OrderedQuantileHead(hidden) if output_mode == 'quantile' else
                     MeanVarianceHead(hidden, initial_variance=initial_variance, variance_floor=variance_floor))

    def forward(self, features, missingness, asset_ids=None, asset_valid=None):
        values, missing = numerical_values(features, missingness)
        batch, assets, scales, count = values.shape
        if (scales, count) != (self.n_scales, self.n_features):
            raise ValueError('input scale/feature shape differs from configured encoder')
        ids = identity_indices(asset_ids, batch, assets, self.n_assets, values.device)
        if asset_valid is None:
            available = torch.ones(batch, assets, device=values.device, dtype=torch.bool)
        else:
            available = torch.as_tensor(asset_valid, device=values.device, dtype=torch.bool)
            if available.shape != (batch, assets):
                raise ValueError('asset_valid must have shape [B,A]')
        inputs = torch.cat((values.flatten(-2), missing.to(values.dtype).flatten(-2)), dim=-1)
        tokens = self.encoder(inputs) + self.asset_embedding(ids)
        tokens = torch.where(available[..., None], tokens, torch.zeros_like(tokens))
        diagonal = torch.eye(assets, device=values.device, dtype=torch.bool).expand(batch, -1, -1)
        if self.variant == 'independent':
            allowed = diagonal
        else:
            allowed = available[:, :, None] & available[:, None, :]
            # Invalid queries have one inert self-key to avoid all-masked softmax.
            allowed = allowed | (~available[:, :, None] & diagonal)
        attention_mask = (~allowed).repeat_interleave(self.n_heads, dim=0)
        attended, _ = self.attention(tokens, tokens, tokens, attn_mask=attention_mask, need_weights=False)
        tokens = self.norm1(tokens + attended)
        tokens = self.norm2(tokens + self.feedforward(tokens))
        outputs = self.head(tokens)
        return tuple(torch.where(available[..., None], output, torch.zeros_like(output)) for output in outputs)


def quantile_loss(median, lower, upper, target, valid, scales):
    """Normalized pinball at .1/.5/.9, balanced over nonempty horizons."""
    if not all(t.shape == target.shape for t in (median, lower, upper, valid)) or target.ndim < 2:
        raise ValueError('predictions/target/valid must share shape ending in horizons')
    mask = valid.bool()
    if not mask.any():
        raise ValueError('loss requires at least one valid target')
    if not all(torch.isfinite(t[mask]).all() for t in (median, lower, upper, target)):
        raise ValueError('valid predictions and targets must be finite')
    if ((lower > median) | (median > upper))[mask].any():
        raise ValueError('quantiles must be ordered')
    scale = torch.as_tensor(scales, device=target.device, dtype=target.dtype).detach()
    if scale.shape != (target.shape[-1],) or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('scales must be finite positive horizon vector fitted on training only')
    y = torch.where(mask, target, torch.zeros_like(target))
    score = torch.zeros_like(y)
    for prediction, q in ((lower, .1), (median, .5), (upper, .9)):
        pred = torch.where(mask, prediction, torch.zeros_like(prediction))
        residual = (y - pred) / scale
        score = score + torch.maximum(q * residual, (q - 1) * residual) / 3
    axes = tuple(range(target.ndim - 1))
    counts = mask.sum(dim=axes)
    total = torch.where(mask, score, torch.zeros_like(score)).sum(dim=axes)
    return (total[counts > 0] / counts[counts > 0]).mean()
