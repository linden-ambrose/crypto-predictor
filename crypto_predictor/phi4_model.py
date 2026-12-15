"""Numerical embedding wrapper for a frozen causal Phi-4 hidden-state model.

The caller loads and quantizes the exact model. This module never downloads,
launches GPU jobs, changes attention semantics, or calls vocabulary logits.
"""
import torch
from torch import nn
from .mean_variance import MeanVarianceHead
from .learned_model import OrderedQuantileHead, numerical_values, identity_indices


class Phi4ForecastModel(nn.Module):
    def __init__(self, backbone, n_features=10, n_assets=2, hidden_size=None, output_mode='quantile',
                 initial_variance=1., variance_floor=1e-4):
        super().__init__()
        config = getattr(backbone, 'config', None)
        configured = getattr(config, 'hidden_size', None)
        if configured is None:
            raise ValueError('backbone config must expose its actual hidden_size')
        if hidden_size is not None and int(hidden_size) != int(configured):
            raise ValueError('hidden_size disagrees with actual backbone configuration')
        if min(n_features, n_assets, int(configured)) <= 0:
            raise ValueError('dimensions must be positive')
        # A causal LM would calculate unnecessary vocabulary logits. Require its
        # hidden-state .model component instead, preserving original causal mask.
        if getattr(backbone, 'get_output_embeddings', lambda: None)() is not None:
            raise ValueError('pass the causal LM hidden-state backbone (.model), not vocabulary-logit wrapper')
        self.backbone = backbone
        self.hidden_size = int(configured)
        self.n_features = n_features
        self.n_assets = n_assets
        self.max_scales = 64
        self.encoder = nn.Linear(n_features * 2, self.hidden_size)
        self.asset_embedding = nn.Embedding(n_assets, self.hidden_size)
        self.scale_embedding = nn.Embedding(self.max_scales, self.hidden_size)
        self.readout_queries = nn.Embedding(n_assets, self.hidden_size)
        if output_mode not in ('quantile', 'mean_variance'):
            raise ValueError('output_mode must be quantile or mean_variance')
        self.output_mode = output_mode
        self.head = (OrderedQuantileHead(self.hidden_size) if output_mode == 'quantile' else
                     MeanVarianceHead(self.hidden_size, initial_variance=initial_variance, variance_floor=variance_floor))
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        if hasattr(config, 'use_cache'):
            config.use_cache = False

    def forward(self, features, missingness, context_tokens=16, asset_ids=None):
        """Use each cell once with None, or cycle cells for 16/32/64 probes."""
        values, missing = numerical_values(features, missingness)
        batch, assets, scales, count = values.shape
        if count != self.n_features or not 1 <= scales <= self.max_scales:
            raise ValueError('input feature/scales incompatible with numerical encoder')
        if assets < 1:
            raise ValueError('at least one asset is required')
        natural_tokens = assets * scales
        if context_tokens is None:
            if natural_tokens > 64:
                raise ValueError('natural Phi-4 context permits at most 64 numerical asset/scale tokens')
        elif context_tokens not in (16, 32, 64):
            raise ValueError('bounded Phi-4 probe permits 16, 32, or 64 context tokens')
        elif context_tokens < natural_tokens:
            raise ValueError('context budget must include every numerical asset/scale token')
        ids = identity_indices(asset_ids, batch, assets, self.n_assets, values.device)
        numeric = torch.cat((values, missing.to(values.dtype)), dim=-1)
        tokens = self.encoder(numeric)
        positions = torch.arange(scales, device=values.device)
        tokens = tokens + self.asset_embedding(ids)[:, :, None, :] + self.scale_embedding(positions)[None, None, :, :]
        tokens = tokens.flatten(1, 2)
        # Asset-major, caller scale order. Natural mode emits every cell once;
        # probe repetitions add no historical information. Context precedes queries.
        if context_tokens is None:
            context = tokens
        else:
            selection = torch.arange(context_tokens, device=values.device) % natural_tokens
            context = tokens[:, selection]
        queries = self.readout_queries(ids)
        embeddings = torch.cat((context, queries), dim=1)
        # dtype conversion is differentiable. Device placement remains caller-owned.
        floating = next((p for p in self.backbone.parameters() if p.is_floating_point()), None)
        if floating is not None:
            embeddings = embeddings.to(dtype=floating.dtype)
        attention_mask = torch.ones(batch, context.shape[1] + assets, dtype=torch.long, device=values.device)
        output = self.backbone(inputs_embeds=embeddings, attention_mask=attention_mask,
                               use_cache=False, return_dict=True)
        hidden = getattr(output, 'last_hidden_state', None)
        if hidden is None:
            raise ValueError('backbone must return last_hidden_state without vocabulary logits')
        readouts = hidden[:, -assets:, :].to(dtype=next(self.head.parameters()).dtype)
        return self.head(readouts)
