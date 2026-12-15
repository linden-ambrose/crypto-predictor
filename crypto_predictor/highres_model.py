"""Exact LTC history encoder and two-token frozen Phi-4 integration.

Caller owns model loading, device placement, data normalization and GPU locking.
This module does not load weights, generate logits or alter causal attention.
"""
import torch
from torch import nn

from .highres_contracts import HORIZONS, LAYOUT_HASH, layout_metadata
from .mean_variance import MeanVarianceHead, mean_variance_loss

INPUT_SIZE = 17600
HIDDEN_SIZE = 5120
BOTTLENECK_SIZE = 1024
ENCODER_PARAMETERS = 100629504
INPUT_INIT_STD = 0.001
RESIDUAL_INIT_STD = 0.00001


class HistoryEncoder(nn.Module):
    """u=GELU(Wx+b); z=FinalLN(u+Wout GELU(Win InnerLN(u))).

    Input weights N(0, .001) give preactivation standard deviation about .133
    for independent unit-variance inputs. The residual output weights N(0, 1e-5)
    start near zero while preserving gradients to both residual projections.
    Biases start at zero; the two distinct LayerNorms retain default affine init.
    These are initialization assumptions, not measured feature statistics.
    """
    def __init__(self):
        super().__init__()
        self.input_projection = nn.Linear(INPUT_SIZE, HIDDEN_SIZE)
        self.inner_norm = nn.LayerNorm(HIDDEN_SIZE)
        self.residual_in = nn.Linear(HIDDEN_SIZE, BOTTLENECK_SIZE)
        self.residual_out = nn.Linear(BOTTLENECK_SIZE, HIDDEN_SIZE)
        self.final_norm = nn.LayerNorm(HIDDEN_SIZE)
        self.activation = nn.GELU()
        nn.init.normal_(self.input_projection.weight, std=INPUT_INIT_STD)
        nn.init.zeros_(self.input_projection.bias)
        nn.init.zeros_(self.residual_in.bias)
        nn.init.normal_(self.residual_out.weight, std=RESIDUAL_INIT_STD)
        nn.init.zeros_(self.residual_out.bias)

    def forward(self, history):
        if history.ndim != 2 or history.shape[-1] != INPUT_SIZE:
            raise ValueError('history must have shape [batch,17600]')
        if not torch.isfinite(history).all():
            raise ValueError('flattened standardized history must be finite')
        u = self.activation(self.input_projection(history))
        residual = self.residual_out(self.activation(self.residual_in(self.inner_norm(u))))
        return self.final_norm(u + residual)


def _flatten_history(features, missingness):
    if features.ndim != 3 or features.shape[1:] != (880, 10):
        raise ValueError('features must have shape [batch,880,10]')
    if missingness is None or missingness.shape != features.shape or missingness.dtype != torch.bool:
        raise ValueError('boolean missingness must match features')
    if not torch.isfinite(features[~missingness]).all():
        raise ValueError('observed standardized values must be finite')
    values = torch.where(missingness, torch.zeros_like(features), features)
    return torch.cat((values, missingness.to(values.dtype)), dim=-1).flatten(1)


class HighResPhi4Model(nn.Module):
    """One history token then learned LTC query; returns mu,rho [batch,3].

    A learned one-row LTC identity embedding is added to history, following the
    earlier wrapper convention. Its default initialization is N(0, .02); an
    optional existing identity vector is copied instead and remains trainable.
    No scale embeddings, repeated context tokens or vocabulary projection exist.
    The backbone's native causal mask enforces query access to the history.
    """
    def __init__(self, backbone, *, asset_identity=None, initial_variance=1., variance_floor=1e-4):
        super().__init__()
        config = getattr(backbone, 'config', None)
        if getattr(config, 'hidden_size', None) != HIDDEN_SIZE:
            raise ValueError('bare Phi-4 backbone hidden_size must equal 5120')
        if getattr(backbone, 'get_output_embeddings', lambda: None)() is not None:
            raise ValueError('pass the bare hidden-state backbone, without vocabulary logits')
        self.backbone = backbone
        self.hidden_size = HIDDEN_SIZE
        self.encoder = HistoryEncoder()
        self.readout_queries = nn.Embedding(1, HIDDEN_SIZE)
        nn.init.normal_(self.readout_queries.weight, std=0.02)
        self.asset_embedding = nn.Embedding(1, HIDDEN_SIZE)
        nn.init.normal_(self.asset_embedding.weight, std=0.02)
        if asset_identity is not None:
            value = asset_identity.weight if isinstance(asset_identity, nn.Embedding) else asset_identity
            value = torch.as_tensor(value).detach().float()
            if value.shape not in ((HIDDEN_SIZE,), (1, HIDDEN_SIZE)):
                raise ValueError('asset_identity must contain exactly one finite LTC vector')
            value = value.reshape(1, HIDDEN_SIZE)
            if value.shape != (1, HIDDEN_SIZE) or not torch.isfinite(value).all():
                raise ValueError('asset_identity must contain exactly one finite LTC vector')
            self.asset_embedding = nn.Embedding.from_pretrained(value.clone(), freeze=False)
        self.head = MeanVarianceHead(HIDDEN_SIZE, n_horizons=len(HORIZONS),
                                    initial_variance=initial_variance, variance_floor=variance_floor)
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        if hasattr(config, 'use_cache'):
            config.use_cache = False

    def checkpoint_metadata(self):
        return dict(layout=layout_metadata(), layout_hash=LAYOUT_HASH,
                    encoder_parameters=ENCODER_PARAMETERS, hidden_size=HIDDEN_SIZE,
                    encoder_formula='FinalLN(u+Wout(GELU(Win(InnerLN(u))))); u=GELU(Winput(x))',
                    initialization=dict(input_weight_std=INPUT_INIT_STD, residual_out_weight_std=RESIDUAL_INIT_STD),
                    normalization='external fit-only per-bucket means/stds; persist scaler and target scales with checkpoint',
                    token_sequence=['history', 'learned_LTC_query'],
                    asset_identity=True, asset_identity_default_init_std=0.02, output_mode='mean_variance',
                    variance_floor=self.head.variance_floor)

    def forward(self, features, missingness=None):
        if missingness is None and features.ndim == 2:
            history = features
        else:
            history = _flatten_history(features, missingness)
        history = history.to(dtype=self.encoder.input_projection.weight.dtype)
        context = self.encoder(history)
        context = context + self.asset_embedding.weight[0]
        query = self.readout_queries.weight[0].expand(len(history), -1)
        embeddings = torch.stack((context, query), dim=1)
        floating = next((p for p in self.backbone.parameters() if p.is_floating_point()), None)
        if floating is not None:
            embeddings = embeddings.to(dtype=floating.dtype)
        mask = torch.ones(len(history), 2, dtype=torch.long, device=history.device)
        # Frozen weights still propagate gradients to the history encoder.
        output = self.backbone(inputs_embeds=embeddings, attention_mask=mask,
                               use_cache=False, return_dict=True)
        hidden = getattr(output, 'last_hidden_state', None)
        if hidden is None or hidden.shape != (len(history), 2, HIDDEN_SIZE):
            raise ValueError('backbone must return [batch,2,5120] last_hidden_state')
        return self.head(hidden[:, -1, :])
