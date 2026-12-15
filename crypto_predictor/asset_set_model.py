"""Identity-aware asset sets with one history token per available asset."""
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from .asset_set_attention import PositionFreePhi4
from .highres_model import HistoryEncoder
from .mean_variance import MeanVarianceHead, mean_variance_loss


@dataclass(frozen=True)
class AssetRegistry:
    keys: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, 'keys', tuple(self.keys))
        if not self.keys or any(not isinstance(k,str) or ':' not in k or not all(k.split(':',1)) for k in self.keys) or len(set(self.keys)) != len(self.keys):
            raise ValueError('unique ordered venue:product identities required')

    @property
    def asset_keys(self):
        return self.keys

    def index(self, key):
        try:
            return self.keys.index(key)
        except ValueError as error:
            raise ValueError('unknown asset identity: '+str(key)) from error

    def __len__(self):
        return len(self.keys)


@dataclass(frozen=True)
class AssetSetConfig:
    input_size: int = 17600
    hidden_size: int = 5120
    horizons: tuple[int, ...] = (3,24,168)
    attention_mode: str = 'position_free_full'
    adapter_rank: int = 0
    adapter_alpha: int = 8
    adapter_dropout: float = 0.
    variance_floor: float = 1e-4

    def __post_init__(self):
        object.__setattr__(self, 'horizons', tuple(self.horizons))
        if self.input_size <= 0 or self.hidden_size <= 0 or self.horizons != (3,24,168):
            raise ValueError('positive dimensions and approved horizons required')
        if self.attention_mode != 'position_free_full' or self.adapter_rank not in (0,8) or self.adapter_alpha != 8 or self.adapter_dropout != 0:
            raise ValueError('unapproved attention/adapter configuration')
        if not math.isfinite(self.variance_floor) or self.variance_floor <= 0:
            raise ValueError('positive finite variance floor required')


class AssetSetPhi4Model(nn.Module):
    def __init__(self, backbone, registry, config, *, encoder=None, test_only=False):
        super().__init__()
        if not isinstance(registry, AssetRegistry) or not isinstance(config, AssetSetConfig):
            raise TypeError('explicit registry/config required')
        if not test_only and (encoder is not None or (config.input_size,config.hidden_size)!=(17600,5120)):
            raise ValueError('production requires exact HistoryEncoder and dimensions')
        if backbone.config.hidden_size != config.hidden_size:
            raise ValueError('backbone/config hidden size mismatch')
        self.registry, self.config = registry, config
        self.backbone = backbone
        for p in backbone.parameters():
            p.requires_grad_(False)
        self.encoder = encoder if encoder is not None else HistoryEncoder()
        self.asset_embedding = nn.Embedding(len(registry),config.hidden_size)
        nn.init.normal_(self.asset_embedding.weight,std=.02)
        self.token_norm = nn.LayerNorm(config.hidden_size)
        self.head = MeanVarianceHead(config.hidden_size,len(config.horizons),variance_floor=config.variance_floor)
        self.attention = PositionFreePhi4(backbone,adapter_rank=config.adapter_rank,
                                         adapter_alpha=config.adapter_alpha,
                                         adapter_dropout=config.adapter_dropout,test_only=test_only)
        self.test_only = test_only

    def checkpoint_metadata(self):
        c = self.backbone.config
        return dict(registry=self.registry.keys, config=asdict(self.config), test_only=self.test_only,
                    backbone=dict(model_type=c.model_type, name=getattr(c,'_name_or_path',''),
                                  expected_revision='2db69c1c3e91a05d2c64a3185acfbaf36f744e25',
                                  observed_revision=getattr(c,'_commit_hash',None),
                                  revision_verified=getattr(c,'_commit_hash',None)=='2db69c1c3e91a05d2c64a3185acfbaf36f744e25',
                                  config=c.to_dict()),
                    attention_audit=self.attention.audit)

    def forward(self, features, asset_ids, input_available):
        if features.ndim != 3 or features.shape[-1] != self.config.input_size or features.shape[1] == 0:
            raise ValueError('features must have shape [B,N,input_size] with N>0')
        if asset_ids.shape != features.shape[:2] or input_available.shape != asset_ids.shape or input_available.dtype != torch.bool or asset_ids.dtype != torch.long:
            raise ValueError('long asset_ids and boolean input_available must match [B,N]')
        if any(t.device != features.device for t in (asset_ids,input_available)):
            raise ValueError('inputs must share device')
        if ((asset_ids < -1) | (asset_ids >= len(self.registry)) | ((asset_ids == -1) & input_available)).any():
            raise ValueError('unknown active identity or invalid padding')
        for ids, mask in zip(asset_ids,input_available):
            active = ids[mask]
            if active.unique().numel() != active.numel():
                raise ValueError('duplicate available identity')
        clean = torch.where(input_available[...,None],features,torch.zeros_like(features))
        if not torch.isfinite(clean).all():
            raise ValueError('available features must be finite')
        p = next(self.encoder.parameters())
        encoded = self.encoder(clean.reshape(-1,self.config.input_size).to(p.dtype))
        encoded = encoded.reshape(*asset_ids.shape,self.config.hidden_size)
        hidden = self.token_norm(encoded + self.asset_embedding(asset_ids.clamp_min(0)))
        # Use actual compute dtype, not uint8 quantized storage dtype.
        dtype = getattr(getattr(self.backbone.layers[0].self_attn,'qkv_proj'), 'compute_dtype', None)
        if dtype is None:
            dtype = self.backbone.layers[0].input_layernorm.weight.dtype
        hidden = self.attention(hidden.to(dtype),input_available)
        mu, rho = self.head(hidden)
        available = input_available[...,None]
        return (torch.where(available,mu,torch.zeros_like(mu)),
                torch.where(available,rho,torch.zeros_like(rho)))


def set_mean_variance_loss(mu,rho,target,target_valid,input_available,uncertainty_weight=1.,variance_floor=1e-4):
    if target.ndim != 3 or target_valid.shape != target.shape or input_available.shape != target.shape[:2] or target_valid.dtype != torch.bool or input_available.dtype != torch.bool:
        raise ValueError('target validity [B,N,H] and availability [B,N] must be boolean')
    if mu.shape != target.shape or rho.shape != target.shape:
        raise ValueError('prediction/target shapes differ')
    valid = target_valid & input_available[...,None]
    if not valid.any():
        return None
    result = mean_variance_loss(mu,rho,target,valid,uncertainty_weight,variance_floor)
    result['valid_cells'] = int(valid.sum())
    return result


def validate_set_timestamps(forecast_origins, asset_origins, input_available, availability_times=None):
    """Attest caller-supplied Unix-second timestamps before constructing a set.

    Forward tensors cannot attest chronology: callers must use this validator
    on source timestamps. Available assets share one exact hourly forecast
    origin; optional information availability obeys the T+60s assumption.
    Padding timestamps are ignored. This does not construct a training sampler.
    """
    origins=torch.as_tensor(forecast_origins)
    rows=torch.as_tensor(asset_origins,device=origins.device)
    available=torch.as_tensor(input_available,device=origins.device)
    if origins.ndim!=1 or rows.ndim!=2 or rows.shape[0]!=len(origins) or available.shape!=rows.shape or available.dtype!=torch.bool:
        raise ValueError('origins [B], asset origins/boolean availability [B,N] required')
    if origins.dtype==torch.bool or origins.is_complex() or rows.dtype==torch.bool or rows.is_complex():
        raise ValueError('timestamps must be real Unix seconds')
    if not torch.isfinite(origins).all() or (origins.remainder(3600)!=0).any():
        raise ValueError('forecast origins must be finite exact UTC hours')
    selected=rows[available]
    common=origins[:,None].expand_as(rows)[available]
    if not torch.isfinite(selected).all() or (selected!=common).any():
        raise ValueError('available asset origins must equal common forecast origin')
    if availability_times is not None:
        times=torch.as_tensor(availability_times,device=origins.device)
        if times.shape!=rows.shape or times.dtype==torch.bool or times.is_complex():
            raise ValueError('availability times must match [B,N]')
        selected_times=times[available]
        if not torch.isfinite(selected_times).all() or (selected_times>common+60).any():
            raise ValueError('information unavailable by common origin plus60 seconds')
    return True
