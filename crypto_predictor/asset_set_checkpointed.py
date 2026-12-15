"""Separate, opt-in activation-checkpointed execution of the reviewed asset set.

Only execution changes: parameter names, initialization, masks, and the original
strict checkpoint/optimizer contracts are retained. No native Phi3 methods are
patched, and no backbone forward (or rotary embedding) is invoked.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .asset_set_attention import PositionFreePhi4
from .asset_set_model import AssetSetPhi4Model


class _CheckpointedPositionFreePhi4(nn.Module):
    def __init__(self, original, activation_checkpointing):
        super().__init__()
        # Transfer the exact initialized modules; rebuilding adapters changes RNG
        # and initialization. The backbone stays registered only on the model.
        object.__setattr__(self, '_backbone', original._backbone)
        self.adapters = original.adapters
        self.audit = original.audit
        for name in ('hidden_size', 'heads', 'kv_heads', 'head_dim', 'q_size', 'kv_size'):
            setattr(self, name, getattr(original, name))
        self.activation_checkpointing = activation_checkpointing

    def _layer(self, hidden, available, mask, *, layer, adapter):
        b, n, _ = hidden.shape
        normalized = layer.input_layernorm(hidden)
        fused = layer.self_attn.qkv_proj(normalized)
        q, k, v = fused.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        if adapter is not None:
            dq, dk = adapter(normalized)
            q, k = q + dq.to(q.dtype), k + dk.to(k.dtype)
        q = q.reshape(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(b, n, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, n, self.kv_heads, self.head_dim).transpose(1, 2)
        groups = self.heads // self.kv_heads
        k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=0., is_causal=False,
            scale=self.head_dim ** -.5)
        attended = attended.transpose(1, 2).reshape(b, n, self.q_size)
        hidden = hidden + layer.resid_attn_dropout(layer.self_attn.o_proj(attended))
        hidden = hidden + layer.resid_mlp_dropout(layer.mlp(layer.post_attention_layernorm(hidden)))
        return torch.where(available, hidden, torch.zeros_like(hidden))

    def forward(self, hidden, input_available):
        if not self.activation_checkpointing or not torch.is_grad_enabled():
            return PositionFreePhi4.forward(self, hidden, input_available)
        if hidden.ndim != 3 or hidden.shape[-1] != self.hidden_size or input_available.shape != hidden.shape[:2] or input_available.dtype != torch.bool:
            raise ValueError('hidden [B,N,H] and boolean availability [B,N] required')
        if hidden.shape[1] == 0:
            raise ValueError('asset axis cannot be empty')
        available = input_available[..., None]
        hidden = torch.where(available, hidden, torch.zeros_like(hidden))
        safe_keys = input_available.clone()
        safe_keys[:, 0] |= ~safe_keys.any(dim=1)
        mask = safe_keys[:, None, None, :]
        for i, layer in enumerate(self._backbone.layers):
            adapter = self.adapters[str(i)] if str(i) in self.adapters else None
            # Defaults bind each exact layer/adapter until backward recomputation;
            # capturing the loop variables by reference would silently miscompute.
            def execute(value, available, mask, layer=layer, adapter=adapter):
                return self._layer(value, available, mask, layer=layer, adapter=adapter)
            hidden = checkpoint(execute, hidden, available, mask,
                                use_reentrant=False, preserve_rng_state=True)
        hidden = self._backbone.norm(hidden)
        return torch.where(available, hidden, torch.zeros_like(hidden))


class CheckpointedAssetSetPhi4Model(AssetSetPhi4Model):
    def __init__(self, backbone, registry, config, *, activation_checkpointing=True,
                 encoder=None, test_only=False):
        if type(activation_checkpointing) is not bool:
            raise TypeError('activation_checkpointing must be an explicit boolean')
        super().__init__(backbone, registry, config, encoder=encoder, test_only=test_only)
        self.attention = _CheckpointedPositionFreePhi4(self.attention, activation_checkpointing)

    @property
    def activation_checkpointing(self):
        return self.attention.activation_checkpointing

    def checkpoint_metadata(self):
        metadata = super().checkpoint_metadata()
        # The existing strict loader compares scalar values with == (where
        # True == 1). Canonical strings make this new execution flag reject
        # boolean/numeric substitutes without changing that approved loader.
        metadata['activation_checkpointing'] = 'enabled' if self.activation_checkpointing else 'disabled'
        return metadata
