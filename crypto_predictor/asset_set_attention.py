"""Local, position-free Phi3 execution; native backbone methods are untouched."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class QKLoRA(nn.Module):
    """Separate FP32 Q/K branches; there is deliberately no V or O branch."""
    def __init__(self, in_features, q_size, k_size, rank=8, alpha=8, dropout=0):
        super().__init__()
        if rank != 8 or alpha != 8 or dropout != 0:
            raise ValueError('only rank8/alpha8/dropout0 is approved')
        self.rank, self.alpha = rank, alpha
        self.q_A = nn.Parameter(torch.empty(rank, in_features, dtype=torch.float32))
        self.q_B = nn.Parameter(torch.zeros(q_size, rank, dtype=torch.float32))
        self.k_A = nn.Parameter(torch.empty(rank, in_features, dtype=torch.float32))
        self.k_B = nn.Parameter(torch.zeros(k_size, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.q_A, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.k_A, a=math.sqrt(5))

    def forward(self, hidden):
        x = hidden.float()
        return (F.linear(F.linear(x, self.q_A), self.q_B) * (self.alpha / self.rank),
                F.linear(F.linear(x, self.k_A), self.k_B) * (self.alpha / self.rank))


class PositionFreePhi4(nn.Module):
    def __init__(self, backbone, *, adapter_rank=0, adapter_alpha=8,
                 adapter_dropout=0, test_only=False):
        super().__init__()
        # The model wrapper owns the backbone registration; no duplicate paths.
        object.__setattr__(self, '_backbone', backbone)
        self.adapters = nn.ModuleDict()
        self.audit = []
        import transformers
        if transformers.__version__ != "4.51.3":
            raise ValueError("only inspected Transformers 4.51.3 is supported")
        from transformers.models.phi3.modeling_phi3 import Phi3Model, Phi3DecoderLayer, Phi3Attention
        if type(backbone) is not Phi3Model:
            raise ValueError('only installed bare Phi3Model is supported')
        c = backbone.config
        if not test_only and (c.hidden_size, c.num_hidden_layers, c.num_attention_heads,
                              c.num_key_value_heads) != (5120, 40, 40, 10):
            raise ValueError('production requires exact Phi-4 dimensions')
        if adapter_rank not in (0, 8) or adapter_alpha != 8 or adapter_dropout != 0:
            raise ValueError('unsupported adapter configuration')
        self.hidden_size = c.hidden_size
        self.heads, self.kv_heads = c.num_attention_heads, c.num_key_value_heads
        if self.heads <= 0 or self.kv_heads <= 0 or self.heads % self.kv_heads:
            raise ValueError('invalid grouped attention heads')
        self.head_dim = getattr(c, 'head_dim', c.hidden_size // self.heads)
        self.q_size, self.kv_size = self.heads * self.head_dim, self.kv_heads * self.head_dim
        if self.q_size != c.hidden_size or len(backbone.layers) != c.num_hidden_layers:
            raise ValueError('unsupported Phi3 dimensions')
        for i, layer in enumerate(backbone.layers):
            if type(layer) is not Phi3DecoderLayer or type(layer.self_attn) is not Phi3Attention:
                raise ValueError('unsupported Phi3 layer structure')
            a = layer.self_attn
            if (a.qkv_proj.in_features, a.qkv_proj.out_features,
                a.o_proj.in_features, a.o_proj.out_features,
                a.head_dim, a.num_key_value_heads) != (
                    c.hidden_size, self.q_size + 2*self.kv_size,
                    self.q_size, c.hidden_size, self.head_dim, self.kv_heads):
                raise ValueError('unsupported fused Q/K/V layout')
            if not test_only:
                from bitsandbytes.nn import Linear4bit
                projections=(a.qkv_proj,a.o_proj,layer.mlp.gate_up_proj,layer.mlp.down_proj)
                for projection in projections:
                    qs=getattr(projection.weight,'quant_state',None)
                    if not isinstance(projection,Linear4bit) or projection.compute_dtype!=torch.bfloat16 or qs is None or qs.quant_type!='nf4' or not qs.nested:
                        raise ValueError('production requires loaded NF4/doublequant BF16 projections')
            if a.attention_dropout != 0 or layer.resid_attn_dropout.p != 0 or layer.resid_mlp_dropout.p != 0:
                raise ValueError('nonzero backbone dropout is unsupported')
            self.audit.append(dict(layer=i, q=(0,self.q_size),
                                   k=(self.q_size,self.q_size+self.kv_size),
                                   v=(self.q_size+self.kv_size,self.q_size+2*self.kv_size)))
            if adapter_rank:
                self.adapters[str(i)] = QKLoRA(c.hidden_size, self.q_size, self.kv_size)

    def forward(self, hidden, input_available):
        if hidden.ndim != 3 or hidden.shape[-1] != self.hidden_size or input_available.shape != hidden.shape[:2] or input_available.dtype != torch.bool:
            raise ValueError('hidden [B,N,H] and boolean availability [B,N] required')
        if hidden.shape[1] == 0:
            raise ValueError('asset axis cannot be empty')
        available = input_available[..., None]
        hidden = torch.where(available, hidden, torch.zeros_like(hidden))
        # An all-unavailable row gets one harmless zero key. Its output is masked.
        safe_keys = input_available.clone()
        safe_keys[:, 0] |= ~safe_keys.any(dim=1)
        mask = safe_keys[:, None, None, :]
        b, n, _ = hidden.shape
        for i, layer in enumerate(self._backbone.layers):
            normalized = layer.input_layernorm(hidden)
            fused = layer.self_attn.qkv_proj(normalized)
            q, k, v = fused.split((self.q_size,self.kv_size,self.kv_size), dim=-1)
            if str(i) in self.adapters:
                dq, dk = self.adapters[str(i)](normalized)
                q, k = q + dq.to(q.dtype), k + dk.to(k.dtype)
            q = q.reshape(b,n,self.heads,self.head_dim).transpose(1,2)
            k = k.reshape(b,n,self.kv_heads,self.head_dim).transpose(1,2)
            v = v.reshape(b,n,self.kv_heads,self.head_dim).transpose(1,2)
            groups = self.heads // self.kv_heads
            k, v = k.repeat_interleave(groups,dim=1), v.repeat_interleave(groups,dim=1)
            attended = F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.,
                                                      is_causal=False,scale=self.head_dim**-.5)
            attended = attended.transpose(1,2).reshape(b,n,self.q_size)
            hidden = hidden + layer.resid_attn_dropout(layer.self_attn.o_proj(attended))
            hidden = hidden + layer.resid_mlp_dropout(layer.mlp(layer.post_attention_layernorm(hidden)))
            hidden = torch.where(available, hidden, torch.zeros_like(hidden))
        hidden = self._backbone.norm(hidden)
        return torch.where(available, hidden, torch.zeros_like(hidden))
