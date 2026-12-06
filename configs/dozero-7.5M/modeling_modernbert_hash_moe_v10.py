# Copyright VAGO Solutions. Licensed under the Apache License, Version 2.0 (see LICENSE).
# From VAGOsolutions/SauerkrautLM-MoEdernColBERT-1.5M (revision 9d360b8). Modified for DoZero (2026): the layer type
# "attn_moe" is serialized as "moe" (the legacy name is still accepted); CPU inference uses the grouped top-k MoE path
# for batches of >= 384 tokens (same outputs, faster).
"""MoEdernBERT encoder for SauerkrautLM-MoEdernColBERT: hash embeddings, gated short convolutions and Mixture-of-Experts layers."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .moe_triton import triton_moe as _triton_moe, triton_verfuegbar as _triton_verfuegbar
except Exception:
    _triton_moe = None
from transformers import PretrainedConfig, PreTrainedModel
from transformers.activations import ACT2FN
from transformers.modeling_outputs import BaseModelOutput

try:
    from transformers import initialization as _init
except ImportError:
    from torch.nn import init as _init


try:
    from flash_attn import flash_attn_varlen_func as _fa_varlen
    _HAT_FA2 = True
except Exception:
    _fa_varlen = None
    _HAT_FA2 = False


def _entpacke(x: torch.Tensor, maske: torch.Tensor):
    B, S, H = x.shape
    laengen = maske.sum(dim=1, dtype=torch.int32)
    idx = torch.nonzero(maske.reshape(-1), as_tuple=False).flatten()
    cu = torch.zeros(B + 1, dtype=torch.int32, device=x.device)
    cu[1:] = torch.cumsum(laengen, dim=0)
    return x.reshape(-1, H).index_select(0, idx), idx, cu, laengen


def _polstere(gepackt: torch.Tensor, idx: torch.Tensor, B: int, S: int) -> torch.Tensor:
    H = gepackt.shape[-1]
    voll = torch.zeros(B * S, H, dtype=gepackt.dtype, device=gepackt.device)
    voll.index_copy_(0, idx, gepackt)
    return voll.reshape(B, S, H)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x


def _build_rope_cache(
    head_dim: int, max_pos: int, theta: float, device=None, dtype=torch.float32
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert head_dim % 2 == 0, "RoPE requires even head dimension"
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = positions[:, None] * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


class HashEmbedding(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, projections: int, padding_idx=None):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.projections = projections
        self.hash_embeddings = nn.Embedding(vocab_size, projections, padding_idx=padding_idx)
        self.projection = nn.Linear(projections, hidden_size, bias=False)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.norm(self.projection(self.hash_embeddings(input_ids)))

    @property
    def weight(self):
        return self.projection.weight

    @property
    def embedding_dim(self):
        return self.hidden_size

    @property
    def num_embeddings(self):
        return self.vocab_size


class GatedShortConv(nn.Module):
    def __init__(
        self,
        hidden: int,
        kernel_size: int = 3,
        dilation: int = 1,
        use_gate_norm: bool = True,
        use_inner_residual: bool = True,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden = hidden
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.use_inner_residual = use_inner_residual

        self.in_norm = RMSNorm(hidden, eps=norm_eps)

        self.in_proj = nn.Linear(hidden, 3 * hidden, bias=False)

        self.conv = nn.Conv1d(
            in_channels=hidden,
            out_channels=hidden,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=(kernel_size - 1) * dilation // 2,
            groups=hidden,
            bias=False,
        )

        self.out_proj = nn.Linear(hidden, hidden, bias=False)

        if use_gate_norm:
            self.gate_norm_b = RMSNorm(hidden, eps=norm_eps)
            self.gate_norm_c = RMSNorm(hidden, eps=norm_eps)
        else:
            self.gate_norm_b = nn.Identity()
            self.gate_norm_c = nn.Identity()

    def forward(self, x: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = x
        x = self.in_norm(x)

        BCx = self.in_proj(x)
        B_gate, C_gate, x_tilde = BCx.chunk(3, dim=-1)

        B_gate = self.gate_norm_b(B_gate)
        C_gate = self.gate_norm_c(C_gate)

        Bx = B_gate * x_tilde
        if attention_mask is not None:
            Bx = Bx * attention_mask.unsqueeze(-1).to(Bx.dtype)
        Bx = Bx.transpose(-1, -2)
        conv_out = self.conv(Bx)
        if conv_out.size(-1) != Bx.size(-1):
            conv_out = conv_out[..., : Bx.size(-1)]
        conv_out = conv_out.transpose(-1, -2)

        y = C_gate * conv_out
        y = self.out_proj(y)

        if self.use_inner_residual:
            return y + residual
        return y


class HybridMoEFFN(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_routed_experts: int,
        num_shared_experts: int,
        expert_dim: int,
        top_k: int,
        load_balance_coef: float = 0.01,
        router_z_coef: float = 0.001,
        activation: str = "gelu",
        dropout: float = 0.0,
        aux_sink: Optional[list] = None,
    ):
        super().__init__()
        self.hidden = hidden
        self.num_routed_experts = num_routed_experts
        self.num_shared_experts = num_shared_experts
        self.expert_dim = expert_dim
        self.top_k = top_k
        self.load_balance_coef = load_balance_coef
        self.router_z_coef = router_z_coef
        self.act = ACT2FN[activation]
        self.dropout = nn.Dropout(dropout)

        E, D, H_e = num_routed_experts, hidden, expert_dim
        self.W_up = nn.Parameter(torch.zeros(E, D, H_e))
        self.W_gate = nn.Parameter(torch.zeros(E, D, H_e))
        self.W_down = nn.Parameter(torch.zeros(E, H_e, D))
        nn.init.normal_(self.W_up, mean=0.0, std=0.02)
        nn.init.normal_(self.W_gate, mean=0.0, std=0.02)
        nn.init.normal_(self.W_down, mean=0.0, std=0.02)

        self.router = nn.Linear(D, E, bias=False)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)

        if num_shared_experts > 0:
            shared_h = num_shared_experts * expert_dim
            self.shared_gate = nn.Linear(D, shared_h, bias=False)
            self.shared_up = nn.Linear(D, shared_h, bias=False)
            self.shared_down = nn.Linear(shared_h, D, bias=False)
            nn.init.normal_(self.shared_gate.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.shared_up.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.shared_down.weight, mean=0.0, std=0.02)
        else:
            self.shared_gate = None
            self.shared_up = None
            self.shared_down = None

        self._aux_sink = aux_sink

    _DICHT_SCHWELLE = 5e8
    # CPU inference: from this many tokens per call on, compute only the top-k experts of each token (grouped path).
    # Same result as the dense path; ~1.2-1.5x faster for batches. Never used while tracing / exporting to ONNX.
    _CPU_GRUPPIERT_MIN_TOKENS = 384
    _STUECK_TOKEN = 8192

    def _shared(self, x):
        if self.shared_up is None:
            return None
        return self.shared_down(self.act(self.shared_gate(x)) * self.shared_up(x))

    def _inferenz_dicht(self, x):
        K, outs = self.top_k, []
        for a in range(0, x.shape[0], self._STUECK_TOKEN):
            xs = x[a:a + self._STUECK_TOKEN]
            probs = F.softmax(self.router(xs), dim=-1)
            tw, ti = probs.topk(K, dim=-1)
            tw = tw / (tw.sum(dim=-1, keepdim=True) + 1e-9)
            gates = torch.zeros_like(probs).scatter_(1, ti, tw)
            up = torch.einsum("td,edh->teh", xs, self.W_up)
            gate = torch.einsum("td,edh->teh", xs, self.W_gate)
            out = torch.einsum("teh,ehd->td", self.act(gate) * up * gates.unsqueeze(-1), self.W_down)
            sh = self._shared(xs)
            outs.append(out if sh is None else out + sh)
        return torch.cat(outs, dim=0)

    def _inferenz_gruppiert(self, x):
        T, E, K = x.shape[0], self.num_routed_experts, self.top_k
        probs = F.softmax(self.router(x), dim=-1)
        tw, ti = probs.topk(K, dim=-1)
        tw = tw / (tw.sum(dim=-1, keepdim=True) + 1e-9)
        fe, fw = ti.reshape(-1), tw.reshape(-1)
        ft = torch.arange(T, device=x.device).repeat_interleave(K)
        order = torch.argsort(fe, stable=True)
        ts, ws = ft[order], fw[order]
        counts = torch.bincount(fe, minlength=E).tolist()
        xs = x.index_select(0, ts)
        ys, off = [], 0
        for e, c in enumerate(counts):
            if c:
                xe = xs[off:off + c]
                ys.append((self.act(xe @ self.W_gate[e]) * (xe @ self.W_up[e])) @ self.W_down[e])
                off += c
        y = torch.cat(ys) * ws.unsqueeze(-1).to(x.dtype)
        out = torch.zeros_like(x).index_add_(0, ts, y)
        sh = self._shared(x)
        return out if sh is None else out + sh

    @torch._dynamo.disable
    def forward(self, hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.hidden)
        T, D = x.shape
        E, K = self.num_routed_experts, self.top_k

        if not self.training:
            exportiert = torch.jit.is_tracing() or torch.jit.is_scripting() or getattr(torch.onnx, "is_in_onnx_export", lambda: False)()
            if not x.is_cuda and not exportiert and T >= self._CPU_GRUPPIERT_MIN_TOKENS:
                out = self._inferenz_gruppiert(x)
            elif T * self.hidden * self.expert_dim < self._DICHT_SCHWELLE:
                out = self._inferenz_dicht(x)
            elif _triton_moe is not None and _triton_verfuegbar(self, x):
                return _triton_moe(self, hidden_states)
            else:
                out = self._inferenz_gruppiert(x)
            return self.dropout(out).reshape(orig_shape)

        self._mt_schluessel = None

        if self.shared_up is not None:
            shared_out = self.shared_down(
                self.act(self.shared_gate(x)) * self.shared_up(x)
            )
        else:
            shared_out = None

        router_logits = self.router(x)
        routing_probs = F.softmax(router_logits, dim=-1)
        topk_probs, topk_idx = routing_probs.topk(K, dim=-1)
        topk_probs = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-9)

        keep = None
        if attention_mask is not None:
            m = attention_mask
            while m.dim() > 2:
                m = m.amax(dim=1)
            if m.dtype.is_floating_point and m.min() < 0:
                m = (m > -1.0)
            keep = m.reshape(-1).to(torch.bool)
            if keep.numel() != T:
                keep = None

        onehot = torch.zeros(T, E, device=x.device, dtype=x.dtype).scatter_(1, topk_idx, 1.0)
        if keep is None:
            f_e = onehot.mean(dim=0)
            P_e = routing_probs.mean(dim=0)
            z_src = torch.logsumexp(router_logits, dim=-1) ** 2
            z_loss = self.router_z_coef * z_src.mean()
        else:
            w = keep.to(x.dtype).unsqueeze(1)
            n_real = w.sum().clamp(min=1.0)
            f_e = (onehot * w).sum(dim=0) / n_real
            P_e = (routing_probs * w).sum(dim=0) / n_real
            z_src = torch.logsumexp(router_logits, dim=-1) ** 2
            z_loss = self.router_z_coef * ((z_src * keep.to(z_src.dtype)).sum() / n_real)

        lb_loss = self.load_balance_coef * E * (f_e.detach() * P_e).sum()
        max_share = (f_e.detach().max() / float(K)).clamp(0.0, 1.0)

        if self._aux_sink is not None:
            self._aux_sink.append((lb_loss, z_loss, max_share))

        flat_expert = topk_idx.reshape(-1)
        flat_weight = topk_probs.reshape(-1)
        flat_token = (
            torch.arange(T, device=x.device).repeat_interleave(K)
        )

        routed_out = torch.zeros_like(x)
        for e in range(E):
            mask = flat_expert == e
            tok_ids = flat_token[mask]
            w = flat_weight[mask].unsqueeze(-1)
            xe = x[tok_ids]
            up = xe @ self.W_up[e]
            gate = xe @ self.W_gate[e]
            ye = (self.act(gate) * up) @ self.W_down[e]
            routed_out.index_add_(0, tok_ids, w * ye)

        out = routed_out
        if shared_out is not None:
            out = out + shared_out

        out = self.dropout(out)
        return out.reshape(orig_shape)


class HybridAttention(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_heads: int,
        num_kv_heads: int,
        max_position_embeddings: int = 512,
        rope_theta: float = 160000.0,
        allow_mask_attention: bool = True,
        attention_dropout: float = 0.0,
        norm_eps: float = 1e-6,
        inference_window_half: int = 256,
    ):
        super().__init__()
        self.inference_window_half = int(inference_window_half or 0)
        self._band_cache = None
        assert hidden % num_heads == 0, f"hidden {hidden} % num_heads {num_heads} != 0"
        assert num_heads % num_kv_heads == 0, (
            f"num_heads {num_heads} must be divisible by num_kv_heads {num_kv_heads}"
        )

        self.hidden = hidden
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden // num_heads
        self.n_repeat = num_heads // num_kv_heads
        self.allow_mask_attention = allow_mask_attention
        self.attention_dropout = attention_dropout

        self.norm = RMSNorm(hidden, eps=norm_eps)

        self.Q_proj = nn.Linear(hidden, num_heads * self.head_dim, bias=False)
        self.K_proj = nn.Linear(hidden, num_kv_heads * self.head_dim, bias=False)
        self.V_proj = nn.Linear(hidden, num_kv_heads * self.head_dim, bias=False)
        self.O_proj = nn.Linear(hidden, hidden, bias=False)

        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = float(rope_theta)
        self._rope_cache: "Optional[tuple]" = None
        self._rope_cache_key: "Optional[tuple]" = None

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_repeat == 1:
            return x
        B, H_kv, S, D = x.shape
        return (
            x[:, :, None, :, :]
            .expand(B, H_kv, self.n_repeat, S, D)
            .reshape(B, H_kv * self.n_repeat, S, D)
        )

    def _get_rope(self, seq_len: int, device, dtype):
        max_S = max(seq_len, self.max_position_embeddings)
        key = (max_S, device, dtype)
        if self._rope_cache_key != key:
            cos, sin = _build_rope_cache(
                head_dim=self.head_dim,
                max_pos=max_S,
                theta=self.rope_theta,
                device=device,
                dtype=dtype,
            )
            self._rope_cache = (cos, sin)
            self._rope_cache_key = key
        cos, sin = self._rope_cache
        return cos[:seq_len], sin[:seq_len]

    def _fenster_aktiv(self, laenge: int) -> bool:
        h = self.inference_window_half
        return (not self.training) and h > 0 and laenge > 2 * h + 1

    def _band(self, S: int, device) -> torch.Tensor:
        key = (S, self.inference_window_half, str(device))
        if self._band_cache is None or self._band_cache[0] != key:
            i = torch.arange(S, device=device)
            self._band_cache = (key, (i[None, :] - i[:, None]).abs() <= self.inference_window_half)
        return self._band_cache[1]

    def forward_varlen(self, x_packed, cu_seqlens, max_len):
        N, H = x_packed.shape
        residual = x_packed
        x = self.norm(x_packed)
        q = self.Q_proj(x).view(N, self.num_heads, self.head_dim)
        k = self.K_proj(x).view(N, self.num_kv_heads, self.head_dim)
        v = self.V_proj(x).view(N, self.num_kv_heads, self.head_dim)

        pos = torch.arange(N, device=x.device) - torch.repeat_interleave(
            cu_seqlens[:-1], cu_seqlens[1:] - cu_seqlens[:-1])
        cos, sin = self._get_rope(int(max_len), device=x.device, dtype=x.dtype)
        cos, sin = cos[pos], sin[pos]
        q = _apply_rope(q.transpose(0, 1).unsqueeze(0), cos, sin).squeeze(0).transpose(0, 1)
        k = _apply_rope(k.transpose(0, 1).unsqueeze(0), cos, sin).squeeze(0).transpose(0, 1)

        ziel = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else q.dtype
        if ziel not in (torch.float16, torch.bfloat16):
            ziel = torch.bfloat16
        ein = q.dtype
        fenster = ((self.inference_window_half, self.inference_window_half)
                   if self._fenster_aktiv(int(max_len)) else (-1, -1))
        out = _fa_varlen(q.to(ziel), k.to(ziel), v.to(ziel),
                         cu_seqlens, cu_seqlens, int(max_len), int(max_len),
                         dropout_p=self.attention_dropout if self.training else 0.0,
                         causal=False, window_size=fenster)
        out = out.reshape(N, H).to(ein)
        return self.O_proj(out) + residual

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, H = hidden_states.shape
        residual = hidden_states
        x = self.norm(hidden_states)

        q = self.Q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.K_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.V_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = self._get_rope(S, device=q.device, dtype=q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        k = self._repeat_kv(k)
        v = self._repeat_kv(v)

        attn_mask: Optional[torch.Tensor] = None
        if attention_mask is not None:
            mask_2d = attention_mask.to(dtype=torch.bool)
            attn_mask = mask_2d[:, None, None, :].expand(B, 1, S, S).contiguous()
        if self._fenster_aktiv(S):
            band = self._band(S, q.device)[None, None]
            attn_mask = band if attn_mask is None else (attn_mask & band)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=False,
        )

        out = out.transpose(1, 2).contiguous().view(B, S, H)
        out = self.O_proj(out)

        return out + residual


class HybridLayerBlock(nn.Module):
    def __init__(
        self,
        config: "ModernBertHashMoEHybridConfig",
        layer_type: str,
        layer_idx: int,
        conv_layer_idx: Optional[int] = None,
        aux_sink: Optional[list] = None,
    ):
        super().__init__()
        layer_type = "attn_moe" if layer_type == "moe" else layer_type  # internal name
        self.layer_type = layer_type
        self.layer_idx = layer_idx

        if layer_type == "conv":
            if config.conv_dilations is not None and conv_layer_idx is not None:
                dilation = config.conv_dilations[conv_layer_idx]
            else:
                dilation = 1
            self.mod = GatedShortConv(
                hidden=config.hidden_size,
                kernel_size=config.conv_kernel_size,
                dilation=dilation,
                use_gate_norm=config.conv_use_gate_norm,
                use_inner_residual=True,
                norm_eps=config.norm_eps,
            )

        elif layer_type == "attn_moe":
            self.attention = HybridAttention(
                hidden=config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                max_position_embeddings=config.max_position_embeddings,
                rope_theta=config.rope_theta,
                allow_mask_attention=config.allow_mask_attention,
                attention_dropout=config.attention_dropout,
                norm_eps=config.norm_eps,
                inference_window_half=getattr(config, "inference_window_half", 256),
            )
            self.ffn_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
            self.ffn = HybridMoEFFN(
                hidden=config.hidden_size,
                num_routed_experts=config.num_routed_experts,
                num_shared_experts=config.num_shared_experts,
                expert_dim=config.expert_dim,
                top_k=config.top_k,
                load_balance_coef=config.load_balance_coef,
                router_z_coef=config.router_z_coef,
                activation=config.hidden_activation,
                dropout=config.mlp_dropout,
                aux_sink=aux_sink,
            )
        else:
            raise ValueError(f"Unknown layer_type: {layer_type}")

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.layer_type == "conv":
            return self.mod(x, attention_mask=attention_mask)
        elif self.layer_type == "attn_moe":
            x = self.attention(x, attention_mask=attention_mask)
            x_norm = self.ffn_norm(x)
            ffn_out = self.ffn(x_norm, attention_mask=attention_mask)
            return x + ffn_out
        else:
            raise ValueError(f"Unknown layer_type: {self.layer_type}")


_LEGACY_LAYER_TYPES = {"attn_moe": "moe"}


class ModernBertHashMoEHybridConfig(PretrainedConfig):
    model_type = "modernbert_hash_moe_hybrid"

    def __init__(
        self,
        vocab_size: int = 30002,
        hidden_size: int = 1024,
        num_hidden_layers: int = 10,
        max_position_embeddings: int = 512,
        hash_projections: int = 192,
        layer_types: Tuple[str, ...] = (
            "conv", "conv", "moe",
            "conv", "conv", "moe",
            "conv",         "moe",
            "conv",         "moe",
        ),
        conv_kernel_size: int = 3,
        conv_dilations: Optional[Tuple[int, ...]] = (1, 1, 2, 1, 1, 2),
        conv_use_gate_norm: bool = True,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 8,
        rope_theta: float = 160000.0,
        allow_mask_attention: bool = True,
        attention_dropout: float = 0.0,
        num_routed_experts: int = 8,
        num_shared_experts: int = 1,
        top_k: int = 2,
        expert_dim: int = 640,
        m_replicas: int = 2,
        load_balance_coef: float = 0.01,
        router_z_coef: float = 0.001,
        mlp_dropout: float = 0.0,
        hidden_activation: str = "gelu",
        norm_eps: float = 1e-6,
        embedding_dropout: float = 0.0,
        pad_token_id: int = 0,
        initializer_range: float = 0.02,
        disable_flash_attention: bool = True,
        inference_window_half: int = 256,
        **kwargs,
    ):
        super().__init__(pad_token_id=pad_token_id, **kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.max_position_embeddings = max_position_embeddings
        self.hash_projections = hash_projections
        # "moe" (attention + MoE FFN) is the serialized name; "attn_moe" is the legacy name, still accepted
        self.layer_types = [_LEGACY_LAYER_TYPES.get(t, t) for t in layer_types]
        self.conv_kernel_size = conv_kernel_size
        self.conv_dilations = (
            list(conv_dilations) if conv_dilations is not None else None
        )
        self.conv_use_gate_norm = conv_use_gate_norm
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.rope_theta = rope_theta
        self.allow_mask_attention = allow_mask_attention
        self.attention_dropout = attention_dropout
        self.num_routed_experts = num_routed_experts
        self.num_shared_experts = num_shared_experts
        self.top_k = top_k
        self.expert_dim = expert_dim
        self.m_replicas = m_replicas
        self.load_balance_coef = load_balance_coef
        self.router_z_coef = router_z_coef
        self.mlp_dropout = mlp_dropout
        self.hidden_activation = hidden_activation
        self.norm_eps = norm_eps
        self.embedding_dropout = embedding_dropout
        self.initializer_range = initializer_range
        self.disable_flash_attention = disable_flash_attention
        self.inference_window_half = inference_window_half

        assert len(self.layer_types) == num_hidden_layers, (
            f"len(layer_types)={len(self.layer_types)} != num_hidden_layers={num_hidden_layers}"
        )
        num_conv = sum(1 for t in self.layer_types if t == "conv")
        if self.conv_dilations is not None:
            assert len(self.conv_dilations) == num_conv, (
                f"len(conv_dilations)={len(self.conv_dilations)} != num_conv={num_conv}"
            )
        for t in self.layer_types:
            assert t in ("conv", "moe"), f"Unknown layer_type: {t}"


class ModernBertHashMoEHybridModel(PreTrainedModel):
    config_class = ModernBertHashMoEHybridConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = False
    _supports_sdpa = True
    _supports_flash_attn_2 = False
    _supports_flex_attn = False

    def __init__(self, config: ModernBertHashMoEHybridConfig):
        super().__init__(config)
        self.config = config

        self.embeddings = HashEmbedding(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            projections=config.hash_projections,
            padding_idx=config.pad_token_id,
        )
        self.emb_dropout = nn.Dropout(config.embedding_dropout)

        self._aux_loss_sink: list = []

        self.layers = nn.ModuleList()
        conv_layer_idx = 0
        for i, layer_type in enumerate(config.layer_types):
            if layer_type == "conv":
                block = HybridLayerBlock(
                    config=config,
                    layer_type=layer_type,
                    layer_idx=i,
                    conv_layer_idx=conv_layer_idx,
                    aux_sink=self._aux_loss_sink,
                )
                conv_layer_idx += 1
            else:
                block = HybridLayerBlock(
                    config=config,
                    layer_type=layer_type,
                    layer_idx=i,
                    conv_layer_idx=None,
                    aux_sink=self._aux_loss_sink,
                )
            self.layers.append(block)

        self.norm = RMSNorm(config.hidden_size, eps=config.norm_eps)

        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            _init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                _init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            _init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None and not getattr(module.weight, "_is_hf_initialized", False):
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm) or isinstance(module, RMSNorm):
            pass

    def get_input_embeddings(self) -> HashEmbedding:
        return self.embeddings

    def set_input_embeddings(self, new_embeddings: HashEmbedding) -> None:
        self.embeddings = new_embeddings

    def resize_token_embeddings(
        self, new_num_tokens: Optional[int] = None, pad_to_multiple_of=None, mean_resizing: bool = True
    ):
        if new_num_tokens is None:
            return self.embeddings
        old_num = self.embeddings.vocab_size
        if new_num_tokens == old_num:
            return self.embeddings

        new_hash = nn.Embedding(
            new_num_tokens,
            self.embeddings.projections,
            padding_idx=self.embeddings.hash_embeddings.padding_idx,
        )
        num_to_copy = min(old_num, new_num_tokens)
        new_hash.weight.data[:num_to_copy] = self.embeddings.hash_embeddings.weight.data[:num_to_copy]

        self.embeddings.hash_embeddings = new_hash
        self.embeddings.vocab_size = new_num_tokens
        self.config.vocab_size = new_num_tokens
        return self.embeddings

    _v10_entpacken = True

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        **kwargs,
    ) -> BaseModelOutput:
        if inputs_embeds is None:
            assert input_ids is not None, "either input_ids or inputs_embeds required"
            x = self.embeddings(input_ids)
        else:
            x = inputs_embeds
        x = self.emb_dropout(x)

        all_hidden_states = [x] if output_hidden_states else None

        eff_mask = attention_mask
        if (attention_mask is not None and getattr(self.config, "allow_mask_attention", True)
                and input_ids is not None and input_ids.size(1) > 1):
            q_id = getattr(self.config, "query_marker_token_id", 30000)
            is_query_row = (input_ids[:, 1] == q_id)
            if bool(is_query_row.any()):
                eff_mask = torch.where(is_query_row.unsqueeze(1),
                                       torch.ones_like(attention_mask),
                                       attention_mask)

        B_, S_ = x.shape[0], x.shape[1]
        halb = x.dtype in (torch.float16, torch.bfloat16) or (
            torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() in (torch.float16, torch.bfloat16))
        entpacken = (self._v10_entpacken and eff_mask is not None
                     and _HAT_FA2 and x.is_cuda and halb)
        pack = None
        if entpacken:
            m = eff_mask
            if m.dtype != torch.bool:
                m = m > 0
            if not bool(m.all()):
                pack = _entpacke(x, m.to(torch.int32))
        for layer in self.layers:
            if pack is not None and layer.layer_type == "attn_moe":
                xp, idx, cu, laengen = pack
                xp = layer.attention.forward_varlen(xp, cu, int(laengen.max()))
                xp = xp + layer.ffn(layer.ffn_norm(xp).unsqueeze(0)).squeeze(0)
                pack = (xp, idx, cu, laengen)
                x = None
            else:
                if pack is not None:
                    xp, idx, cu, laengen = pack
                    x = _polstere(xp, idx, B_, S_)
                    pack = None
                x = layer(x, attention_mask=eff_mask)
                if entpacken and eff_mask is not None:
                    m = eff_mask if eff_mask.dtype == torch.bool else (eff_mask > 0)
                    if not bool(m.all()):
                        pack = _entpacke(x, m.to(torch.int32))
            if output_hidden_states:
                all_hidden_states.append(
                    x if x is not None else _polstere(pack[0], pack[1], B_, S_))
        if pack is not None:
            x = _polstere(pack[0], pack[1], B_, S_)

        x = self.norm(x)
        if output_hidden_states:
            all_hidden_states[-1] = x

        if return_dict:
            return BaseModelOutput(
                last_hidden_state=x,
                hidden_states=tuple(all_hidden_states) if output_hidden_states else None,
                attentions=None,
            )
        outs = (x,)
        if output_hidden_states:
            outs = outs + (tuple(all_hidden_states),)
        return outs

    def pop_aux_losses(self) -> Optional[dict]:
        if not self._aux_loss_sink:
            return None
        n = len(self._aux_loss_sink)
        lb = sum(t[0] for t in self._aux_loss_sink) / n
        z = sum(t[1] for t in self._aux_loss_sink) / n
        shares = [float(t[2].item()) for t in self._aux_loss_sink]
        max_share_avg = sum(shares) / len(shares)
        max_share_worst = max(shares)
        self._aux_loss_sink.clear()
        return {
            "lb_loss": lb,
            "z_loss": z,
            "max_share_avg": max_share_avg,
            "max_share_worst": max_share_worst,
            "n_calls": n,
        }


try:
    from transformers import AutoConfig, AutoModel
    AutoConfig.register("modernbert_hash_moe_hybrid", ModernBertHashMoEHybridConfig)
    AutoModel.register(ModernBertHashMoEHybridConfig, ModernBertHashMoEHybridModel)
except (ValueError, ImportError):
    pass
