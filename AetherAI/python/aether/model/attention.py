"""Causal grouped-query multi-head self-attention with KV caching."""

from __future__ import annotations

import math

import torch
from torch import nn

from .positional import apply_rope


class MultiHeadAttention(nn.Module):
    """Explicit multi-head attention math (no fused library attention call).

    Shapes: query ``[B, T, H*D]``; keys/values use ``KV`` heads where
    ``H % KV == 0``. Attention scores are computed with matmul and softmax so
    the implementation stays readable and matches the Rust runtime.
    """

    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int,
                 dropout: float = 0.0, bias: bool = False) -> None:
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        if num_heads % num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.group_size = num_heads // num_kv_heads
        self.dropout_p = float(dropout)

        self.q_proj = nn.Linear(hidden_size, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden_size, bias=bias)

    def _shape(self, x: torch.Tensor, heads: int) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, heads, self.head_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
                use_cache: bool = False):
        b, t, _ = x.shape
        past_len = 0 if past_kv is None else past_kv[0].shape[2]
        q = self._shape(self.q_proj(x), self.num_heads)
        k = self._shape(self.k_proj(x), self.num_kv_heads)
        v = self._shape(self.v_proj(x), self.num_kv_heads)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        q = q.transpose(1, 2)  # [B, H, T, D]
        k = k.transpose(1, 2)  # [B, KV, T, D]
        v = v.transpose(1, 2)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        key_len = k.shape[2]

        if self.group_size > 1:
            k = k.repeat_interleave(self.group_size, dim=1)
            v = v.repeat_interleave(self.group_size, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self._causal_mask(t, key_len, past_len, q.device), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        if self.training and self.dropout_p > 0:
            probs = torch.dropout(probs, self.dropout_p, train=True)
        out = torch.matmul(probs, v)  # [B, H, T, D]
        out = out.transpose(1, 2).contiguous().view(b, t, self.hidden_size)
        out = self.o_proj(out)
        present = None
        if use_cache:
            if self.group_size > 1:
                # Cache keys/values without the expanded head copies.
                shape = (b, self.num_kv_heads, self.group_size, key_len, self.head_dim)
                present = (k.reshape(shape)[:, :, 0].contiguous(),
                           v.reshape(shape)[:, :, 0].contiguous())
            else:
                present = (k, v)
        return out, present

    @staticmethod
    def _causal_mask(t: int, key_len: int, past_len: int, device: torch.device) -> torch.Tensor:
        query_pos = torch.arange(past_len, past_len + t, device=device).unsqueeze(1)
        key_pos = torch.arange(key_len, device=device).unsqueeze(0)
        return key_pos > query_pos  # True where attention is not allowed
