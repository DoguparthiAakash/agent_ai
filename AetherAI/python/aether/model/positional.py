"""Rotary positional embeddings (RoPE, Su et al. 2021).

The rotation is applied to the first and second half of each head vector
(the GPT-NeoX layout). The Rust runtime uses exactly the same layout.
"""

from __future__ import annotations

import torch


def rope_cos_sin(seq_len: int, head_dim: int, theta: float, offset: int,
                 device: torch.device | None = None,
                 dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables for positions ``offset .. offset+seq_len-1``.

    Returns tensors of shape ``[seq_len, head_dim // 2]``.
    """
    if head_dim % 2 != 0:
        raise ValueError("head_dim must be even for RoPE")
    half = head_dim // 2
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    positions = torch.arange(offset, offset + seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)  # [T, half]
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` of shape ``[B, T, H, D]`` using cos/sin ``[T, D/2]``."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    cos = cos.unsqueeze(0).unsqueeze(2)  # [1, T, 1, half]
    sin = sin.unsqueeze(0).unsqueeze(2)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RotaryEmbedding:
    """Caches RoPE tables per (length, offset, device, dtype)."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        self._cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def get(self, seq_len: int, offset: int = 0, device: torch.device | None = None,
            dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        if offset + seq_len > self.max_seq_len:
            raise ValueError(
                f"sequence length {offset + seq_len} exceeds max_seq_len {self.max_seq_len}"
            )
        key = (seq_len, offset, str(device), str(dtype))
        if key not in self._cache:
            if len(self._cache) > 32:
                self._cache.clear()
            self._cache[key] = rope_cos_sin(seq_len, self.head_dim, self.theta, offset, device, dtype)
        return self._cache[key]
