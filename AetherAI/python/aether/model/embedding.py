"""Token embedding table."""

from __future__ import annotations

import torch
from torch import nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, init_std: float = 0.02) -> None:
        super().__init__()
        self.num_embeddings = int(vocab_size)
        self.embedding_dim = int(hidden_size)
        self.weight = nn.Parameter(torch.empty(vocab_size, hidden_size))
        nn.init.normal_(self.weight, mean=0.0, std=init_std)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids must be 2-D [batch, seq], got {tuple(input_ids.shape)}")
        if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= self.num_embeddings):
            raise ValueError("input_ids contain ids outside the embedding vocabulary")
        return self.weight[input_ids]
