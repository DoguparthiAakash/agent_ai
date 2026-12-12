"""Decoder-only Transformer language model, built from explicit primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from ..config import ModelConfig
from .attention import MultiHeadAttention
from .embedding import TokenEmbedding
from .feedforward import SwiGLU
from .normalization import RMSNorm
from .positional import RotaryEmbedding


@dataclass
class ModelOutput:
    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    kv_caches: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = MultiHeadAttention(
            cfg.hidden_size, cfg.num_heads, cfg.num_kv_heads, cfg.dropout, cfg.attention_bias
        )
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg.hidden_size, cfg.intermediate_size, cfg.dropout, bias=False)
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

    def forward(self, x, cos, sin, past_kv=None, use_cache=False):
        attn_out, present = self.self_attn(
            self.input_layernorm(x), cos, sin, past_kv=past_kv, use_cache=use_cache
        )
        x = x + self.dropout(attn_out)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, present


class AetherLM(nn.Module):
    """A randomly initialized decoder-only Transformer.

    Weight tying, RMSNorm, RoPE, grouped-query attention, SwiGLU and
    next-token cross-entropy are all implemented here explicitly.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.embed_tokens = TokenEmbedding(config.vocab_size, config.hidden_size, config.init_std)
        self.layers = nn.ModuleList(TransformerBlock(config) for _ in range(config.num_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head: Optional[nn.Linear] = None
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            self.lm_head.weight.data.normal_(0.0, config.init_std)
        self.rotary = RotaryEmbedding(config.head_dim, config.max_seq_len, config.rope_theta)
        self.apply(self._init_weights)
        self._reinit_output_scaled()

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.init_std
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, TokenEmbedding):
            pass  # already initialized in its constructor

    def _reinit_output_scaled(self) -> None:
        # Scale residual output projections down by 1/sqrt(2*L) for stable
        # deep training (GPT-2 style init).
        factor = 1.0 / (2 * self.config.num_layers) ** 0.5
        for layer in self.layers:
            nn.init.normal_(layer.self_attn.o_proj.weight, 0.0, self.config.init_std * factor)
            nn.init.normal_(layer.mlp.down_proj.weight, 0.0, self.config.init_std * factor)

    # ---- properties -----------------------------------------------------

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def output_weight(self) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head.weight
        return self.embed_tokens.weight

    # ---- forward --------------------------------------------------------

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None,
                kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
                position_offset: int = 0, use_cache: bool = False) -> ModelOutput:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape [batch, seq]")
        batch, seq = input_ids.shape
        if seq == 0:
            raise ValueError("sequence must contain at least one token")
        past_len = 0
        if kv_caches:
            if len(kv_caches) != len(self.layers):
                raise ValueError("kv cache count does not match layer count")
            past_len = kv_caches[0][0].shape[2]
        if position_offset != past_len:
            position_offset = past_len
        if position_offset + seq > self.config.max_seq_len:
            raise ValueError(
                f"context overflow: {position_offset} past + {seq} new tokens > "
                f"max_seq_len {self.config.max_seq_len}"
            )

        cos, sin = self.rotary.get(seq, position_offset, input_ids.device, torch.float32)
        x = self.embed_tokens(input_ids)
        if self.training and self.config.dropout > 0:
            x = torch.dropout(x, self.config.dropout, train=True)

        presents: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, layer in enumerate(self.layers):
            past = kv_caches[i] if kv_caches else None
            x, present = layer(x, cos, sin, past_kv=past, use_cache=use_cache)
            if use_cache and present is not None:
                presents.append(present)

        x = self.norm(x)
        logits = F.linear(x, self.output_weight())
        loss = None
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError("targets must have the same shape as input_ids")
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return ModelOutput(logits=logits, loss=loss, kv_caches=presents if use_cache else None)

    # ---- helpers --------------------------------------------------------

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.eval()
        out = self.forward(input_ids).logits
        self.train(was_training)
        return out

    def parameter_breakdown(self) -> dict[str, int]:
        groups: dict[str, int] = {}
        for name, p in self.named_parameters():
            key = name.split(".")[0]
            groups[key] = groups.get(key, 0) + p.numel()
        return groups


def create_model(config: ModelConfig, seed: int | None = None,
                 device: str | torch.device = "cpu", dtype: torch.dtype | None = None) -> AetherLM:
    from ..utils import set_seed

    if seed is not None:
        set_seed(seed)
    model = AetherLM(config)
    if dtype is not None:
        model = model.to(dtype)
    return model.to(device)
