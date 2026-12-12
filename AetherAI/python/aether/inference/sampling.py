"""Sampling strategies: greedy, temperature, top-k, top-p, repetition penalty."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch


@dataclass
class SamplingParams:
    max_new_tokens: int = 128
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    greedy: bool = False
    seed: int | None = None
    stop: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")
        if self.temperature == 0:
            self.greedy = True

    def to_dict(self) -> dict:
        return {
            "max_new_tokens": self.max_new_tokens, "temperature": self.temperature,
            "top_k": self.top_k, "top_p": self.top_p,
            "repetition_penalty": self.repetition_penalty, "greedy": self.greedy,
            "seed": self.seed, "stop": list(self.stop),
        }


def apply_repetition_penalty(logits: torch.Tensor, generated: Sequence[int],
                            penalty: float) -> torch.Tensor:
    if penalty == 1.0 or not len(generated):
        return logits
    ids = torch.as_tensor(sorted(set(int(i) for i in generated)), dtype=torch.long,
                          device=logits.device)
    values = logits.index_select(-1, ids)
    values = torch.where(values > 0, values / penalty, values * penalty)
    out = logits.clone()
    out.index_copy_(-1, ids, values)
    return out


def filter_logits(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    filtered = logits.clone()
    vocab = filtered.shape[-1]
    if top_k > 0 and top_k < vocab:
        kth = torch.topk(filtered, top_k, dim=-1).values[..., -1, None]
        filtered = torch.where(filtered < kth, torch.full_like(filtered, float("-inf")), filtered)
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(filtered, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove = cumulative - probs >= top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        filtered = torch.full_like(filtered, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    return filtered


def sample_next(logits: torch.Tensor, params: SamplingParams,
                generator: torch.Generator | None = None,
                generated: Sequence[int] | None = None) -> int:
    """Pick one token from a ``[vocab]`` logits vector."""
    logits = logits.float()
    if generated:
        logits = apply_repetition_penalty(logits, generated, params.repetition_penalty)
    if params.greedy or params.temperature == 0:
        return int(torch.argmax(logits).item())
    logits = logits / max(params.temperature, 1e-5)
    logits = filter_logits(logits, params.top_k, params.top_p)
    probs = torch.softmax(logits, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum()) <= 0:
        return int(torch.argmax(logits).item())
    idx = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(idx.item())


def make_generator(seed: int | None, device: torch.device | str = "cpu") -> torch.Generator | None:
    if seed is None:
        return None
    g = torch.Generator(device=device if str(device).startswith("cuda") else "cpu")
    g.manual_seed(int(seed))
    return g
