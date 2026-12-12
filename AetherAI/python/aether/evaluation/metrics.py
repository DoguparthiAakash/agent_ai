"""Evaluation metrics: loss, perplexity, accuracy, repetition, distinct-n."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, Sequence

import torch


def perplexity_from_loss(loss: float) -> float:
    return math.exp(min(float(loss), 50.0))


def next_token_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> tuple[int, int]:
    """Return (correct, total) over positions that are not ignored (-100)."""
    pred = logits.argmax(dim=-1)
    mask = targets != -100
    return int(((pred == targets) & mask).sum()), int(mask.sum())


def _words(text: str) -> list[str]:
    return re.findall(r"\S+", text.lower())


def repetition_rate(text: str, n: int = 3) -> float:
    """Fraction of n-grams that occur more than once."""
    words = _words(text)
    if len(words) < n:
        return 0.0
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    counts = Counter(grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / len(grams)


def distinct_n(texts: Sequence[str], n: int = 2) -> float:
    if not texts:
        return 0.0
    grams: set[tuple] = set()
    total = 0
    for text in texts:
        words = _words(text)
        for i in range(len(words) - n + 1):
            grams.add(tuple(words[i:i + n]))
        total += max(0, len(words) - n + 1)
    return len(grams) / max(1, total)


def char_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def generation_report(texts: Iterable[str], n: int = 3) -> dict:
    texts = list(texts)
    return {
        "samples": len(texts),
        "avg_chars": sum(len(t) for t in texts) / max(1, len(texts)),
        "repetition_rate": sum(repetition_rate(t, n) for t in texts) / max(1, len(texts)),
        "distinct_2": distinct_n(texts, 2),
        "distinct_3": distinct_n(texts, 3),
        "char_entropy": sum(char_entropy(t) for t in texts) / max(1, len(texts)),
    }


def tokens_per_second(tokens: int, seconds: float) -> float:
    return tokens / seconds if seconds > 0 else 0.0
