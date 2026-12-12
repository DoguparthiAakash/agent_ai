"""Optional access to the Rust extension (``aether_native``).

Every function has a pure-Python fallback, so the framework works when the
extension is not built. ``available()`` reports the real state.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

try:  # pragma: no cover - depends on the build
    import aether_native as _native
except Exception:  # pragma: no cover
    _native = None


def available() -> bool:
    return _native is not None


def version() -> str | None:
    return getattr(_native, "__version__", None) if _native is not None else None


def hardware_info() -> dict:
    if _native is not None:
        return json.loads(_native.hardware_info())
    return {"os": "unknown", "arch": "unknown", "threads": 1, "simd": ["python-fallback"]}


def tokenize(text: str, tokenizer_path: str | Path) -> list[int]:
    if _native is not None:
        return list(_native.tokenizer_load(str(tokenizer_path)).encode(text))
    from .tokenizer.bpe import BPETokenizer

    return BPETokenizer.load(tokenizer_path).encode(text)


def decode(ids: Sequence[int], tokenizer_path: str | Path) -> str:
    if _native is not None:
        return _native.tokenizer_load(str(tokenizer_path)).decode([int(i) for i in ids])
    from .tokenizer.bpe import BPETokenizer

    return BPETokenizer.load(tokenizer_path).decode(ids)


def logits(model_dir: str | Path, tokens: Sequence[int]) -> list[float]:
    if _native is None:
        raise RuntimeError("aether_native is not built; use the Python model for logits")
    return list(_native.model_logits(str(model_dir), [int(t) for t in tokens]))


def generate(model_dir: str | Path, prompt: str, **kwargs: Any) -> dict:
    if _native is None:
        raise RuntimeError("aether_native is not built; use aether.inference.Generator")
    return json.loads(_native.generate(str(model_dir), prompt, **kwargs))


def benchmark(model_dir: str | Path, prompt: str = "Once upon a time",
              max_new_tokens: int = 32) -> dict:
    if _native is None:
        raise RuntimeError("aether_native is not built")
    return json.loads(_native.benchmark(str(model_dir), prompt, max_new_tokens))


def quantize_analyze(model_dir: str | Path, bits: int = 8, scheme: str = "group",
                     group_size: int = 128) -> dict:
    if _native is None:
        raise RuntimeError("aether_native is not built")
    return json.loads(_native.quantize_analyze(str(model_dir), bits, scheme, group_size))


def matmul(a: Sequence[float], a_shape: Sequence[int], b: Sequence[float],
           b_shape: Sequence[int]) -> tuple[list[float], list[int]]:
    if _native is not None:
        data, shape = _native.tensor_matmul(list(a), list(a_shape), list(b), list(b_shape))
        return list(data), list(shape)
    import torch

    out = torch.tensor(a).reshape(*a_shape) @ torch.tensor(b).reshape(*b_shape)
    return out.flatten().tolist(), list(out.shape)


def softmax(values: Sequence[float]) -> list[float]:
    if _native is not None:
        return list(_native.softmax(list(values)))
    import torch

    return torch.softmax(torch.tensor(list(values), dtype=torch.float32), dim=-1).tolist()


def rmsnorm(x: Sequence[float], rows: int, cols: int, weight: Sequence[float],
            eps: float = 1e-6) -> list[float]:
    if _native is not None:
        return list(_native.rmsnorm(list(x), rows, cols, list(weight), eps))
    import torch

    t = torch.tensor(list(x), dtype=torch.float32).reshape(rows, cols)
    w = torch.tensor(list(weight), dtype=torch.float32)
    return (t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps) * w).flatten().tolist()
