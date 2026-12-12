"""LoRA and optional QLoRA fine-tuning utilities."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """Frozen base linear plus a low-rank trainable update.

    ``y = W x + (alpha / r) * B A x``
    ``B`` is initialized to zeros so the model starts unchanged.
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0,
                 dropout: float = 0.0) -> None:
        super().__init__()
        if r < 1:
            raise ValueError("LoRA rank must be >= 1")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = self.lora_dropout(x) @ self.lora_a.t() @ self.lora_b.t()
        return self.base(x) + update * self.scaling

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        return self.base.weight + (self.lora_b @ self.lora_a) * self.scaling


@dataclass
class LoRAConfig:
    r: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    targets: tuple[str, ...] = DEFAULT_TARGETS

    def to_dict(self) -> dict:
        return {"r": self.r, "alpha": self.alpha, "dropout": self.dropout,
                "targets": list(self.targets)}


def _parent_and_name(model: nn.Module, full_name: str) -> tuple[nn.Module, str]:
    parts = full_name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def apply_lora(model: nn.Module, cfg: LoRAConfig | None = None) -> int:
    """Replace target linears with LoRA wrappers. Returns wrapped count."""
    cfg = cfg or LoRAConfig()
    targets = tuple(t for t in cfg.targets)
    to_wrap = [
        (name, module) for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and any(name.endswith(t) for t in targets)
    ]
    for name, module in to_wrap:
        parent, attr = _parent_and_name(model, name)
        setattr(parent, attr, LoRALinear(module, cfg.r, cfg.alpha, cfg.dropout))
    return len(to_wrap)


def mark_only_lora_as_trainable(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        param.requires_grad = "lora_" in name


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for n, p in model.named_parameters() if "lora_" in n]


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}


def save_adapter(model: nn.Module, path: str | Path, cfg: LoRAConfig | None = None,
                 meta: dict | None = None) -> dict:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "aether-lora",
        "version": 1,
        "config": (cfg or LoRAConfig()).to_dict(),
        "weights": lora_state_dict(model),
        "meta": meta or {},
    }
    torch.save(payload, p)
    return {"path": str(p), "bytes": p.stat().st_size,
            "tensors": len(payload["weights"]),
            "parameters": int(sum(v.numel() for v in payload["weights"].values()))}


def load_adapter(model: nn.Module, path: str | Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "aether-lora":
        raise ValueError(f"{path} is not an Aether LoRA adapter")
    cfg_dict = payload.get("config", {})
    cfg = LoRAConfig(r=cfg_dict.get("r", 8), alpha=cfg_dict.get("alpha", 16.0),
                     dropout=cfg_dict.get("dropout", 0.0),
                     targets=tuple(cfg_dict.get("targets", DEFAULT_TARGETS)))
    apply_lora(model, cfg)
    missing, unexpected = model.load_state_dict(payload["weights"], strict=False)
    if any("lora_" in k for k in missing):
        raise ValueError(f"adapter is missing weights: {sorted(missing)[:5]}")
    return payload


@torch.no_grad()
def merge_lora(model: nn.Module) -> int:
    """Fold LoRA updates into plain Linear layers, in place."""
    merged = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, LoRALinear):
            continue
        parent, attr = _parent_and_name(model, name)
        new_layer = nn.Linear(module.base.in_features, module.base.out_features,
                              bias=module.base.bias is not None)
        new_layer.weight.copy_(module.merged_weight())
        if module.base.bias is not None:
            new_layer.bias.copy_(module.base.bias)
        setattr(parent, attr, new_layer)
        merged += 1
    return merged


def lora_summary(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    lora = sum(p.numel() for p in lora_parameters(model))
    return {"total_parameters": total, "lora_parameters": lora,
            "trainable_fraction": lora / max(1, total)}


def load_qlora_model(model_dir: str | Path, device: str = "auto"):
    """4-bit NF4 loading via bitsandbytes (optional dependency).

    QLoRA quantizes the frozen base weights and trains LoRA adapters on top.
    bitsandbytes is not a hard dependency; without it this raises a clear
    error instead of silently training in full precision.
    """
    try:
        import bitsandbytes  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "QLoRA needs bitsandbytes: pip install bitsandbytes. "
            "Use --finetune lora for full-precision LoRA instead."
        ) from exc
    from ..export.safetensors_io import load_model
    from ..hardware import resolve_device

    dev = resolve_device(device)
    model, config, tokenizer = load_model(model_dir, device="cpu")
    # Quantizing nn.Linear modules to 4-bit is bitsandbytes-version specific;
    # keep this path explicit and fail loudly rather than produce bad weights.
    try:
        import bitsandbytes.nn as bnn
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("bitsandbytes 4-bit modules are unavailable") from exc
    replaced = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear):
            parent, attr = _parent_and_name(model, name)
            new = bnn.Linear4bit(module.in_features, module.out_features,
                                 bias=module.bias is not None,
                                 quant_type="nf4", compute_dtype=torch.bfloat16)
            with torch.no_grad():
                new.weight.copy_(module.weight)
                if module.bias is not None:
                    new.bias.copy_(module.bias)
            setattr(parent, attr, new)
            replaced += 1
    model.to(dev)
    return model, config, tokenizer, {"quantization": "nf4", "layers_replaced": replaced}
