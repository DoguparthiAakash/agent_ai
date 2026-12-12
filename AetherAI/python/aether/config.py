"""Model configuration and presets.

Parameter counts are computed from the actual architecture, never hardcoded.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

# Preset definitions. Values are (dimensions), the parameter count is derived.
PRESETS: dict[str, dict[str, Any]] = {
    "nano": dict(
        vocab_size=4096, hidden_size=128, num_layers=4, num_heads=4, num_kv_heads=2,
        intermediate_size=512, max_seq_len=256, dropout=0.0,
    ),
    "micro": dict(
        vocab_size=8192, hidden_size=256, num_layers=8, num_heads=8, num_kv_heads=4,
        intermediate_size=1024, max_seq_len=512, dropout=0.0,
    ),
    "mini": dict(
        vocab_size=8192, hidden_size=512, num_layers=12, num_heads=8, num_kv_heads=4,
        intermediate_size=2048, max_seq_len=1024, dropout=0.0,
    ),
    "small": dict(
        vocab_size=32768, hidden_size=768, num_layers=16, num_heads=12, num_kv_heads=4,
        intermediate_size=3072, max_seq_len=2048, dropout=0.0,
    ),
    "base": dict(
        vocab_size=32768, hidden_size=1536, num_layers=24, num_heads=16, num_kv_heads=4,
        intermediate_size=6144, max_seq_len=2048, dropout=0.0,
    ),
    "large": dict(
        vocab_size=32768, hidden_size=2560, num_layers=32, num_heads=20, num_kv_heads=4,
        intermediate_size=10240, max_seq_len=4096, dropout=0.0,
    ),
}

DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "int4": 0.5}


@dataclass
class ModelConfig:
    """Architecture of a decoder-only Transformer language model."""

    vocab_size: int = 4096
    hidden_size: int = 128
    num_layers: int = 4
    num_heads: int = 4
    num_kv_heads: int = 2
    intermediate_size: int = 512
    max_seq_len: int = 256
    dropout: float = 0.0
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    init_std: float = 0.02
    dtype: str = "fp32"
    attention_bias: bool = False
    name: str = "aether-model"
    preset: str = "nano"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by num_heads ({self.num_heads})"
            )
        head_dim = self.head_dim
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for rotary embeddings")
        if self.num_kv_heads < 1 or self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be a multiple of num_kv_heads ({self.num_kv_heads})"
            )
        if self.vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (byte fallback vocabulary)")
        for name in ("num_layers", "hidden_size", "intermediate_size", "max_seq_len"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.dtype not in DTYPE_BYTES:
            raise ValueError(f"dtype must be one of {sorted(DTYPE_BYTES)}")

    # ---- derived values -------------------------------------------------

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def kv_group_size(self) -> int:
        return self.num_heads // self.num_kv_heads

    @property
    def param_bytes(self) -> float:
        return DTYPE_BYTES[self.dtype]

    def param_count_breakdown(self) -> dict[str, int]:
        h = self.hidden_size
        hd = self.head_dim
        inter = self.intermediate_size
        q_dim = self.num_heads * hd
        kv_dim = self.num_kv_heads * hd
        tok_emb = self.vocab_size * h
        bias = (q_dim + 2 * kv_dim) if self.attention_bias else 0
        attn = h * q_dim + h * kv_dim * 2 + q_dim * h + bias
        mlp = 3 * h * inter
        norms = 2 * h
        per_layer = attn + mlp + norms
        final_norm = h
        lm_head = 0 if self.tie_word_embeddings else h * self.vocab_size
        return {
            "token_embeddings": tok_emb,
            "attention_per_layer": attn,
            "mlp_per_layer": mlp,
            "norms_per_layer": norms,
            "layers_total": per_layer * self.num_layers,
            "final_norm": final_norm,
            "lm_head": lm_head,
        }

    def num_parameters(self, trainable_only: bool = True) -> int:  # noqa: ARG002
        b = self.param_count_breakdown()
        return (
            b["token_embeddings"]
            + b["layers_total"]
            + b["final_norm"]
            + b["lm_head"]
        )

    def kv_cache_bytes(self, batch_size: int = 1, seq_len: int | None = None) -> int:
        seq = seq_len or self.max_seq_len
        per_layer = 2 * self.num_kv_heads * self.head_dim * seq * batch_size * 4
        return per_layer * self.num_layers

    def estimate_resources(self, batch_size: int = 8, seq_len: int | None = None,
                           precision: str | None = None) -> dict[str, Any]:
        """Estimate memory and storage needs before training.

        Values are estimates, not measurements: weights, gradients, AdamW
        moments, activations (approximation) and the KV cache.
        """
        seq = seq_len or self.max_seq_len
        prec = precision or self.dtype
        p = self.num_parameters()
        w_bytes = p * DTYPE_BYTES[prec]
        master_bytes = p * 4  # fp32 master copy
        grad_bytes = p * DTYPE_BYTES[prec]
        adam_bytes = p * 8  # two fp32 moments
        # Activation estimate: ~12 tensors of (batch, seq, hidden) per layer plus
        # attention scores. This is a rough upper bound for the reference trainer.
        act = batch_size * seq * self.hidden_size * self.num_layers * 12 * 4
        attn_scores = batch_size * self.num_heads * seq * seq * 4 * self.num_layers
        overhead = 256 * 1024**2
        train_ram = w_bytes + master_bytes + grad_bytes + adam_bytes + act
        return {
            "parameters": p,
            "weights_bytes": int(w_bytes),
            "storage_bytes": int(w_bytes),
            "gradients_bytes": int(grad_bytes),
            "optimizer_bytes": int(adam_bytes),
            "activations_bytes": int(act + attn_scores),
            "kv_cache_bytes": int(self.kv_cache_bytes(batch_size, seq)),
            "inference_ram_bytes": int(w_bytes + self.kv_cache_bytes(batch_size, seq) + 128 * 1024**2),
            "training_ram_bytes": int(train_ram + overhead),
            "training_vram_bytes": int(w_bytes + grad_bytes + adam_bytes + act + attn_scores),
            "batch_size": batch_size,
            "seq_len": seq,
            "precision": prec,
        }

    # ---- serialization --------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        # Ignore unknown keys so older configs still load.
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ModelConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def summary(self) -> str:
        p = self.num_parameters()
        return (
            f"{self.name} [{self.preset}]  params={p:,} ({p/1e6:.2f}M)  "
            f"layers={self.num_layers} hidden={self.hidden_size} heads={self.num_heads}"
            f"/{self.num_kv_heads} kv  ffn={self.intermediate_size} ctx={self.max_seq_len} "
            f"vocab={self.vocab_size}"
        )

    def scaled_attention_estimate(self) -> float:
        return 1.0 / math.sqrt(self.head_dim)


def get_preset(preset_name: str, **overrides: Any) -> ModelConfig:
    """Build a config from a preset name, with optional overrides."""
    key = preset_name.lower()
    if key == "custom":
        base = dict(PRESETS["nano"])
        base["preset"] = "custom"
        base.update(overrides)
        return ModelConfig(**base)
    if key not in PRESETS:
        raise ValueError(f"unknown preset '{preset_name}'. Available: {', '.join(PRESETS)}, custom")
    cfg = dict(PRESETS[key])
    cfg.update(overrides)
    cfg.setdefault("preset", key)
    return ModelConfig(**cfg)


def preset_table() -> list[dict[str, Any]]:
    """Approximate parameter count for each preset, computed from the config."""
    rows = []
    for name in PRESETS:
        c = get_preset(name)
        rows.append({"preset": name, "parameters": c.num_parameters(),
                     "hidden_size": c.hidden_size, "layers": c.num_layers,
                     "context": c.max_seq_len, "vocab_size": c.vocab_size})
    return rows
