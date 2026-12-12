"""SafeTensors model storage and loading.

Layout of an exported model directory::

    model.safetensors   weights
    config.json         ModelConfig
    tokenizer.json      BPE merges and special tokens
    manifest.json       metadata, file hashes
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from ..config import ModelConfig
from ..model.transformer import AetherLM
from ..tokenizer.bpe import BPETokenizer

PREFIX = "model."
DTYPE_MAP = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


def export_state_dict(model: AetherLM) -> dict[str, torch.Tensor]:
    """Map module parameters to stable, documented tensor names."""
    out: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        # LoRA wrappers nest the frozen base linear; export the plain names.
        clean = name.replace(".base.", ".")
        out[f"{PREFIX}{clean}"] = tensor.detach().to("cpu").contiguous().clone()
    return out


def import_state_dict(model: AetherLM, tensors: dict[str, torch.Tensor]) -> None:
    cleaned: dict[str, torch.Tensor] = {}
    model_keys = set(model.state_dict().keys())
    lora = any(".base." in k for k in model_keys)
    for name, tensor in tensors.items():
        key = name[len(PREFIX):] if name.startswith(PREFIX) else name
        if lora and key not in model_keys:
            parts = key.split(".")
            # Insert ".base" before the final ".weight" for wrapped linears.
            if len(parts) >= 2:
                key = ".".join(parts[:-1] + ["base", parts[-1]])
        cleaned[key] = tensor
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if missing:
        raise ValueError(f"missing weights when loading model: {sorted(missing)[:8]}")
    if unexpected:
        raise ValueError(f"unexpected weights: {sorted(unexpected)[:8]}")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_model(model: AetherLM, config: ModelConfig, output_dir: str | Path,
               tokenizer: BPETokenizer | str | Path | None = None,
               extra_manifest: dict | None = None) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights_path = out / "model.safetensors"
    state = export_state_dict(model)
    save_file(state, str(weights_path), metadata={"format": "aether-safetensors", "version": "1"})
    config.save(out / "config.json")
    tokenizer_written = None
    if tokenizer is not None:
        if isinstance(tokenizer, (str, Path)):
            tokenizer = BPETokenizer.load(tokenizer)
        tokenizer.save(out / "tokenizer.json")
        tokenizer_written = "tokenizer.json"
    manifest = {
        "format": "aether-model",
        "version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "parameters": config.num_parameters(),
        "weights_file": weights_path.name,
        "weights_sha256": sha256_file(weights_path),
        "weights_bytes": weights_path.stat().st_size,
        "config": "config.json",
        "tokenizer": tokenizer_written,
        "precision": config.dtype,
        **(extra_manifest or {}),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_weights(path: str | Path) -> dict[str, torch.Tensor]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"weights not found: {p}")
    return load_file(str(p), device="cpu")


def load_model(model_dir: str | Path, device: str | torch.device = "cpu",
               dtype: str | torch.dtype | None = None,
               verify: bool = True) -> tuple[AetherLM, ModelConfig, BPETokenizer | None]:
    d = Path(model_dir)
    cfg_path = d / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json missing in {d}")
    config = ModelConfig.load(cfg_path)
    weights_path = d / "model.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(f"model.safetensors missing in {d}")
    manifest_path = d / "manifest.json"
    if verify and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest.get("weights_sha256")
        if expected and sha256_file(weights_path) != expected:
            raise ValueError("model weights failed the integrity check (sha256 mismatch)")
    model = AetherLM(config)
    import_state_dict(model, load_weights(weights_path))
    target_dtype: torch.dtype
    if isinstance(dtype, torch.dtype):
        target_dtype = dtype
    else:
        target_dtype = DTYPE_MAP.get((dtype or config.dtype).lower(), torch.float32)
    if target_dtype != torch.float32:
        model = model.to(target_dtype)
    model = model.to(device)
    model.eval()
    tokenizer = None
    tok_path = d / "tokenizer.json"
    if tok_path.exists():
        tokenizer = BPETokenizer.load(tok_path)
    return model, config, tokenizer


def inspect_model(model_dir: str | Path) -> dict[str, Any]:
    d = Path(model_dir)
    config = ModelConfig.load(d / "config.json")
    manifest_path = d / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    info: dict[str, Any] = {"path": str(d), "config": config.to_dict(),
                            "parameters": config.num_parameters(), "manifest": manifest}
    tok = d / "tokenizer.json"
    if tok.exists():
        t = BPETokenizer.load(tok)
        info["tokenizer"] = {"vocab_size": t.vocab_size, "merges": t.num_merges}
    weights = d / "model.safetensors"
    if weights.exists():
        info["weights_bytes"] = weights.stat().st_size
        try:
            from safetensors import safe_open

            with safe_open(str(weights), framework="pt") as f:
                info["tensors"] = len(f.keys())
                info["dtype"] = (list(f.keys()) and str(f.get_tensor(list(f.keys())[0]).dtype))
        except Exception as exc:
            info["tensor_error"] = str(exc)
    return info


def convert_dtype(src_dir: str | Path, dst_dir: str | Path, dtype: str) -> dict:
    """Cast weights to fp32/fp16/bf16 (storage conversion, not quantization)."""
    model, config, tokenizer = load_model(src_dir, dtype="fp32")
    target = DTYPE_MAP.get(dtype.lower())
    if target is None:
        raise ValueError(f"unsupported dtype {dtype}")
    model = model.to(target)
    new_cfg = ModelConfig.from_dict({**config.to_dict(), "dtype": dtype})
    return save_model(model, new_cfg, dst_dir, tokenizer)
