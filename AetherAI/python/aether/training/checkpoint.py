"""Training checkpoints with full resumable state."""

from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any

import torch

from ..utils import write_json

CHECKPOINT_FORMAT = 2


def _rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    try:
        import numpy as np

        state["numpy"] = np.random.get_state()
    except Exception:
        pass
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    try:
        import numpy as np

        if "numpy" in state:
            np.random.set_state(state["numpy"])
    except Exception:
        pass
    if torch.cuda.is_available() and "cuda" in state:
        try:
            torch.cuda.set_rng_state_all(state["cuda"])
        except Exception:
            pass


def save_checkpoint(path: str | Path, model: torch.nn.Module, step: int, tokens_seen: int,
                    config: dict | None = None, optimizer: torch.optim.Optimizer | None = None,
                    scheduler: Any | None = None, dataset_state: dict | None = None,
                    extra: dict | None = None, metrics: dict | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "config": config or {},
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "dataset_state": dataset_state or {},
        "rng": _rng_state(),
        "metrics": metrics or {},
        "extra": extra or {},
    }
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, p)
    meta = {
        "step": payload["step"],
        "tokens_seen": payload["tokens_seen"],
        "created_utc": payload["created_utc"],
        "metrics": payload["metrics"],
        "file": p.name,
        "bytes": p.stat().st_size,
    }
    write_json(p.with_suffix(".json"), meta)
    return p


def load_checkpoint(path: str | Path, model: torch.nn.Module | None = None,
                    optimizer: torch.optim.Optimizer | None = None, scheduler: Any | None = None,
                    map_location: str = "cpu", restore_rng: bool = False,
                    strict: bool = True) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"checkpoint not found: {p}")
    payload = torch.load(p, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError(f"{p} is not an Aether checkpoint")
    fmt = int(payload.get("format", 0))
    if fmt > CHECKPOINT_FORMAT:
        raise ValueError(f"checkpoint format {fmt} is newer than supported ({CHECKPOINT_FORMAT})")
    if model is not None:
        missing, unexpected = model.load_state_dict(payload["model"], strict=strict)
        if missing:
            raise ValueError(f"checkpoint is missing parameters: {missing[:5]}")
        if unexpected:
            raise ValueError(f"checkpoint has unexpected parameters: {unexpected[:5]}")
    if optimizer is not None and payload.get("optimizer"):
        try:
            optimizer.load_state_dict(payload["optimizer"])
        except ValueError as exc:
            raise ValueError(
                "optimizer state does not match the model parameters; "
                "retrain or restart without --resume"
            ) from exc
    if scheduler is not None and payload.get("scheduler"):
        scheduler.load_state_dict(payload["scheduler"])
    if restore_rng:
        _restore_rng_state(payload.get("rng", {}))
    return payload


def list_checkpoints(directory: str | Path) -> list[Path]:
    d = Path(directory)
    if not d.exists():
        return []
    files = [p for p in d.glob("step_*.pt")] + [p for p in d.glob("*.pt") if p.name not in ("latest.pt",)]
    return sorted(set(files), key=lambda p: p.stat().st_mtime)


def latest_checkpoint(directory: str | Path) -> Path | None:
    d = Path(directory)
    for name in ("latest.pt", "paused.pt"):
        p = d / name
        if p.exists():
            return p
    ckpts = list_checkpoints(d)
    return ckpts[-1] if ckpts else None


def resolve_resume(path: str | Path | None, directory: str | Path) -> Path | None:
    """Accept a checkpoint file, a run directory or ``latest``."""
    if path is None:
        return latest_checkpoint(directory)
    p = Path(path)
    if p.is_dir():
        return latest_checkpoint(p)
    if str(path).lower() in ("latest", "auto"):
        return latest_checkpoint(directory)
    if not p.exists():
        raise FileNotFoundError(f"resume checkpoint not found: {p}")
    return p


def checkpoint_history(directory: str | Path) -> list[dict]:
    d = Path(directory)
    history = []
    for p in sorted(d.glob("*.json")):
        if p.name in ("run_config.json", "metrics_summary.json"):
            continue
        try:
            import json

            history.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return sorted(history, key=lambda h: h.get("step", 0))
