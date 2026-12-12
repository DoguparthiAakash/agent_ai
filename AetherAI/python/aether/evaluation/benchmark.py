"""Reproducible benchmarks: Python inference, Rust inference, quantization."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import torch

from ..export.safetensors_io import load_model
from ..hardware import detect_hardware, resolve_device
from ..inference.engine import Generator
from ..inference.sampling import SamplingParams
from ..utils import write_json


def _peak_ram() -> int:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def benchmark_python(model_dir: str | Path, prompt: str = "Aether is",
                     max_new_tokens: int = 64, device: str = "auto", repeats: int = 3,
                     greedy: bool = True) -> dict:
    """Load time, time to first token and decode speed on one device."""
    dev = resolve_device(device)
    timings = []
    load_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model, config, tokenizer = load_model(model_dir, device=dev)
        load_times.append(time.perf_counter() - t0)
        gen = Generator(model, tokenizer, dev)
        r = gen.generate(prompt, SamplingParams(max_new_tokens=max_new_tokens, greedy=greedy))
        timings.append(r.to_dict())
    best = min(timings, key=lambda t: t["elapsed_s"])
    return {
        "backend": "python-torch",
        "device": dev,
        "load_time_s": round(min(load_times), 4),
        "prompt_tokens": best["prompt_tokens"],
        "generated_tokens": best["generated_tokens"],
        "time_to_first_token_s": best["time_to_first_token_s"],
        "elapsed_s": best["elapsed_s"],
        "tokens_per_second": best["tokens_per_second"],
        "peak_rss_bytes": _peak_ram(),
        "hardware": detect_hardware().selected_backend,
        "repeats": repeats,
    }


def find_rust_binary(root: str | Path | None = None) -> Path | None:
    root = Path(root or Path.cwd())
    for candidate in (
        root / "rust" / "target" / "release" / "aether.exe",
        root / "rust" / "target" / "release" / "aether",
        root / "rust" / "target" / "debug" / "aether.exe",
        root / "rust" / "target" / "debug" / "aether",
    ):
        if candidate.exists():
            return candidate
    return shutil.which("aether-rs") and Path(shutil.which("aether-rs")) or None


def benchmark_rust(model_dir: str | Path, prompt: str = "Aether is", max_new_tokens: int = 64,
                   binary: str | Path | None = None, root: str | Path | None = None) -> dict:
    exe = Path(binary) if binary else find_rust_binary(root)
    if exe is None or not exe.exists():
        return {"backend": "rust", "available": False,
                "reason": "Rust CLI binary not found; run cargo build --release in rust/"}
    cmd = [str(exe), "bench", "--model", str(model_dir), "--prompt", prompt,
           "--max-new-tokens", str(max_new_tokens), "--json"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        return {"backend": "rust", "available": False, "reason": proc.stderr.strip()[-800:]}
    try:
        out = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return {"backend": "rust", "available": False, "reason": "unparsable benchmark output",
                "stdout": proc.stdout[-800:]}
    out["available"] = True
    return out


def quantization_report(model_dir: str | Path, binary: str | Path | None = None,
                        root: str | Path | None = None) -> dict:
    """Measure int8/int4 error and size using the Rust quantization tool."""
    exe = Path(binary) if binary else find_rust_binary(root)
    if exe is None or not exe.exists():
        return {"available": False, "reason": "Rust CLI binary not found"}
    proc = subprocess.run([str(exe), "quantize", "--model", str(model_dir), "--analyze", "--json"],
                          capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        return {"available": False, "reason": proc.stderr.strip()[-800:]}
    try:
        return {"available": True, **json.loads(proc.stdout.strip().splitlines()[-1])}
    except Exception:
        return {"available": False, "reason": "unparsable output", "stdout": proc.stdout[-800:]}


def full_benchmark(model_dir: str | Path, prompt: str = "Once upon a time",
                   max_new_tokens: int = 32, device: str = "auto",
                   out_path: str | Path | None = None) -> dict:
    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": str(model_dir),
        "python": benchmark_python(model_dir, prompt, max_new_tokens, device),
        "rust": benchmark_rust(model_dir, prompt, max_new_tokens),
        "quantization": quantization_report(model_dir),
    }
    if out_path:
        write_json(out_path, report)
    return report
