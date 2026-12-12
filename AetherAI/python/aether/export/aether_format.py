"""The native ``.aether`` container: header, metadata, weights, checksum.

Layout (little endian)::

    magic       8 bytes  b"AETHERAI"
    version     u32      1
    header_len  u64
    header      JSON     config, tokenizer, tensors, quantization
    data        bytes    raw little-endian tensors
    checksum    32 bytes sha256 of everything before it

Nothing is unpickled. Tensor metadata is validated before any buffer is
dereferenced, so a corrupted or hostile file fails closed.
"""

from __future__ import annotations

import hashlib
import json
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import ModelConfig
from ..model.transformer import AetherLM
from ..tokenizer.bpe import BPETokenizer
from .safetensors_io import export_state_dict, import_state_dict

MAGIC = b"AETHERAI"
VERSION = 1
CHECKSUM_BYTES = 32
NUMPY_TO_TORCH = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "int32": torch.int32,
}
TORCH_TO_NUMPY = {
    torch.float32: np.float32,
    torch.float16: np.float16,
    torch.bfloat16: np.uint16,  # stored as raw bits
    torch.int8: np.int8,
    torch.uint8: np.uint8,
    torch.int32: np.int32,
}


class AetherFormatError(ValueError):
    """Raised for corrupted, truncated or unsupported containers."""


def _torch_to_numpy(t: torch.Tensor) -> np.ndarray:
    if t.dtype == torch.bfloat16:
        arr = t.detach().cpu().contiguous().view(torch.int16).numpy().view(np.uint16)
        return arr
    return t.detach().cpu().contiguous().numpy()


def _numpy_to_torch(arr: np.ndarray, dtype: str) -> torch.Tensor:
    t = torch.from_numpy(arr.copy())
    if dtype == "bfloat16":
        return t.view(torch.bfloat16)
    return t


def save_aether(path: str | Path, state: dict[str, torch.Tensor], config: ModelConfig,
                tokenizer: BPETokenizer | None = None,
                quantization: dict | None = None) -> dict:
    tensors = []
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(state):
        t = state[name].detach().cpu().contiguous()
        arr = _torch_to_numpy(t)
        raw = arr.tobytes(order="C")
        tensors.append({
            "name": name,
            "dtype": str(t.dtype).replace("torch.", ""),
            "shape": list(t.shape),
            "offset": offset,
            "nbytes": len(raw),
        })
        chunks.append(raw)
        offset += len(raw)
    header = {
        "format": "aether",
        "format_version": VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": config.to_dict(),
        "tokenizer": tokenizer.to_dict() if tokenizer is not None else None,
        "tensors": tensors,
        "quantization": quantization or {"scheme": "none", "dtype": config.dtype},
        "data_bytes": offset,
        "checksum": "sha256",
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", VERSION))
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)
        f.seek(0)
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
        f.write(digest.digest())
    return {"path": str(out), "bytes": out.stat().st_size, "parameters": config.num_parameters(),
            "checksum": hashlib.sha256(out.read_bytes()[: -CHECKSUM_BYTES]).hexdigest()}


def read_header(path: str | Path) -> dict:
    """Read and validate the header only (used by the Rust runtime too)."""
    p = Path(path)
    size = p.stat().st_size
    with open(p, "rb") as f:
        magic = f.read(8)
        if magic != MAGIC:
            raise AetherFormatError("not an Aether model file (bad magic bytes)")
        version_raw = f.read(4)
        if len(version_raw) != 4:
            raise AetherFormatError("truncated file header")
        version = struct.unpack("<I", version_raw)[0]
        if version != VERSION:
            raise AetherFormatError(f"unsupported format version {version} (supported: {VERSION})")
        len_raw = f.read(8)
        if len(len_raw) != 8:
            raise AetherFormatError("truncated file header")
        header_len = struct.unpack("<Q", len_raw)[0]
        if header_len == 0 or header_len > 64 * 1024 * 1024 or header_len > size:
            raise AetherFormatError("invalid header length")
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise AetherFormatError("truncated header")
        try:
            header = json.loads(header_bytes.decode("utf-8"))
        except Exception as exc:
            raise AetherFormatError("header is not valid JSON") from exc
        if header.get("format") != "aether":
            raise AetherFormatError("unexpected header format")
        header["_data_offset"] = 8 + 4 + 8 + header_len
        header["_header_len"] = header_len
        header["_file_size"] = size
        return header


def load_aether(path: str | Path, verify: bool = True) -> dict[str, Any]:
    p = Path(path)
    header = read_header(p)
    data_offset = header["_data_offset"]
    data_len = int(header.get("data_bytes", -1))
    expected_size = data_offset + data_len + CHECKSUM_BYTES
    if data_len < 0 or expected_size != header["_file_size"]:
        raise AetherFormatError("file size does not match the header (corrupted or truncated)")

    if verify:
        with open(p, "rb") as f:
            f.seek(expected_size - CHECKSUM_BYTES)
            stored = f.read(CHECKSUM_BYTES)
            f.seek(0)
            digest = hashlib.sha256()
            remaining = expected_size - CHECKSUM_BYTES
            while remaining > 0:
                block = f.read(min(1024 * 1024, remaining))
                if not block:
                    raise AetherFormatError("unexpected end of file")
                digest.update(block)
                remaining -= len(block)
        if digest.digest() != stored:
            raise AetherFormatError("checksum mismatch (corrupted file)")

    seen_offsets = set()
    state: dict[str, torch.Tensor] = {}
    with open(p, "rb") as f:
        for meta in header.get("tensors", []):
            try:
                name = meta["name"]
                dtype = meta["dtype"]
                shape = tuple(int(d) for d in meta["shape"])
                offset = int(meta["offset"])
                nbytes = int(meta["nbytes"])
            except (KeyError, TypeError, ValueError) as exc:
                raise AetherFormatError("invalid tensor metadata") from exc
            if dtype not in NUMPY_TO_TORCH:
                raise AetherFormatError(f"unsupported tensor dtype {dtype}")
            count = int(np.prod(shape)) if shape else 1
            itemsize = np.dtype(TORCH_TO_NUMPY[NUMPY_TO_TORCH[dtype]]).itemsize
            if count * itemsize != nbytes:
                raise AetherFormatError(f"tensor {name} has inconsistent size metadata")
            if offset < 0 or offset + nbytes > data_len:
                raise AetherFormatError(f"tensor {name} lies outside the data section")
            if offset in seen_offsets:
                raise AetherFormatError(f"tensor {name} overlaps another tensor")
            seen_offsets.add(offset)
            f.seek(data_offset + offset)
            buf = f.read(nbytes)
            if len(buf) != nbytes:
                raise AetherFormatError(f"tensor {name} is truncated")
            arr = np.frombuffer(buf, dtype=TORCH_TO_NUMPY[NUMPY_TO_TORCH[dtype]]).reshape(shape)
            state[name] = _numpy_to_torch(arr, dtype)
    return {
        "header": {k: v for k, v in header.items() if not k.startswith("_")},
        "config": ModelConfig.from_dict(header["config"]),
        "tokenizer": BPETokenizer.from_dict(header["tokenizer"]) if header.get("tokenizer") else None,
        "state_dict": state,
    }


def aether_from_model_dir(model_dir: str | Path, out_path: str | Path,
                          quantization: dict | None = None) -> dict:
    from .safetensors_io import load_model

    model, config, tokenizer = load_model(model_dir, verify=False)
    state = export_state_dict(model)
    return save_aether(out_path, state, config, tokenizer, quantization)


def model_dir_from_aether(aether_path: str | Path, out_dir: str | Path) -> dict:
    from .safetensors_io import save_model

    obj = load_aether(aether_path)
    model = AetherLM(obj["config"])
    import_state_dict(model, obj["state_dict"])
    return save_model(model, obj["config"], out_dir, obj["tokenizer"])
