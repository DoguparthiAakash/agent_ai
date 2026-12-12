"""Memory-mapped streaming datasets for training and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np


class PackedTokenDataset:
    """Random or sequential windows over a uint32 token stream.

    The whole corpus is never loaded into RAM: every window is read from a
    memory map. The random generator state can be saved in a checkpoint, so a
    resumed run continues at the same data position.
    """

    def __init__(self, bin_path: str | Path, seq_len: int, seed: int = 1337,
                 meta_path: str | Path | None = None, name: str = "train") -> None:
        self.path = Path(bin_path)
        if not self.path.exists():
            raise FileNotFoundError(f"token file not found: {self.path}")
        if seq_len < 1:
            raise ValueError("seq_len must be positive")
        self.seq_len = int(seq_len)
        self.name = name
        self.num_tokens = self.path.stat().st_size // 4
        if self.num_tokens < self.seq_len + 1:
            raise ValueError(
                f"{self.path} holds {self.num_tokens} tokens, need at least {self.seq_len + 1}"
            )
        self._data = np.memmap(self.path, dtype=np.uint32, mode="r")
        self.meta = {}
        if meta_path is None:
            candidate = self.path.parent / "meta.json"
            if candidate.exists():
                meta_path = candidate
        if meta_path and Path(meta_path).exists():
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
            self.meta = meta.get("splits", {}).get(name, {})
        self.rng = np.random.default_rng(seed)
        self.samples_consumed = 0

    def __len__(self) -> int:
        return max(1, (self.num_tokens - 1) // self.seq_len)

    def __del__(self):
        mm = getattr(self, "_data", None)
        if mm is not None:
            try:
                del mm
            except Exception:
                pass

    # ---- batching -------------------------------------------------------

    def sample_batch(self, batch_size: int, device: str = "cpu"):
        import torch

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        max_start = self.num_tokens - self.seq_len - 1
        starts = self.rng.integers(0, max_start + 1, size=batch_size)
        x = np.stack([np.asarray(self._data[s:s + self.seq_len]) for s in starts])
        y = np.stack([np.asarray(self._data[s + 1:s + 1 + self.seq_len]) for s in starts])
        self.samples_consumed += batch_size
        return (
            torch.from_numpy(x.astype(np.int64)).to(device),
            torch.from_numpy(y.astype(np.int64)).to(device),
        )

    def sequential_batches(self, batch_size: int = 8, device: str = "cpu") -> Iterator[tuple]:
        """Deterministic non-overlapping windows, for validation or tests."""
        import torch

        starts = list(range(0, self.num_tokens - self.seq_len - 1, self.seq_len))
        for i in range(0, len(starts), batch_size):
            chunk = starts[i:i + batch_size]
            x = np.stack([np.asarray(self._data[s:s + self.seq_len]) for s in chunk])
            y = np.stack([np.asarray(self._data[s + 1:s + 1 + self.seq_len]) for s in chunk])
            yield (
                torch.from_numpy(x.astype(np.int64)).to(device),
                torch.from_numpy(y.astype(np.int64)).to(device),
            )

    # ---- state ----------------------------------------------------------

    def state_dict(self) -> dict:
        return {"samples_consumed": self.samples_consumed,
                "rng": self.rng.bit_generator.state,
                "path": self.path.name}

    def load_state_dict(self, state: dict) -> None:
        if state.get("path") and state["path"] != self.path.name:
            raise ValueError(
                f"checkpoint data position points to {state['path']}, dataset is {self.path.name}"
            )
        if "rng" in state:
            self.rng.bit_generator.state = state["rng"]
        self.samples_consumed = int(state.get("samples_consumed", 0))


def load_split(processed_or_tokenized: str | Path, split: str, seq_len: int,
               seed: int = 1337) -> PackedTokenDataset | None:
    """Find ``<split>.bin`` in a tokenized directory and open it."""
    d = Path(processed_or_tokenized)
    for candidate in (d / f"{split}.bin", d / "tokens" / f"{split}.bin"):
        if candidate.exists():
            return PackedTokenDataset(candidate, seq_len, seed=seed, name=split)
    return None
