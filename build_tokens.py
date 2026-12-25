"""Build tokens.npy from data/input.txt using the trained BPE tokenizer.

Uses a vectorized numpy merge application (merges applied once each, in
learned order — equivalent to greedy BPE by rank).
"""

import numpy as np

import config
from tokenizer import load as load_tokenizer


def encode_vectorized(arr: np.ndarray, merges: dict) -> np.ndarray:
    """Apply each BPE merge once, in learned (ascending id) order."""
    arr = arr.astype(np.int32)
    for (a, b), idx in sorted(merges.items(), key=lambda kv: kv[1]):
        if len(arr) < 2:
            break
        pos = np.flatnonzero((arr[:-1] == a) & (arr[1:] == b))
        if len(pos) == 0:
            continue
        keep = np.ones(len(arr), dtype=bool)
        keep[pos + 1] = False
        cum = np.concatenate(([0], np.cumsum(keep)))  # kept elements before index i
        new_pos = cum[pos]                            # merged token's new position
        arr = arr[keep].copy()
        arr[new_pos] = idx
    return arr


def main():
    merges, vocab_size = load_tokenizer(config.TOKENIZER_PATH)
    print(f"vocab size: {vocab_size}")

    with open("data/input.txt", "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    text = text[:3_000_000]  # cap corpus for CPU-time budget
    print(f"corpus chars: {len(text):,}")

    raw = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int32)
    print(f"raw bytes: {len(raw):,}")
    tokens = encode_vectorized(raw, merges)
    print(f"tokens after BPE: {len(tokens):,}")

    np.save("data/tokens.npy", tokens.astype(np.int64))
    print("saved data/tokens.npy")


if __name__ == "__main__":
    main()
