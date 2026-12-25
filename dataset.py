"""Packs all source files in data/ into one token stream and serves
fixed-length (block_size) random windows for training."""

import os

import numpy as np
import torch

import config
from tokenizer import Tokenizer, load as load_tokenizer, iter_corpus_text


def build_token_array() -> np.ndarray:
    """Encode the entire corpus once into a flat numpy int64 array."""
    merges, _ = load_tokenizer(config.TOKENIZER_PATH)
    tok = Tokenizer(merges)

    chunks = []
    for text in iter_corpus_text(config.DATA_DIR, config.CODE_EXTENSIONS):
        # add an EOF-style separator between files so the model learns
        # file boundaries (newline acts as a natural delimiter)
        chunks.extend(tok.encode(text))
        chunks.append(10)  # '\n'
    arr = np.array(chunks, dtype=np.int64)
    return arr


def get_batch(tokens: torch.Tensor, batch_size: int, block_size: int, device: str):
    """Random training batch of (x, y) where y is x shifted by one."""
    ix = torch.randint(len(tokens) - block_size - 1, (batch_size,))
    x = torch.stack([tokens[i:i + block_size] for i in ix])
    y = torch.stack([tokens[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


class Corpus:
    def __init__(self):
        cached = os.path.join(config.DATA_DIR, "tokens.npy")
        if os.path.exists(cached):
            arr = np.load(cached)
        else:
            arr = build_token_array()
        self.tokens = torch.from_numpy(arr.astype(np.int64))

    def __len__(self):
        return len(self.tokens)

    def batch(self, device=None):
        device = device or config.DEVICE
        return get_batch(self.tokens, config.BATCH_SIZE, config.BLOCK_SIZE, device)
