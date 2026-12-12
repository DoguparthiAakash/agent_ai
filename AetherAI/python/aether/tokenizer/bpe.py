"""A byte-level Byte Pair Encoding tokenizer, implemented from scratch."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Sequence

from .vocabulary import (
    BYTE_VOCAB_SIZE,
    SPECIAL_TOKENS,
    Vocabulary,
    pretokenize_bytes,
)

BOS = "<BOS>"
EOS = "<EOS>"
PAD = "<PAD>"
UNK = "<UNK>"


class BPETokenizer:
    """Byte-level BPE with byte fallback and special token handling.

    Encoding never fails on unseen text: every byte has an id, so any UTF-8
    string round-trips through ``decode(encode(text)) == text``.
    """

    def __init__(self, vocabulary: Vocabulary) -> None:
        self.vocab = vocabulary
        specials = sorted(vocabulary.special_tokens, key=len, reverse=True)
        self._special_re = re.compile("(" + "|".join(re.escape(s) for s in specials) + ")") if specials else None
        self._special_ids = vocabulary.special_ids
        self._ranks = vocabulary.ranks

    # ---- construction ---------------------------------------------------

    @classmethod
    def from_merges(cls, merges: Sequence[tuple[int, int]],
                    special_tokens: Sequence[str] = SPECIAL_TOKENS) -> "BPETokenizer":
        return cls(Vocabulary(merges=[(int(a), int(b)) for a, b in merges],
                              special_tokens=list(special_tokens)))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls(Vocabulary.load(path))

    @classmethod
    def from_dict(cls, data: dict) -> "BPETokenizer":
        return cls(Vocabulary.from_dict(data))

    def save(self, path: str | Path) -> None:
        self.vocab.save(path)

    def to_dict(self) -> dict:
        return self.vocab.to_dict()

    # ---- properties -----------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return self.vocab.size

    @property
    def num_merges(self) -> int:
        return self.vocab.num_merges

    def __len__(self) -> int:
        return self.vocab.size

    def token_id(self, special: str) -> int:
        return self.vocab.special_id(special)

    # ---- core -----------------------------------------------------------

    def _bpe(self, chunk: bytes) -> list[int]:
        if len(chunk) == 1:
            return [chunk[0]]
        ids = list(chunk)
        ranks = self._ranks
        while len(ids) > 1:
            best_rank: int | None = None
            best_pos = -1
            for pos in range(len(ids) - 1):
                r = ranks.get((ids[pos], ids[pos + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pos = pos
            if best_rank is None:
                break
            left, right = ids[best_pos], ids[best_pos + 1]
            new_id = BYTE_VOCAB_SIZE + best_rank
            merged: list[int] = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == left and ids[i + 1] == right:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def encode_chunks(self, data: bytes) -> list[int]:
        out: list[int] = []
        for chunk in pretokenize_bytes(data):
            out.extend(self._bpe(chunk))
        return out

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False,
               allow_special: bool = True) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("encode expects str")
        ids: list[int] = []
        if add_bos:
            ids.append(self.vocab.special_id(BOS))
        if allow_special and self._special_re is not None:
            for part in self._special_re.split(text):
                if not part:
                    continue
                sid = self._special_ids.get(part)
                if sid is not None:
                    ids.append(sid)
                else:
                    ids.extend(self.encode_chunks(part.encode("utf-8")))
        else:
            ids.extend(self.encode_chunks(text.encode("utf-8")))
        if add_eos:
            ids.append(self.vocab.special_id(EOS))
        return ids

    def encode_batch(self, texts: Iterable[str], num_workers: int | None = None,
                     show_progress: bool = False) -> list[list[int]]:
        texts = list(texts)
        if num_workers == 0 or len(texts) <= 1:
            return [self.encode(t) for t in texts]
        from concurrent.futures import ProcessPoolExecutor

        workers = num_workers or min(8, (len(texts) + 31) // 32 or 1)
        vocab_dict = self.to_dict()
        try:
            with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
                results = list(ex.map(_encode_worker, [vocab_dict] * len(texts), texts,
                                      chunksize=max(1, len(texts) // (workers * 4) or 1)))
            return results
        except Exception:
            # Process pools can fail in sandboxes; fall back to sequential work.
            return [self.encode(t) for t in texts]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        parts: list[bytes] = []
        n_special_start = BYTE_VOCAB_SIZE + self.vocab.num_merges
        for raw in ids:
            i = int(raw)
            if i < n_special_start:
                if i < 0:
                    raise ValueError(f"invalid token id {i}")
                parts.append(self.vocab.token_bytes(i))
            else:
                special = self.vocab.id_to_special(i)
                if special is None:
                    raise ValueError(f"token id {i} is out of vocabulary range")
                if not skip_special_tokens:
                    parts.append(special.encode("utf-8"))
        return b"".join(parts).decode("utf-8", errors="replace")

    def decode_batch(self, batch: Iterable[Sequence[int]], skip_special_tokens: bool = True) -> list[str]:
        return [self.decode(ids, skip_special_tokens) for ids in batch]

    # ---- analysis -------------------------------------------------------

    def tokenize_text(self, text: str) -> list[str]:
        return [self.vocab.token_text(i) for i in self.encode(text)]

    def token_counts(self, ids: Iterable[int]) -> dict[int, int]:
        return self.vocab.token_frequencies(ids)

    def top_tokens(self, ids: Iterable[int], k: int = 20) -> list[tuple[int, str, int]]:
        counts = self.token_counts(ids)
        return [(tid, self.vocab.token_text(tid), c) for tid, c in list(counts.items())[:k]]

    def export_vocabulary(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.vocab.export_vocab(), indent=2, ensure_ascii=False),
                     encoding="utf-8")


def _encode_worker(vocab_dict: dict, text: str) -> list[int]:
    return BPETokenizer.from_dict(vocab_dict).encode(text)
