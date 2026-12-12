"""Byte-level BPE vocabulary shared by the Python and Rust implementations.

Token id layout (identical in both languages):

* ids ``0..255``            raw bytes (byte fallback alphabet)
* ids ``256..256+M-1``      learned BPE merges, in training order
* ids after the merges      special tokens, in the fixed order below
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

SPECIAL_TOKENS: tuple[str, ...] = (
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<UNK>",
    "<SYSTEM>",
    "<USER>",
    "<ASSISTANT>",
)
BYTE_VOCAB_SIZE = 256
FORMAT_VERSION = 1

# Byte classes for the deterministic pre-tokenizer. Consecutive bytes of the
# same class form one pre-token; this keeps merges from crossing word
# boundaries and is trivial to reproduce in any language.
CLS_SPACE = 0
CLS_NEWLINE = 1
CLS_LETTER = 2
CLS_DIGIT = 3
CLS_OTHER = 4


def byte_class(b: int) -> int:
    if b == 0x20 or b == 0x09 or b == 0x0B or b == 0x0C:
        return CLS_SPACE
    if b == 0x0A or b == 0x0D:
        return CLS_NEWLINE
    if 0x41 <= b <= 0x5A or 0x61 <= b <= 0x7A:
        return CLS_LETTER
    if 0x30 <= b <= 0x39:
        return CLS_DIGIT
    return CLS_OTHER


def pretokenize_bytes(data: bytes) -> list[bytes]:
    """Split bytes into runs of one byte class. Deterministic and simple."""
    chunks: list[bytes] = []
    if not data:
        return chunks
    start = 0
    current = byte_class(data[0])
    for i in range(1, len(data)):
        c = byte_class(data[i])
        if c != current:
            chunks.append(data[start:i])
            start = i
            current = c
    chunks.append(data[start:])
    return chunks


def pretokenize(text: str) -> list[bytes]:
    return pretokenize_bytes(text.encode("utf-8"))


@dataclass
class Vocabulary:
    """Merge list plus special tokens. Derives every id deterministically."""

    merges: list[tuple[int, int]] = field(default_factory=list)
    special_tokens: list[str] = field(default_factory=lambda: list(SPECIAL_TOKENS))
    version: int = FORMAT_VERSION

    def __post_init__(self) -> None:
        self.merges = [(int(a), int(b)) for a, b in self.merges]
        self._rebuild()

    def _rebuild(self) -> None:
        self._ranks: dict[tuple[int, int], int] = {}
        self._token_bytes: list[bytes] = [bytes([i]) for i in range(BYTE_VOCAB_SIZE)]
        for rank, (left, right) in enumerate(self.merges):
            if left >= len(self._token_bytes) or right >= len(self._token_bytes):
                raise ValueError(
                    f"merge {rank} refers to unknown tokens ({left}, {right})"
                )
            if (left, right) in self._ranks:
                raise ValueError(f"duplicate merge {rank}: ({left}, {right})")
            self._ranks[(left, right)] = rank
            self._token_bytes.append(self._token_bytes[left] + self._token_bytes[right])
        self._special_ids = {
            tok: len(self._token_bytes) + i for i, tok in enumerate(self.special_tokens)
        }

    # ---- properties -----------------------------------------------------

    @property
    def ranks(self) -> dict[tuple[int, int], int]:
        return self._ranks

    @property
    def num_merges(self) -> int:
        return len(self.merges)

    @property
    def base_size(self) -> int:
        return BYTE_VOCAB_SIZE

    @property
    def size(self) -> int:
        return len(self._token_bytes) + len(self.special_tokens)

    @property
    def special_ids(self) -> dict[str, int]:
        return dict(self._special_ids)

    def token_bytes(self, token_id: int) -> bytes:
        if 0 <= token_id < len(self._token_bytes):
            return self._token_bytes[token_id]
        raise ValueError(f"token id {token_id} is a special token or out of range")

    def id_to_special(self, token_id: int) -> str | None:
        for tok, tid in self._special_ids.items():
            if tid == token_id:
                return tok
        return None

    def special_id(self, token: str) -> int:
        if token not in self._special_ids:
            raise KeyError(f"unknown special token {token!r}")
        return self._special_ids[token]

    def token_frequencies(self, ids: Iterable[int]) -> dict[int, int]:
        counts: dict[int, int] = {}
        for i in ids:
            counts[int(i)] = counts.get(int(i), 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))

    def token_text(self, token_id: int) -> str:
        if token_id in range(len(self._token_bytes)):
            return self._token_bytes[token_id].decode("utf-8", errors="replace")
        special = self.id_to_special(token_id)
        return special if special is not None else ""

    # ---- serialization ---------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "format": "aether-bpe",
            "version": self.version,
            "merges": [[a, b] for a, b in self.merges],
            "special_tokens": list(self.special_tokens),
            "byte_fallback": True,
            "vocab_size": self.size,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Vocabulary":
        if data.get("format") not in (None, "aether-bpe"):
            raise ValueError(f"unsupported tokenizer format: {data.get('format')!r}")
        version = int(data.get("version", FORMAT_VERSION))
        if version > FORMAT_VERSION:
            raise ValueError(f"unsupported tokenizer version {version}")
        merges = data.get("merges")
        if not isinstance(merges, list):
            raise ValueError("tokenizer file has no merge list")
        parsed: list[tuple[int, int]] = []
        for m in merges:
            if not (isinstance(m, list) and len(m) == 2):
                raise ValueError(f"invalid merge entry: {m!r}")
            a, b = int(m[0]), int(m[1])
            if not (0 <= a < BYTE_VOCAB_SIZE + len(parsed)) or not (0 <= b < BYTE_VOCAB_SIZE + len(parsed)):
                raise ValueError(f"merge references token that does not exist yet: {m!r}")
            parsed.append((a, b))
        specials = data.get("special_tokens", list(SPECIAL_TOKENS))
        if not all(isinstance(s, str) for s in specials):
            raise ValueError("special_tokens must be strings")
        vocab = cls(merges=parsed, special_tokens=list(specials), version=version)
        stated = data.get("vocab_size")
        if stated is not None and int(stated) != vocab.size:
            raise ValueError(
                f"tokenizer vocab_size mismatch: file says {stated}, derived {vocab.size}"
            )
        return vocab

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def export_vocab(self) -> list[dict]:
        """Human-readable vocabulary export for inspection."""
        return [
            {"id": i, "token": self.token_text(i), "bytes": list(self.token_bytes(i))}
            for i in range(len(self._token_bytes))
        ] + [
            {"id": tid, "token": f"<special:{tok}>", "bytes": []}
            for tok, tid in self._special_ids.items()
        ]


def load_vocabulary(path: str | Path) -> Vocabulary:
    return Vocabulary.load(path)


def merge_specials(tokens: Sequence[str]) -> list[str]:
    return list(tokens)
