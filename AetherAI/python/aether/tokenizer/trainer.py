"""Train a byte-level BPE vocabulary from raw text."""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

from .bpe import BPETokenizer
from .vocabulary import BYTE_VOCAB_SIZE, SPECIAL_TOKENS, Vocabulary, pretokenize_bytes


class BPETrainer:
    """Incremental byte-pair-encoding trainer.

    Pair statistics are updated only for the words touched by the latest
    merge, so training stays close to linear in corpus size for the small
    vocabularies this project targets.
    """

    def __init__(self, vocab_size: int = 4096, min_frequency: int = 2,
                 special_tokens: Sequence[str] = SPECIAL_TOKENS,
                 verbose: bool = True) -> None:
        if vocab_size <= BYTE_VOCAB_SIZE + len(special_tokens):
            raise ValueError(
                f"vocab_size must be greater than {BYTE_VOCAB_SIZE + len(special_tokens)}"
            )
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.special_tokens = list(special_tokens)
        self.verbose = verbose
        self.report: dict = {}

    # ---- data collection ------------------------------------------------

    def _count_pretokens(self, texts: Iterable[str]) -> Counter:
        counts: Counter = Counter()
        for text in texts:
            if not text:
                continue
            for chunk in pretokenize_bytes(text.encode("utf-8")):
                counts[chunk] += 1
        return counts

    # ---- training -------------------------------------------------------

    def train(self, texts: Iterable[str]) -> BPETokenizer:
        start = time.perf_counter()
        pretokens = self._count_pretokens(texts)
        if not pretokens:
            raise ValueError("no training text found")

        words: list[list[int]] = []
        freqs: list[int] = []
        for chunk, count in pretokens.most_common():
            words.append(list(chunk))
            freqs.append(count)

        target_merges = self.vocab_size - BYTE_VOCAB_SIZE - len(self.special_tokens)
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for idx, word in enumerate(words):
            f = freqs[idx]
            for pos in range(len(word) - 1):
                pair = (word[pos], word[pos + 1])
                pair_counts[pair] += f
                where[pair].add(idx)

        merges: list[tuple[int, int]] = []
        while len(merges) < target_merges:
            if not pair_counts:
                break
            # Highest count wins; ties break on the smallest token id pair,
            # which makes training fully deterministic.
            best = max(pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            (left, right), count = best
            if count < self.min_frequency:
                break
            new_id = BYTE_VOCAB_SIZE + len(merges)
            merges.append((left, right))
            affected = where.pop((left, right), set())
            for idx in affected:
                word = words[idx]
                f = freqs[idx]
                for pos in range(len(word) - 1):
                    pair = (word[pos], word[pos + 1])
                    pair_counts[pair] -= f
                    if pair_counts[pair] <= 0:
                        pair_counts.pop(pair, None)
                    s = where.get(pair)
                    if s is not None:
                        s.discard(idx)
                merged: list[int] = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == left and word[i + 1] == right:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(word[i])
                        i += 1
                words[idx] = merged
                for pos in range(len(merged) - 1):
                    pair = (merged[pos], merged[pos + 1])
                    pair_counts[pair] += f
                    where[pair].add(idx)
            # Drop pair records that are now empty.
            if len(merges) % 256 == 0:
                pair_counts = defaultdict(int, {k: v for k, v in pair_counts.items() if v > 0})
            if self.verbose and (len(merges) % 512 == 0 or len(merges) == target_merges):
                print(f"  bpe: {len(merges)}/{target_merges} merges", flush=True)

        tokenizer = BPETokenizer(Vocabulary(merges=merges, special_tokens=self.special_tokens))
        self.report = {
            "requested_vocab_size": self.vocab_size,
            "actual_vocab_size": tokenizer.vocab_size,
            "merges": len(merges),
            "unique_pretokens": len(pretokens),
            "corpus_pretokens": sum(freqs),
            "seconds": round(time.perf_counter() - start, 3),
            "min_frequency": self.min_frequency,
        }
        if self.verbose:
            print(f"  bpe: trained {len(merges)} merges in {self.report['seconds']}s "
                  f"(vocab {tokenizer.vocab_size})", flush=True)
        return tokenizer

    def train_from_files(self, paths: Iterable[str | Path]) -> BPETokenizer:
        def _iter() -> Iterable[str]:
            for path in paths:
                p = Path(path)
                if p.is_dir():
                    for child in sorted(p.rglob("*")):
                        if child.is_file():
                            yield from _read_text_file(child)
                else:
                    yield from _read_text_file(p)

        return self.train(list(_iter()))


def _read_text_file(path: Path) -> Iterable[str]:
    suffix = path.suffix.lower()
    if suffix in (".bin", ".safetensors", ".pt", ".npy", ".npz", ".aether", ".png", ".jpg"):
        return
    try:
        yield path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return


def train_tokenizer(inputs: Iterable[str | Path], output: str | Path, vocab_size: int = 4096,
                    min_frequency: int = 2, verbose: bool = True) -> dict:
    """Train a tokenizer and write ``tokenizer.json``. Returns a report."""
    trainer = BPETrainer(vocab_size=vocab_size, min_frequency=min_frequency, verbose=verbose)
    tokenizer = trainer.train_from_files(inputs)
    out = Path(output)
    if out.suffix != ".json":
        out = out / "tokenizer.json"
    tokenizer.save(out)
    report = dict(trainer.report)
    report["path"] = str(out)
    report_path = out.with_name("tokenizer_report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
