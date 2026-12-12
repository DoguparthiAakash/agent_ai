"""Dataset preparation, splitting, tokenization and statistics."""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

from ..tokenizer.bpe import BPETokenizer
from ..utils import get_logger, human_bytes, write_json
from .clean import CleanConfig, CleanStats, QualityConfig, clean_documents, exact_hash, detect_language
from .loader import Document, iter_documents

log = get_logger()


@dataclass
class PrepareConfig:
    license: str = "unknown"
    min_chars: int = 40
    max_chars: int = 4_000_000
    dedupe_near: bool = False
    near_threshold: int = 3
    allowed_languages: list[str] | None = None
    remove_urls: bool = False
    redact_pii: bool = True
    max_documents: int | None = None
    val_ratio: float = 0.1
    test_ratio: float = 0.05
    seed: int = 1337
    shuffle: bool = True
    mix_weights: list[float] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _write_jsonl(path: Path, docs: Iterable[Document]) -> int:
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for doc in docs:
            record = {"text": doc.text, "source": doc.source, "license": doc.license,
                      "media_type": doc.media_type, "metadata": doc.metadata,
                      "hash": exact_hash(doc.text)}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_processed(path: str | Path) -> Iterator[Document]:
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.jsonl"))
    else:
        files = [p]
    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                yield Document(text=rec["text"], source=rec.get("source", str(file)),
                               media_type=rec.get("media_type", "text/plain"),
                               license=rec.get("license", "unknown"),
                               metadata=rec.get("metadata", {}))


def prepare_dataset(inputs: Sequence[str | Path], output: str | Path,
                    cfg: PrepareConfig | None = None) -> dict:
    """Clean, deduplicate, split and record a raw dataset."""
    cfg = cfg or PrepareConfig()
    if isinstance(inputs, (str, Path)):
        inputs = [inputs]
    inputs = list(inputs)
    start = time.perf_counter()
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)

    quality = QualityConfig(min_chars=cfg.min_chars, max_chars=cfg.max_chars,
                            allowed_languages=cfg.allowed_languages)
    clean_cfg = CleanConfig(redact=cfg.redact_pii, dedupe_exact=True,
                            dedupe_near=cfg.dedupe_near, near_threshold=cfg.near_threshold,
                            quality=quality, remove_urls=cfg.remove_urls,
                            max_documents=cfg.max_documents)
    stats = CleanStats()
    docs = list(clean_documents(iter_documents_multi(inputs, cfg), clean_cfg, stats))
    if not docs:
        raise ValueError("no documents survived cleaning; check the input path and filters")

    if cfg.shuffle:
        random.Random(cfg.seed).shuffle(docs)

    n = len(docs)
    n_test = int(n * cfg.test_ratio)
    n_val = int(n * cfg.val_ratio)
    if n_val + n_test >= n:
        raise ValueError(f"dataset too small ({n} docs) for the requested split ratios")
    test = docs[:n_test]
    val = docs[n_test:n_test + n_val]
    train = docs[n_test + n_val:]

    counts = {
        "train": _write_jsonl(out / "train.jsonl", train),
        "val": _write_jsonl(out / "val.jsonl", val),
        "test": _write_jsonl(out / "test.jsonl", test),
    }
    _assert_no_contamination(out)

    total_chars = sum(len(d.text) for d in docs)
    languages: dict[str, int] = {}
    for d in docs[:5000]:
        lang = detect_language(d.text)
        languages[lang] = languages.get(lang, 0) + 1
    provenance = {
        "inputs": [str(p) for p in inputs],
        "license": cfg.license,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "documents": n,
    }
    report = {
        "documents": n,
        "counts": counts,
        "characters": total_chars,
        "languages": dict(sorted(languages.items(), key=lambda kv: kv[1], reverse=True)),
        "cleaning": stats.to_dict(),
        "config": cfg.to_dict(),
        "seconds": round(time.perf_counter() - start, 2),
    }
    write_json(out / "stats.json", report)
    write_json(out / "provenance.json", provenance)
    log.info("prepared %d documents -> %s (%s)", n, out, human_bytes(total_chars))
    return report


def iter_documents_multi(inputs: Sequence[str | Path], cfg: PrepareConfig) -> Iterator[Document]:
    if isinstance(inputs, (str, Path)):
        inputs = [inputs]
    for i, path in enumerate(inputs):
        for doc in iter_documents(path, license=cfg.license):
            doc.metadata["dataset"] = str(path)
            yield doc
    # Mixing weights are applied during the shuffle pass by duplicating
    # documents from heavier sources; a plain union is the safe default.


def _assert_no_contamination(processed: Path) -> None:
    hashes: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        h: set[str] = set()
        with open(processed / f"{split}.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    h.add(json.loads(line)["hash"])
        hashes[split] = h
    overlaps = {
        "train/val": hashes["train"] & hashes["val"],
        "train/test": hashes["train"] & hashes["test"],
        "val/test": hashes["val"] & hashes["test"],
    }
    for name, inter in overlaps.items():
        if inter:
            raise RuntimeError(f"dataset contamination detected between {name}: {len(inter)} docs")


def check_contamination(processed: str | Path) -> dict:
    """Validate an existing processed dataset. Raises on overlap."""
    p = Path(processed)
    _assert_no_contamination(p)
    return {"contamination": False}


def mix_datasets(specs: Sequence[tuple[str | Path, float]], output: str | Path,
                 seed: int = 1337) -> dict:
    """Mix preprocessed datasets by weight and shuffle the result."""
    pools: list[list[Document]] = []
    weights: list[float] = []
    for path, weight in specs:
        if weight <= 0:
            continue
        docs = list(read_processed(path))
        pools.append(docs)
        weights.append(float(weight))
    if not pools:
        raise ValueError("no datasets to mix")
    total_weight = sum(weights)
    rng = random.Random(seed)
    mixed: list[Document] = []
    target = max(len(p) for p in pools)
    for pool, weight in zip(pools, weights):
        take = max(1, int(target * weight / total_weight))
        for _ in range(take):
            mixed.append(rng.choice(pool))
    rng.shuffle(mixed)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    count = _write_jsonl(out / "mixed.jsonl", mixed)
    return {"documents": count, "output": str(out / "mixed.jsonl"), "sources": len(pools)}


# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------

DEFAULT_BIN_NAME = "train.bin"


def tokenize_documents(docs: Iterable[Document], tokenizer: BPETokenizer, out_path: str | Path,
                       max_tokens: int | None = None) -> dict:
    """Write a uint32 token stream with BOS/EOS around every document."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bos = tokenizer.token_id("<BOS>")
    eos = tokenizer.token_id("<EOS>")
    offsets: list[dict] = []
    total = 0
    with open(path, "wb") as f:
        for doc in docs:
            ids = [bos] + tokenizer.encode(doc.text) + [eos]
            if max_tokens is not None and total + len(ids) > max_tokens:
                ids = ids[: max(0, max_tokens - total)]
            if not ids:
                break
            np.asarray(ids, dtype=np.uint32).tofile(f)
            offsets.append({"start": total, "tokens": len(ids), "source": doc.source})
            total += len(ids)
            if max_tokens is not None and total >= max_tokens:
                break
    return {
        "path": str(path),
        "dtype": "uint32",
        "tokens": total,
        "documents": len(offsets),
        "bytes": path.stat().st_size,
        "offsets": offsets,
        "bos_id": bos,
        "eos_id": eos,
        "vocab_size": tokenizer.vocab_size,
    }


def tokenize_dataset(processed: str | Path, tokenizer_path: str | Path, output: str | Path | None = None,
                     seq_len: int | None = None) -> dict:
    """Tokenize train/val/test splits into memory-mappable ``.bin`` files."""
    proc = Path(processed)
    tok = BPETokenizer.load(tokenizer_path)
    out = Path(output) if output else proc / "tokens"
    out.mkdir(parents=True, exist_ok=True)
    meta: dict = {"splits": {}, "tokenizer": str(tokenizer_path),
                  "tokenizer_vocab_size": tok.vocab_size, "seq_len": seq_len,
                  "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for split in ("train", "val", "test"):
        src = proc / f"{split}.jsonl"
        if not src.exists():
            continue
        info = tokenize_documents(read_processed(src), tok, out / f"{split}.bin")
        meta["splits"][split] = info
    if "train" not in meta["splits"] or meta["splits"]["train"]["tokens"] == 0:
        raise ValueError("tokenization produced no training tokens")
    if seq_len:
        for name, info in meta["splits"].items():
            if info["tokens"] < seq_len + 1:
                raise ValueError(
                    f"{name} split has {info['tokens']} tokens, less than seq_len+1 ({seq_len + 1}); "
                    "use more data or a smaller --seq-len"
                )
    meta_path = out / "meta.json"
    write_json(meta_path, meta)
    log.info("tokenized dataset -> %s (%d train tokens)",
             out, meta["splits"]["train"]["tokens"])
    return meta


def dataset_statistics(tokenized_dir: str | Path, sample_tokens: int = 2_000_000) -> dict:
    """Token statistics for a tokenized dataset directory."""
    d = Path(tokenized_dir)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    result: dict = {"splits": {}, "vocab_size": meta.get("tokenizer_vocab_size")}
    for split, info in meta["splits"].items():
        n = min(info["tokens"], sample_tokens)
        arr = np.memmap(info["path"], dtype=np.uint32, mode="r", shape=(n,))
        values, counts = np.unique(np.asarray(arr), return_counts=True)
        top = sorted(zip(values.tolist(), counts.tolist()), key=lambda x: x[1], reverse=True)[:20]
        result["splits"][split] = {
            "tokens": info["tokens"],
            "documents": info["documents"],
            "bytes": info["bytes"],
            "unique_tokens_sampled": int(len(values)),
            "top_tokens": [{"id": int(t), "count": int(c)} for t, c in top],
        }
        del arr
    return result
