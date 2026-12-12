"""Text cleaning, quality filtering, language identification and deduplication."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Iterator

from .loader import Document

CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")
SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
WHITESPACE_RE = re.compile(r"[ \t\f\v]+")
BLANKLINES_RE = re.compile(r"\n{3,}")

LANG_STOPWORDS = {
    "en": {"the", "and", "of", "to", "in", "is", "that", "it", "for", "with", "as", "this"},
    "es": {"el", "la", "de", "que", "y", "en", "los", "se", "por", "con", "una", "para"},
    "fr": {"le", "la", "de", "et", "les", "des", "en", "que", "une", "pour", "est", "dans"},
    "de": {"der", "die", "und", "in", "den", "von", "zu", "mit", "ein", "ist", "auf", "nicht"},
    "it": {"il", "la", "di", "che", "e", "in", "un", "per", "con", "non", "una", "sono"},
    "pt": {"o", "a", "de", "que", "e", "do", "da", "em", "para", "com", "um", "não"},
    "nl": {"de", "het", "een", "van", "en", "in", "is", "dat", "op", "niet", "voor", "met"},
}
CJK_RANGES = ((0x3040, 0x30FF), (0x4E00, 0x9FFF), (0xAC00, 0xD7AF), (0x3400, 0x4DBF))


def normalize_text(text: str, expand_whitespace: bool = True) -> str:
    """NFC normalization, control-char removal, whitespace tidy-up."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL_CHARS.sub("", text)
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    if expand_whitespace:
        text = WHITESPACE_RE.sub(" ", text)
        text = BLANKLINES_RE.sub("\n\n", text)
        text = "\n".join(line.strip() for line in text.split("\n"))
    return text.strip()


def redact_pii(text: str) -> tuple[str, int]:
    """Replace common personal identifiers with placeholder tags."""
    count = 0
    for pattern, tag in (
        (EMAIL_RE, "[EMAIL]"),
        (SSN_RE, "[SSN]"),
        (IPV4_RE, "[IP]"),
        (CARD_RE, "[CARD]"),
        (PHONE_RE, "[PHONE]"),
    ):
        text, n = pattern.subn(tag, text)
        count += n
    return text, count


def contains_pii(text: str) -> bool:
    return any(p.search(text) for p in (EMAIL_RE, SSN_RE, IPV4_RE, PHONE_RE, CARD_RE))


def detect_language(text: str) -> str:
    """Cheap stopword-based language identification for filtering."""
    sample = text[:4000]
    cjk = sum(1 for ch in sample if any(lo <= ord(ch) <= hi for lo, hi in CJK_RANGES))
    if cjk > len(sample) * 0.3:
        return "zh"
    words = re.findall(r"[^\W\d_]+", sample.lower())
    if not words:
        return "unknown"
    word_set = set(words)
    scores = {lang: len(word_set & stop) for lang, stop in LANG_STOPWORDS.items()}
    best_lang, best = max(scores.items(), key=lambda kv: kv[1])
    if best < 2:
        return "unknown"
    return best_lang


@dataclass
class QualityConfig:
    min_chars: int = 40
    max_chars: int = 4_000_000
    min_avg_word_len: float = 2.0
    max_symbol_ratio: float = 0.35
    max_digit_ratio: float = 0.5
    max_duplicate_line_ratio: float = 0.5
    min_language_score: float = 0.0
    allowed_languages: list[str] | None = None


def quality_reason(text: str, cfg: QualityConfig | None = None) -> str | None:
    """Return a rejection reason, or None when the document passes."""
    cfg = cfg or QualityConfig()
    n = len(text)
    if n < cfg.min_chars:
        return "too_short"
    if n > cfg.max_chars:
        return "too_long"
    sample = text[:20000]
    letters = sum(ch.isalpha() for ch in sample)
    digits = sum(ch.isdigit() for ch in sample)
    symbols = sum(1 for ch in sample if not ch.isalnum() and not ch.isspace())
    if n and letters / n < 0.2:
        return "too_few_letters"
    if n and symbols / n > cfg.max_symbol_ratio:
        return "too_many_symbols"
    if n and digits / n > cfg.max_digit_ratio:
        return "too_many_digits"
    words = sample.split()
    if not words:
        return "no_words"
    if sum(len(w) for w in words) / len(words) < cfg.min_avg_word_len:
        return "short_words"
    lines = [ln for ln in sample.split("\n") if ln.strip()]
    if len(lines) > 4 and len(set(lines)) / len(lines) < 1.0 - cfg.max_duplicate_line_ratio:
        return "repetitive_lines"
    if cfg.allowed_languages:
        lang = detect_language(text)
        if lang not in cfg.allowed_languages:
            return f"language_{lang}"
    return None


def _word_shingles(text: str, k: int = 5) -> set[int]:
    words = re.findall(r"\w+", text.lower())[:4000]
    if len(words) < k:
        return {hash(" ".join(words))} if words else set()
    return {hash(" ".join(words[i:i + k])) for i in range(len(words) - k + 1)}


def _simhash(shingles: set[int], bits: int = 64) -> int:
    if not shingles:
        return 0
    vector = [0] * bits
    for h in shingles:
        for b in range(bits):
            vector[b] += 1 if (h >> b) & 1 else -1
    out = 0
    for b in range(bits):
        if vector[b] > 0:
            out |= 1 << b
    return out


class NearDeduplicator:
    """SimHash + banding near-duplicate detector."""

    def __init__(self, bands: int = 8, hamming_threshold: int = 3) -> None:
        self.bands = bands
        self.threshold = hamming_threshold
        self.buckets: dict[tuple[int, int], list[int]] = {}
        self.hashes: list[int] = []

    def duplicates(self, text: str) -> bool:
        h = _simhash(_word_shingles(text))
        band_bits = 64 // self.bands
        mask = (1 << band_bits) - 1
        candidates: set[int] = set()
        for b in range(self.bands):
            key = (b, (h >> (b * band_bits)) & mask)
            for idx in self.buckets.get(key, []):
                candidates.add(idx)
        for idx in candidates:
            if bin(self.hashes[idx] ^ h).count("1") <= self.threshold:
                return True
        idx = len(self.hashes)
        self.hashes.append(h)
        for b in range(self.bands):
            key = (b, (h >> (b * band_bits)) & mask)
            self.buckets.setdefault(key, []).append(idx)
        return False


def exact_hash(text: str) -> str:
    normalized = " ".join(text.split()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass
class CleanConfig:
    normalize: bool = True
    redact: bool = True
    dedupe_exact: bool = True
    dedupe_near: bool = False
    near_threshold: int = 3
    quality: QualityConfig | None = None
    remove_urls: bool = False
    max_documents: int | None = None


@dataclass
class CleanStats:
    seen: int = 0
    kept: int = 0
    empty: int = 0
    exact_duplicates: int = 0
    near_duplicates: int = 0
    pii_redactions: int = 0
    reasons: dict[str, int] = None

    def __post_init__(self) -> None:
        if self.reasons is None:
            self.reasons = {}

    def to_dict(self) -> dict:
        return {
            "seen": self.seen, "kept": self.kept, "empty": self.empty,
            "exact_duplicates": self.exact_duplicates,
            "near_duplicates": self.near_duplicates,
            "pii_redactions": self.pii_redactions,
            "rejection_reasons": dict(sorted(self.reasons.items())),
        }


def clean_documents(docs: Iterable[Document], cfg: CleanConfig | None = None,
                    stats: CleanStats | None = None) -> Iterator[Document]:
    """Yield cleaned documents and fill ``stats`` (passed in by the caller)."""
    cfg = cfg or CleanConfig()
    quality = cfg.quality if cfg.quality is not None else QualityConfig()
    stats = stats if stats is not None else CleanStats()
    seen: set[str] = set()
    near = NearDeduplicator(hamming_threshold=cfg.near_threshold) if cfg.dedupe_near else None
    for doc in docs:
        stats.seen += 1
        text = normalize_text(doc.text) if cfg.normalize else doc.text
        if cfg.remove_urls:
            text = URL_RE.sub(" ", text)
        if cfg.redact:
            text, n = redact_pii(text)
            stats.pii_redactions += n
        if not text:
            stats.empty += 1
            continue
        reason = quality_reason(text, quality)
        if reason:
            stats.reasons[reason] = stats.reasons.get(reason, 0) + 1
            continue
        if cfg.dedupe_exact:
            h = exact_hash(text)
            if h in seen:
                stats.exact_duplicates += 1
                continue
            seen.add(h)
        if near is not None and near.duplicates(text):
            stats.near_duplicates += 1
            continue
        stats.kept += 1
        yield Document(text=text, source=doc.source, media_type=doc.media_type,
                       license=doc.license, metadata=dict(doc.metadata))
        if cfg.max_documents and stats.kept >= cfg.max_documents:
            return
