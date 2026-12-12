"""Read raw documents from many local formats.

Every reader returns ``Document`` objects with provenance metadata. No
network access is used here.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable, Iterator

SUPPORTED_TEXT = {".txt", ".text", ".md", ".markdown", ".rst", ".org"}
SUPPORTED_TABLE = {".csv", ".tsv", ".jsonl", ".json", ".parquet", ".arrow", ".feather"}
SUPPORTED_DOC = {".pdf"}
SUPPORTED_CODE = {
    ".py", ".rs", ".js", ".jsx", ".ts", ".tsx", ".c", ".h", ".cc", ".cpp", ".hpp",
    ".java", ".kt", ".go", ".rb", ".php", ".cs", ".swift", ".m", ".scala", ".sh",
    ".bash", ".ps1", ".lua", ".r", ".jl", ".hs", ".ex", ".exs", ".zig", ".nim",
    ".html", ".htm", ".css", ".scss", ".xml", ".svg", ".sql", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".dockerfile", ".makefile", ".mk", ".cmake",
}
SUPPORTED_ALL = SUPPORTED_TEXT | SUPPORTED_TABLE | SUPPORTED_DOC | SUPPORTED_CODE

TEXT_FIELDS = ("text", "content", "document", "body", "raw", "story", "article")


@dataclass
class Document:
    text: str
    source: str
    media_type: str = "text/plain"
    license: str = "unknown"
    metadata: dict = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


class _HTMLText(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self.skip += 1
        elif tag in ("p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self.skip:
            self.skip -= 1
        elif tag in ("p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t\f\v]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return html.unescape(raw).strip()


def html_to_text(source: str) -> str:
    parser = _HTMLText()
    parser.feed(source)
    parser.close()
    return parser.text()


def pdf_to_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("PDF support needs pypdf: pip install pypdf") from exc
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n\n".join(pages).strip()


def _read_arrow_table(path: Path):
    try:
        import pyarrow as pa
        import pyarrow.ipc as ipc
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("Parquet/Arrow support needs pyarrow: pip install pyarrow") from exc
    if path.suffix.lower() in (".parquet",):
        return pa.parquet.read_table(str(path))
    if path.suffix.lower() in (".feather",):
        return pa.feather.read_table(str(path))
    with pa.memory_map(str(path), "r") as source:
        return ipc.open_file(source).read_all()


def _table_documents(path: Path, table, license: str) -> Iterator[Document]:
    names = [n for n in table.column_names]
    text_col = next((n for n in names if n.lower() in TEXT_FIELDS), None)
    if text_col is None:
        string_cols = [n for n in names if str(table.schema.field(n).type) in ("string", "large_string")]
        if not string_cols:
            return
        columns = string_cols
    else:
        columns = [text_col]
    data = table.select(columns).to_pylist()
    for i, row in enumerate(data):
        if len(columns) == 1:
            text = row.get(columns[0])
        else:
            text = "\n".join(f"{c}: {row.get(c)}" for c in columns if row.get(c) not in (None, ""))
        if isinstance(text, str) and text.strip():
            yield Document(text=text, source=f"{path}#row{i}", media_type="application/json",
                           license=license, metadata={"row": i, "columns": columns})


def _jsonl_documents(path: Path, license: str) -> Iterator[Document]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            yield from _json_records(obj, path, lineno, license)


def _json_records(obj, path: Path, index: int, license: str, depth: int = 0) -> Iterator[Document]:
    if isinstance(obj, str):
        if obj.strip():
            yield Document(text=obj, source=f"{path}#{index}", media_type="application/json",
                           license=license)
        return
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            yield from _json_records(item, path, f"{index}.{i}" if index else i, license, depth + 1)
        return
    if not isinstance(obj, dict):
        return
    for key in TEXT_FIELDS:
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            meta = {k: v for k, v in obj.items() if k != key and isinstance(v, (str, int, float, bool))}
            yield Document(text=value, source=f"{path}#{index}", media_type="application/json",
                           license=obj.get("license", license) if isinstance(obj.get("license"), str) else license,
                           metadata=meta)
            return
    # Chat-style records: {"messages": [{"role": ..., "content": ...}, ...]}
    messages = obj.get("messages") or obj.get("conversations")
    if isinstance(messages, list):
        parts = []
        for m in messages:
            if isinstance(m, dict):
                role = m.get("role") or m.get("from") or "user"
                content = m.get("content") or m.get("value") or ""
                if isinstance(content, str) and content:
                    parts.append(f"<{str(role).upper()}> {content}")
        if parts:
            yield Document(text="\n".join(parts), source=f"{path}#{index}",
                           media_type="application/json", license=license,
                           metadata={"format": "chat"})
            return
    if depth < 2:
        for key, value in obj.items():
            if isinstance(value, (list, dict)):
                yield from _json_records(value, path, f"{index}.{key}" if index != "" else key,
                                          license, depth + 1)


def _csv_documents(path: Path, license: str) -> Iterator[Document]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if not reader.fieldnames:
            return
        fields = [f for f in reader.fieldnames if f]
        text_col = next((f for f in fields if f.lower() in TEXT_FIELDS), None)
        for i, row in enumerate(reader):
            if text_col:
                text = row.get(text_col) or ""
            else:
                text = "\n".join(f"{k}: {v}" for k, v in row.items() if v)
            if text.strip():
                yield Document(text=text, source=f"{path}#row{i}", media_type="text/csv",
                               license=license, metadata={"row": i})


def load_document(path: str | Path, license: str = "unknown") -> Iterator[Document]:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in SUPPORTED_TEXT:
        raw = p.read_text(encoding="utf-8", errors="replace")
        blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
        if len(blocks) <= 1:
            yield Document(text=raw, source=str(p), media_type="text/plain", license=license)
        else:
            # Treat blank-line separated blocks as documents, so a plain-text
            # corpus can be split into train/validation without leakage.
            for i, block in enumerate(blocks):
                yield Document(text=block, source=f"{p}#block{i}", media_type="text/plain",
                               license=license, metadata={"block": i})
    elif suffix in (".jsonl", ".ndjson"):
        yield from _jsonl_documents(p, license)
    elif suffix == ".json":
        try:
            obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except json.JSONDecodeError:
            return
        yield from _json_records(obj, p, 0, license)
    elif suffix in (".csv", ".tsv"):
        yield from _csv_documents(p, license)
    elif suffix in (".html", ".htm"):
        text = html_to_text(p.read_text(encoding="utf-8", errors="replace"))
        if text:
            yield Document(text=text, source=str(p), media_type="text/html", license=license)
    elif suffix == ".pdf":
        text = pdf_to_text(p)
        if text:
            yield Document(text=text, source=str(p), media_type="application/pdf", license=license)
    elif suffix in (".parquet", ".arrow", ".feather"):
        table = _read_arrow_table(p)
        yield from _table_documents(p, table, license)
    elif suffix in SUPPORTED_CODE or p.name.lower() in ("makefile", "dockerfile"):
        text = p.read_text(encoding="utf-8", errors="replace")
        if text:
            yield Document(text=text, source=str(p), media_type="text/x-code", license=license,
                           metadata={"extension": suffix or p.name.lower()})
    else:
        return


def iter_documents(path: str | Path, license: str = "unknown", max_files: int | None = None,
                   extensions: set[str] | None = None) -> Iterator[Document]:
    """Yield documents from a file or a directory tree."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"input path does not exist: {p}")
    if p.is_file():
        yield from load_document(p, license)
        return
    count = 0
    for child in sorted(p.rglob("*")):
        if not child.is_file():
            continue
        if any(part.startswith(".") for part in child.relative_to(p).parts):
            continue
        if child.suffix.lower() not in SUPPORTED_ALL and child.name.lower() not in ("makefile", "dockerfile"):
            continue
        if extensions and child.suffix.lower() not in extensions:
            continue
        count += 1
        if max_files and count > max_files:
            return
        try:
            yield from load_document(child, license)
        except Exception as exc:
            # A broken file must not stop dataset preparation; record and skip.
            print(f"warning: skipped {child}: {exc}")
