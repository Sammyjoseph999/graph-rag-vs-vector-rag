"""The document list (data/sources.csv) and where fetched text is kept."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES_CSV = ROOT / "data" / "sources.csv"
RAW_DIR = ROOT / "data" / "raw"
TEXT_DIR = ROOT / "data" / "text"

FIELDS = ["doc_id", "kind", "title", "url", "version", "licence",
          "size_bytes", "pages", "file_id"]

# A generic client name: no personal contact details are sent.
HEADERS = {"User-Agent": "graph-rag-vs-vector-rag/0.1 (research benchmark)"}

ALLOWED_LICENCES = {"CC-BY-4.0", "CC-BY-SA-4.0"}


@dataclass(frozen=True)
class Source:
    doc_id: str
    kind: str
    title: str
    url: str
    version: str
    licence: str
    size_bytes: int
    pages: str
    file_id: str

    @property
    def text_path(self) -> Path:
        return TEXT_DIR / (self.doc_id.replace(":", "__").replace("/", "_") + ".txt")


def load_sources(path: Path = SOURCES_CSV) -> list[Source]:
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    sources = [Source(**{**r, "size_bytes": int(r["size_bytes"])}) for r in rows]
    ids = [s.doc_id for s in sources]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate doc_id in sources list")
    bad = [s.doc_id for s in sources if s.licence not in ALLOWED_LICENCES]
    if bad:
        raise ValueError(f"sources without an allowed licence: {bad}")
    return sources
