"""Fetch the pinned documents in data/sources.csv and store their text.

Wikipedia: the rendered HTML of the pinned revision (not the live article).
CGSpace: the PDF file recorded in the list. A PDF whose own text does not
state CC BY 4.0 is set aside rather than used.
"""

from __future__ import annotations

import time
from io import BytesIO
from pathlib import Path

import requests
from pypdf import PdfReader

from .sources import HEADERS, RAW_DIR, TEXT_DIR, Source
from .text import clean_pdf_pages, mentions_cc_licence, wikipedia_html_to_text

WIKI_API = "https://en.wikipedia.org/w/api.php"
CGSPACE_API = "https://cgspace.cgiar.org/server/api"


class LicenceNotFound(Exception):
    """The document text does not state the licence its catalogue record gives."""


def _get(session: requests.Session, url: str, retries: int = 4, **kwargs) -> requests.Response:
    for attempt in range(retries):
        try:
            resp = session.get(url, timeout=120, **kwargs)
            if resp.status_code < 500 and resp.status_code != 429:
                resp.raise_for_status()
                return resp
        except (requests.ConnectionError, requests.Timeout):
            if attempt == retries - 1:
                raise
        time.sleep(2 ** attempt)
    resp.raise_for_status()
    return resp


def wikipedia_text(session: requests.Session, source: Source) -> str:
    params = {"action": "parse", "oldid": source.version, "prop": "text",
              "format": "json", "formatversion": 2}
    html = _get(session, WIKI_API, params=params).json()["parse"]["text"]
    return f"# {source.title}\n" + wikipedia_html_to_text(html)


def cgspace_text(session: requests.Session, source: Source, raw_dir: Path = RAW_DIR) -> str:
    raw_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = raw_dir / (source.doc_id.replace(":", "__") + ".pdf")
    if not pdf_path.exists():
        content = _get(session, f"{CGSPACE_API}/core/bitstreams/{source.file_id}/content").content
        pdf_path.write_bytes(content)
    reader = PdfReader(BytesIO(pdf_path.read_bytes()))
    pages = [page.extract_text() or "" for page in reader.pages]
    text = clean_pdf_pages(pages)
    if not mentions_cc_licence(text, "by"):
        raise LicenceNotFound(source.doc_id)
    return f"# {source.title}\n" + text


def fetch_all(sources: list[Source], text_dir: Path = TEXT_DIR) -> dict[str, str]:
    """Fetch every source not already stored. Returns {doc_id: outcome}."""
    text_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HEADERS)
    outcome: dict[str, str] = {}
    for source in sources:
        path = text_dir / source.text_path.name
        if path.exists():
            outcome[source.doc_id] = "already stored"
            continue
        try:
            if source.kind == "wikipedia":
                text = wikipedia_text(session, source)
            elif source.kind == "cgspace":
                text = cgspace_text(session, source)
            else:
                raise ValueError(f"unknown kind {source.kind}")
        except LicenceNotFound:
            outcome[source.doc_id] = "set aside: licence not stated in the PDF"
            continue
        path.write_text(text, encoding="utf-8")
        outcome[source.doc_id] = f"stored, {len(text.split())} words"
        time.sleep(0.5)  # be polite to both services
    return outcome
