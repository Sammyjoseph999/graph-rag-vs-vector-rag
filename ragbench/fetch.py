"""Fetch the pinned articles in data/sources.csv and store their text.

Each article is fetched as the rendered HTML of its pinned revision, not the
live article, so the corpus can be rebuilt exactly.
"""

from __future__ import annotations

import time
from pathlib import Path

import requests

from .sources import HEADERS, TEXT_DIR, Source
from .text import wikipedia_html_to_text

WIKI_API = "https://en.wikipedia.org/w/api.php"


def _get(session: requests.Session, url: str, retries: int = 6, **kwargs) -> requests.Response:
    """GET with retries on connection errors, 5xx and 429. A 429's Retry-After
    is honoured; otherwise waits 5, 10, 20 ... seconds."""
    resp = None
    for attempt in range(retries):
        try:
            resp = session.get(url, timeout=120, **kwargs)
            if resp.status_code < 500 and resp.status_code != 429:
                resp.raise_for_status()
                return resp
        except (requests.ConnectionError, requests.Timeout):
            if attempt == retries - 1:
                raise
        wait = 5 * 2 ** attempt
        retry_after = resp.headers.get("Retry-After") if resp is not None else None
        if retry_after and retry_after.isdigit():
            wait = max(wait, int(retry_after))
        time.sleep(min(wait, 300))
    resp.raise_for_status()
    return resp


def wikipedia_text(session: requests.Session, source: Source) -> str:
    params = {"action": "parse", "oldid": source.version, "prop": "text",
              "format": "json", "formatversion": 2}
    html = _get(session, WIKI_API, params=params).json()["parse"]["text"]
    return f"# {source.title}\n" + wikipedia_html_to_text(html)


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
        if source.kind != "wikipedia":
            raise ValueError(f"unknown kind {source.kind}")
        text = wikipedia_text(session, source)
        path.write_text(text, encoding="utf-8")
        outcome[source.doc_id] = f"stored, {len(text.split())} words"
        time.sleep(3)  # Wikipedia rate-limits page parsing
    return outcome
