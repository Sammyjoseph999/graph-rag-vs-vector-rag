"""Turn fetched articles into clean text, then into passages.

Articles arrive as rendered HTML for one pinned revision. They become plain
text with section headings kept on their own lines as "## Heading", so
passages can carry their section.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import groupby

from bs4 import BeautifulSoup

# Wikipedia sections that hold no prose about the topic.
SKIP_SECTIONS = {"see also", "references", "notes", "further reading",
                 "external links", "bibliography", "sources", "citations",
                 "footnotes", "gallery"}

_DROP_SELECTORS = [
    "table", "figure", "style", "script", "nav", "sup.reference", "span.mw-editsection",
    "div.reflist", "div.navbox", "div.hatnote", "div.thumb", "div.shortdescription",
    "ol.references", "div.mw-references-wrap", ".infobox", ".metadata",
    ".noprint", ".mw-empty-elt", "math", ".mwe-math-element",
]


def wikipedia_html_to_text(html: str) -> str:
    """Prose paragraphs and list items from an article, with section headings."""
    soup = BeautifulSoup(html, "html.parser")
    for selector in _DROP_SELECTORS:
        for node in soup.select(selector):
            node.decompose()
    lines: list[str] = []
    skipping = False
    for node in soup.find_all(["h2", "h3", "h4", "p", "li"]):
        if node.name in {"h2", "h3", "h4"}:
            heading = _squash(node.get_text(" "))
            if node.name == "h2":
                skipping = heading.lower() in SKIP_SECTIONS
            if not skipping and heading:
                lines.append(f"## {heading}")
            continue
        if skipping or node.find_parent("li") is not None:  # nested: parent has it
            continue
        text = _squash(node.get_text(" "))
        if len(text) >= 20:
            lines.append(text)
    return "\n".join(_drop_empty_sections(lines)).strip() + "\n"


def _drop_empty_sections(lines: list[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        if line.startswith("## ") and out and out[-1].startswith("## "):
            out[-1] = line
        else:
            out.append(line)
    if out and out[-1].startswith("## "):
        out.pop()
    return out


def _squash(text: str) -> str:
    text = text.replace(" ", " ")
    text = re.sub(r"\[\s*\d+\s*\]", "", text)  # leftover citation marks
    text = re.sub(r"\s+([,.;:)])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class Passage:
    passage_id: str
    doc_id: str
    section: str
    start: int  # character offsets into the document's text file
    end: int
    text: str


def split_passages(doc_id: str, text: str, max_words: int = 180,
                   overlap_words: int = 30) -> list[Passage]:
    """Split a document into passages of about max_words words.

    Passages never cross a "## " heading. Offsets index into `text`, so a
    gold passage can be checked against the stored document exactly."""
    passages: list[Passage] = []
    section = ""
    blocks: list[tuple[str, int, int]] = []  # (section, start, end) of each text block

    pos = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("## "):
            section = stripped[3:]
        elif stripped:
            start = pos + line.index(stripped)
            blocks.append((section, start, start + len(stripped)))
        pos += len(line)

    for sec, group in groupby(blocks, key=lambda b: b[0]):
        # word spans across all blocks of this section
        words = [(m.start() + s, m.end() + s)
                 for _, s, e in group for m in re.finditer(r"\S+", text[s:e])]
        step = max(1, max_words - overlap_words)
        for w in range(0, len(words), step):
            span = words[w:w + max_words]
            start, end = span[0][0], span[-1][1]
            passages.append(Passage(f"{doc_id}#{len(passages)}", doc_id, sec,
                                    start, end, text[start:end]))
            if w + max_words >= len(words):
                break
    return passages
