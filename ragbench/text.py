"""Turn fetched documents into clean text, then into passages.

Wikipedia articles arrive as rendered HTML for one pinned revision; CGSpace
documents arrive as PDFs. Both become plain text with section headings kept
on their own lines as "## Heading", so passages can carry their section.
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


def clean_pdf_pages(pages: list[str]) -> str:
    """Join PDF page texts: drop repeated headers and footers, page numbers
    and hyphenation at line ends, and rejoin wrapped lines into paragraphs."""
    split = [[ln.strip() for ln in p.splitlines()] for p in pages]
    counts: dict[str, int] = {}
    for page in split:
        lines = [ln for ln in page if ln]
        for ln in set(lines[:2] + lines[-2:]):  # headers and footers sit at the edges
            counts[ln] = counts.get(ln, 0) + 1
    repeated = {ln for ln, n in counts.items() if len(split) >= 4 and n >= len(split) / 2}

    paragraphs: list[str] = []
    current = ""
    for page in split:
        for ln in page:
            if not ln or ln in repeated or re.fullmatch(r"\d{1,3}", ln):
                if current:
                    paragraphs.append(current)
                    current = ""
                continue
            if current.endswith("-") and ln[:1].islower():
                current = current[:-1] + ln
            elif current:
                current = f"{current} {ln}"
            else:
                current = ln
    if current:
        paragraphs.append(current)
    return "\n".join(_squash(p) for p in paragraphs if len(p) >= 3) + "\n"


def mentions_cc_licence(text: str, code: str) -> bool:
    """True if the document text itself states the Creative Commons licence,
    e.g. code="by" for CC BY 4.0."""
    flat = re.sub(r"\s+", " ", text.lower())
    if f"creativecommons.org/licenses/{code}/4.0" in flat.replace(" ", ""):
        return True
    names = {"by": ["cc by 4.0", "cc-by 4.0", "cc-by-4.0",
                    "creative commons attribution 4.0"]}
    return any(name in flat for name in names.get(code, []))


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
