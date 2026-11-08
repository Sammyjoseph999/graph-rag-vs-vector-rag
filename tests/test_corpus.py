import csv

import pytest

from ragbench import fetch
from ragbench.sources import FIELDS, SOURCES_CSV, load_sources
from ragbench.text import (clean_pdf_pages, mentions_cc_licence, split_passages,
                           wikipedia_html_to_text)

ARTICLE_HTML = """
<div class="mw-parser-output">
<div class="shortdescription">Species of grass</div>
<table class="infobox"><tr><td>Kingdom: Plantae</td></tr></table>
<p>Sorghum is a cereal grown widely in the drylands of East Africa.<sup class="reference">[1]</sup></p>
<h2>Cultivation<span class="mw-editsection">[edit]</span></h2>
<p>It tolerates drought better than maize and is often planted in the short rains.</p>
<ul><li>Striga is a parasitic weed that attacks sorghum roots.<ul><li>Nested item that is long enough.</li></ul></li></ul>
<h2>See also</h2>
<ul><li>Pearl millet, another dryland cereal crop</li></ul>
<h2>References</h2>
<ol class="references"><li>A reference that should not appear.</li></ol>
</div>
"""


def test_wikipedia_html_keeps_prose_and_headings_only():
    text = wikipedia_html_to_text(ARTICLE_HTML)
    lines = text.strip().splitlines()
    assert lines[0] == "Sorghum is a cereal grown widely in the drylands of East Africa."
    assert "## Cultivation" in lines
    assert any(ln.startswith("Striga is a parasitic weed") for ln in lines)
    assert sum("Nested item" in ln for ln in lines) == 1  # not repeated
    for absent in ["[1]", "[edit]", "Kingdom", "Species of grass", "Pearl millet",
                   "See also", "reference that should not"]:
        assert absent not in text


def test_pdf_pages_drop_running_headers_and_join_lines():
    header = "Kenya County Climate Risk Profile: Example County"
    footer = "Climate Risk Profile Series"
    pages = [f"{header}\nSection {i}\nZone {i} grows maize as the main\nstaple crop.\n"
             f"Rains in zone {i} start in March.\n{footer}\n{i}\n" for i in range(1, 6)]
    pages[2] = f"{header}\nSection 3\nDrought-tolerant varie-\nties are promoted.\nMore text.\n{footer}\n3\n"
    text = clean_pdf_pages(pages)
    assert header not in text and footer not in text
    assert "Zone 4 grows maize as the main staple crop. Rains in zone 4 start in March." in text
    assert "Drought-tolerant varieties are promoted." in text
    assert not any(ln.strip().isdigit() for ln in text.splitlines())


@pytest.mark.parametrize("snippet,expected", [
    ("This work is licensed under a Creative Commons Attribution 4.0 International License.", True),
    ("Licence: CC BY 4.0", True),
    ("see https://creativecommons.org/licenses/by/4.0/", True),
    ("https://creativecommons.org/licenses/by-nc/4.0/", False),
    ("All rights reserved.", False),
])
def test_licence_statement_detection(snippet, expected):
    assert mentions_cc_licence(f"Some text.\n{snippet}\nMore.", "by") is expected


def test_passages_respect_sections_and_offsets():
    body = " ".join(f"w{i}" for i in range(400))
    text = f"# Title\nIntro line here.\n## Pests\n{body}\n## Hazards\nShort section.\n"
    passages = split_passages("doc", text, max_words=180, overlap_words=30)
    for p in passages:
        assert text[p.start:p.end] == p.text
        assert "##" not in p.text
    pest = [p for p in passages if p.section == "Pests"]
    assert [len(p.text.split()) for p in pest] == [180, 180, 100]
    assert pest[1].text.split()[0] == "w150"  # 30 words of overlap
    assert pest[-1].text.split()[-1] == "w399"
    assert [p.section for p in passages][-1] == "Hazards"
    assert len({p.passage_id for p in passages}) == len(passages)


def test_source_list_is_pinned_and_licensed():
    sources = load_sources()
    assert 50 <= len(sources) <= 100
    kinds = {s.kind for s in sources}
    assert kinds == {"wikipedia", "cgspace"}
    for s in sources:
        assert s.version
        if s.kind == "wikipedia":
            assert s.version.isdigit() and s.licence == "CC-BY-SA-4.0"
        else:
            assert s.file_id and s.licence == "CC-BY-4.0"


def test_load_sources_rejects_other_licences(tmp_path):
    path = tmp_path / "sources.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerow({"doc_id": "x", "kind": "cgspace", "title": "t", "url": "u",
                    "version": "2020", "licence": "CC-BY-NC-4.0", "size_bytes": "1",
                    "pages": "", "file_id": "f"})
    with pytest.raises(ValueError, match="licence"):
        load_sources(path)
    assert SOURCES_CSV.exists()


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, timeout=None, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)


def test_wikipedia_fetch_uses_pinned_revision_and_retries(monkeypatch):
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    source = load_sources()[0]
    session = FakeSession([FakeResponse({}, 503),
                           FakeResponse({"parse": {"text": ARTICLE_HTML}})])
    text = fetch.wikipedia_text(session, source)
    assert text.startswith(f"# {source.title}\n")
    assert len(session.calls) == 2
    assert session.calls[-1][1]["params"]["oldid"] == source.version
