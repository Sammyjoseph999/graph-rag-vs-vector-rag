import csv

import pytest

from ragbench import fetch
from ragbench.sources import FIELDS, SOURCES_CSV, load_sources
from ragbench.text import split_passages, wikipedia_html_to_text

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
    for s in sources:
        assert s.kind == "wikipedia"
        assert s.version.isdigit() and s.licence == "CC-BY-SA-4.0"
        assert s.url.endswith(f"oldid={s.version}")


def test_load_sources_rejects_other_licences(tmp_path):
    path = tmp_path / "sources.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerow({"doc_id": "x", "kind": "wikipedia", "title": "t", "url": "u",
                    "version": "2020", "licence": "CC-BY-4.0", "size_bytes": "1"})
    with pytest.raises(ValueError, match="licence"):
        load_sources(path)
    assert SOURCES_CSV.exists()


class FakeResponse:
    def __init__(self, payload, status=200, headers=None):
        self.payload, self.status_code, self.headers = payload, status, headers or {}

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
