# Graph RAG vs vector RAG

[![tests](https://github.com/Sammyjoseph999/graph-rag-vs-vector-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/Sammyjoseph999/graph-rag-vs-vector-rag/actions/workflows/tests.yml)

**Work in progress. There are no results yet.**

## Question

Some questions need two or three facts that sit in different documents. One example: which climate driver makes the conditions that spread a maize disease more common in Kenya? For questions like that over documents on East African crops, climate hazards and adaptation, does a knowledge graph or a self-correcting agent find the answer more often than plain vector search? And what does each cost?

## Plan

| Step | What | Status |
|---|---|---|
| Corpus | 69 Wikipedia articles pinned to exact revisions, split into 1,690 passages | Done |
| Questions | 121 questions with gold answers and supporting passages, in [data/questions.jsonl](data/questions.jsonl): 50 single-step, 60 two-step, 11 three-step. Drafted from paths in a knowledge graph, then filtered for answerability. 30 reviewed in [data/review_sample.csv](data/review_sample.csv) | Drafted and sampled; needs cleaning before use |
| Systems | The same answering model behind (1) vector search with a reranker, (2) a knowledge graph, (3) a retrieve, grade and rewrite agent | Not started |
| Evaluation | Accuracy on single- and multi-step questions, recall of supporting facts, latency and cost. An LLM judge checked against hand labels | Not started |

Only 138 of 3,216 drafts passed every check. The most common failure (2,249 drafts) was a multi-step question that named the linking fact it was supposed to hide, which turns it into a single lookup. Three-step questions came out far below the 40 aimed for, so results on them will be reported with that small count in mind. Some kept questions are still wrong, because the graph sometimes joins two unrelated facts that share a name.

A review of 30 questions against their passages found the automatic checks are not enough on their own:

| Type | Reviewed | Correct | Correct and needs every passage |
|---|---|---|---|
| Single-step | 12 | 9 | 9 |
| Two-step | 15 | 10 | 4 |
| Three-step | 3 | 1 | 1 |

Wrong questions came from false joins (a resistance gene "maize is avirulent to", when the passage says this of the Ug99 rust strain), wrong gold answers (FAO instead of WHO) and fragments that are not real questions. Among the multi-step questions, most correct ones can be answered from a single passage, so they test nothing a single lookup can't. Two stricter automatic checks were tried on the sample: answering from each passage alone, and asking whether every statement in the question is backed by the passages. Run by the same 7B model, they agreed with the review no better than chance (3 good and 3 bad questions dropped, 13 bad kept), so they were not adopted. Every question will be checked against its passages before the systems are compared, and only questions that pass will be used.

## Data

The corpus is 69 English Wikipedia articles, listed in [data/sources.csv](data/sources.csv) with the revision ID of each, so it can be rebuilt exactly. The articles cover:

- crops grown in East Africa
- their pests and diseases
- droughts, floods and the climate drivers behind them (the Indian Ocean Dipole, El Niño)
- agriculture and climate change in each country
- adaptation practices

Licence: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The questions and the passages quoted with them are shared under the same licence, as it requires.

**Reports from CGSpace were planned but left out.** 22 reports, including the 14 Kenya County Climate Risk Profiles of 2021, are listed as CC BY 4.0 in the CGSpace catalogue. When the PDFs were checked:

- 2 said CC BY-NC 4.0 (non-commercial) in their own text.
- 19 stated no licence at all.
- 1 was scanned images with no text.

Because the catalogue tag was wrong for two of the three PDFs that stated a licence, it was not trusted for the rest. The list and the finding for each are in [data/excluded_sources.csv](data/excluded_sources.csv). FAO reports were not used either: the ones found are CC BY-NC-SA 3.0 IGO.

As a result, the corpus is general encyclopaedia text rather than local technical reports. County-level facts, such as which crops a Kenyan county grows and what threatens them, are missing.

The articles are not stored in this repository. `scripts/fetch_corpus.py` downloads them into `data/text/`, which git ignores.

## Running it

```bash
pip install -r requirements.txt
python scripts/fetch_corpus.py    # download the 69 articles
pytest -q
```

## Code

| File | What it does |
|---|---|
| `ragbench/sources.py` | Loads the source list and rejects any licence other than CC BY-SA 4.0 |
| `ragbench/fetch.py` | Fetches each pinned revision, with retries that respect rate limits |
| `ragbench/text.py` | Article HTML to clean text, and text to passages with character offsets |
| `ragbench/graph.py` | Triple extraction prompt and parser, entity names, the graph, and sampling of 2- and 3-step paths |
| `ragbench/questions.py` | Question drafting prompt, answerability checks and the review sample |

## License

Code: MIT, see [LICENSE](LICENSE). The questions and quoted passages: CC BY-SA 4.0, from Wikipedia.
