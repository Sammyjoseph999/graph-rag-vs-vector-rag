# Graph RAG vs vector RAG

[![tests](https://github.com/Sammyjoseph999/graph-rag-vs-vector-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/Sammyjoseph999/graph-rag-vs-vector-rag/actions/workflows/tests.yml)

**Work in progress. There are no results yet.**

## Question

Some questions need two or three facts that sit in different documents. One example: which climate driver makes the conditions that spread a maize disease more common in Kenya? For questions like that over documents on East African crops, climate hazards and adaptation, does a knowledge graph or a self-correcting agent find the answer more often than plain vector search? And what does each cost?

## Plan

| Step | What | Status |
|---|---|---|
| Corpus | 91 openly licensed documents: 69 Wikipedia articles and 22 CGSpace reports, pinned to exact versions | Source list done; download not run yet |
| Questions | About 150 questions with gold answers and supporting passages, about 100 needing two or three linked facts. Drafted from paths in a knowledge graph, then filtered for answerability. 30 set aside for a person to check | Code and tests done |
| Systems | The same answering model behind (1) vector search with a reranker, (2) a knowledge graph, (3) a retrieve, grade and rewrite agent | Not started |
| Evaluation | Accuracy on single- and multi-step questions, recall of supporting facts, latency and cost. An LLM judge checked against hand labels | Not started |

## Data

The full list is in [data/sources.csv](data/sources.csv), with the Wikipedia revision ID or CGSpace file ID for each document, so the corpus can be rebuilt exactly.

| Source | Documents | Licence | Size |
|---|---|---|---|
| [Wikipedia](https://en.wikipedia.org/): crops, pests and diseases, hazards and climate drivers, country agriculture and climate-change articles, adaptation practices | 69 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 3.2 MB of wikitext |
| [CGSpace](https://cgspace.cgiar.org/): the 14 Kenya County Climate Risk Profiles of 2021, plus 8 reports on climate risk, climate security, crop insurance and climate-smart maize in East Africa | 22 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 65 MB of PDFs |

Only documents whose catalogue record gives one of these two licences are listed. Older county profiles (2016 and 2018) have no licence in their record, so they were left out. When each PDF is fetched, its own text is checked for the CC BY 4.0 statement, and a PDF without it is set aside.

The documents are not stored in this repository. `scripts/fetch_corpus.py` downloads them into `data/raw/` and `data/text/`, which git ignores. Questions and passages quoted from Wikipedia are shared under CC BY-SA 4.0, as that licence requires.

## Running it

```bash
pip install -r requirements.txt
python scripts/pin_sources.py     # optional: re-pin versions (catalogue metadata only)
python scripts/fetch_corpus.py    # download the 91 documents (about 68 MB)
pytest -q
```

## Code

| File | What it does |
|---|---|
| `ragbench/sources.py` | Loads the source list and rejects any licence other than CC BY or CC BY-SA 4.0 |
| `ragbench/fetch.py` | Fetches the pinned Wikipedia revision or CGSpace PDF, with retries |
| `ragbench/text.py` | Article HTML and PDF pages to clean text; text to passages with character offsets |
| `ragbench/graph.py` | Triple extraction prompt and parser, entity names, the graph, and sampling of 2- and 3-step paths |
| `ragbench/questions.py` | Question drafting prompt, answerability checks and the review sample |

## License

Code: MIT, see [LICENSE](LICENSE). Documents and text taken from them keep their own licences, listed above.
