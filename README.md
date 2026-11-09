# Graph RAG vs vector RAG

[![tests](https://github.com/Sammyjoseph999/graph-rag-vs-vector-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/Sammyjoseph999/graph-rag-vs-vector-rag/actions/workflows/tests.yml)

**Work in progress. There are no results yet.**

## Question

Some questions need two or three facts that sit in different documents. One example: which climate driver makes the conditions that spread a maize disease more common in Kenya? For questions like that over documents on East African crops, climate hazards and adaptation, does a knowledge graph or a self-correcting agent find the answer more often than plain vector search? And what does each cost?

## Plan

| Step | What | Status |
|---|---|---|
| Corpus | 69 Wikipedia articles pinned to exact revisions, split into 1,690 passages | Done |
| Questions | 157 drafted from paths in a knowledge graph and filtered automatically; every one then checked against its passages ([data/question_review.csv](data/question_review.csv)). 98 usable, in [data/benchmark.jsonl](data/benchmark.jsonl): 70 single-step, 27 two-step, 1 three-step | Done |
| Systems | The same answering model (Qwen2.5-7B-Instruct, 4-bit, local) behind (1) vector search with a reranker, (2) knowledge-graph local search, (3) a retrieve, grade and rewrite agent built with LangGraph | Done |
| Evaluation | First run done, scored by loose string match (below). Next: an LLM judge checked against hand labels, replacing the loose match | In progress |

Only 138 of 3,216 drafts passed every check. The most common failure (2,249 drafts) was a multi-step question that named the linking fact it was supposed to hide, which turns it into a single lookup. Three-step questions came out far below the 40 aimed for, so results on them will be reported with that small count in mind. Some kept questions are still wrong, because the graph sometimes joins two unrelated facts that share a name.

A review of 30 questions against their passages found the automatic checks are not enough on their own:

| Type | Reviewed | Correct | Correct and needs every passage |
|---|---|---|---|
| Single-step | 12 | 9 | 9 |
| Two-step | 15 | 10 | 4 |
| Three-step | 3 | 1 | 1 |

Wrong questions came from false joins (a resistance gene "maize is avirulent to", when the passage says this of the Ug99 rust strain), wrong gold answers (FAO instead of WHO) and fragments that are not real questions. Among the multi-step questions, most correct ones can be answered from a single passage, so they test nothing a single lookup can't. Two stricter automatic checks were tried on the sample: answering from each passage alone, and asking whether every statement in the question is backed by the passages. Run by the same 7B model, they agreed with the review no better than chance (3 good and 3 bad questions dropped, 13 bad kept), so they were not adopted. Every question was then checked against its passages. Each got one verdict: keep, keep as a single-step question (correct, but one passage is enough), or drop. [scripts/apply_review.py](scripts/apply_review.py) turns the verdicts into the benchmark file. Of 121 questions, 59 single-step, 17 two-step and 1 three-step are usable; 44 were dropped.

To get more genuine multi-step questions, a further round linked facts only through names: entities that are always capitalised where they appear, such as Rwanda, Ug99 or SWARMS. Most false joins had gone through common words ("virus", "beetles", "Turkey" and "turkeys"). Of the 36 questions from this round that passed the automatic checks, 10 were genuine two-step questions, 11 were usable as single-step questions and 15 were dropped. Three-step questions did not survive review in either round, so the comparison is effectively single-step against two-step.

## First results

Scored by a loose match: the gold answer (or an accepted alternative) and the system's answer must contain one another after normalising case and punctuation. This undercounts every system, since paraphrases such as "1980s and 1990s" for "the 1980s and 90s" or "DIMBOA" for its full chemical name are marked wrong. An LLM judge checked against hand labels will replace it.

| System | Single-step correct (70) | Two-step correct (27) | Supporting passages found | Model calls per question | Tokens per question | Median time |
|---|---|---|---|---|---|---|
| Vector search + reranker | 71% | 19% | 86% / 48% | 1.0 | 1,114 | 0.8 s |
| Knowledge graph | 70% | **56%** | 81% / 63% | 1.0 | 1,322 | 1.1 s |
| Retrieve, grade, rewrite agent | **80%** | 22% | 87% / 24% | 6.0 | 2,288 | 1.5 s |

"Supporting passages found" is the share of each question's supporting passages that were shown to the answering model, for single-step / two-step questions. The single three-step question was missed by all three.

- **On two-step questions the graph system was far ahead.** It answered 11 that vector search missed, against 1 the other way. Vector search usually found one of the two passages and replied that it could not answer (18 of 27 times).
- **The agent was best on single-step questions** (8 right that vector search missed, 2 the other way), because grading removes off-topic passages before answering. It did not help on two-step questions: in 74 of 98 questions it stopped after one search, and when it searched again, its rewritten query rarely found the missing passage. When it did answer a two-step question wrongly, it often named the wrong country with confidence (Uganda for Rwanda, Ethiopia for Thailand) instead of declining.
- **The agent costs six times as many model calls** and twice the tokens of the other two.

**Why the graph result needs care.** The questions were drafted from paths in the same knowledge graph that the graph system searches. Every two-step question therefore has its linking fact in the graph by construction. On questions written independently of the graph, its lead could be much smaller. The single-step results, where the three systems are close, are less affected. Testing on questions written without the graph is the main open check.

Other limits: 27 two-step questions is a small sample; one run per question; one small local model; the agent's settings (three searches, three passages each) were not tuned.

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
mlx_lm.server --model mlx-community/Qwen2.5-7B-Instruct-4bit --port 8080   # in another terminal
python scripts/build_questions.py all            # facts, graph, draft and check questions (several hours)
python scripts/apply_review.py                    # reviewed questions -> data/benchmark.jsonl
python scripts/run_systems.py                     # all three systems -> results/answers.jsonl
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
| `ragbench/review.py` | Applies the per-question review verdicts |
| `ragbench/systems.py` | The three answering systems |
| `ragbench/score.py` | Loose answer match and supporting-passage recall |

## License

Code: MIT, see [LICENSE](LICENSE). The questions and quoted passages: CC BY-SA 4.0, from Wikipedia.
