# Graph RAG vs vector RAG

[![tests](https://github.com/Sammyjoseph999/graph-rag-vs-vector-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/Sammyjoseph999/graph-rag-vs-vector-rag/actions/workflows/tests.yml)

## Question

Some questions need two or three facts that sit in different documents. One example: which climate driver makes the conditions that spread a maize disease more common in Kenya? For questions like that over documents on East African crops, climate hazards and adaptation, does a knowledge graph or a self-correcting agent find the answer more often than plain vector search? And what does each cost?

## Results

The same answering model (Qwen2.5-7B-Instruct, 4-bit, run locally with MLX) behind three ways of finding passages, over 69 Wikipedia articles on East African crops, climate hazards and adaptation:

| System | How it finds passages |
|---|---|
| Vector search | Embeds the question, takes the 30 nearest passages, reranks them, keeps 5 |
| Knowledge graph | Finds the entities the question names in a graph of 17,000 extracted facts, collects their facts and their neighbours' facts, reranks the passages those facts came from, and gives the model the passages plus the facts |
| Agent (LangGraph) | Searches like vector search, has the model grade each passage, and if it cannot answer yet, writes a new search for what is missing (up to three searches) |

<img src="images/accuracy.png" alt="Accuracy by system and question set" width="900">

| Questions | Vector search | Knowledge graph | Agent |
|---|---|---|---|
| Single-step, drafted from the graph (70) | 79% | 73% | **83%** |
| Multi-step, drafted from the graph (28) | 18% | **54%** | 25% |
| Two-step, written without the graph (22) | 32% | 41% | **55%** |
| Model calls per question | 1.0 | 1.0 | 6.4 |
| Tokens per question | 1,120 | 1,328 | 2,521 |

Scores use reference labels for every answer ([data/answer_labels.csv](data/answer_labels.csv)). The labels were made with a language model's help, not by human annotators (see [Checking the scoring](#checking-the-scoring)).

- **The knowledge graph's big multi-step lead mostly came from how the questions were made.** On multi-step questions drafted from paths in the graph, it got 15 of 28 right against 5 for vector search. Those questions have their linking fact in the graph by construction. On 22 two-step questions written from pairs of passages without using the graph, it got 9 against 7, and was right on only 4 questions that vector search missed (2 the other way).
- **The agent did best on questions not drawn from the graph**, 12 of 22. Half of those (6) came after a rewritten search that named the thing found in the first passage, such as "What share of Ecuador's land is at risk from desertification?" once the first search had shown the country was Ecuador. On the graph-drafted questions, whose descriptions are often odd paraphrases of extracted facts, its rewrites rarely helped. It costs about six model calls and twice the tokens per question.
- **On single-step questions the three are close**, within each other's uncertainty ranges. The graph is weakest: it sometimes links the question to common words ("industry", "range") whose passages crowd out the right one.
- **All three fail on most two-step questions.** 6 of the 22 graph-free questions were answered by none of them. Vector search often found one passage and answered UNANSWERABLE, or answered with the bridging entity instead of the fact asked about ("Papua New Guinea" for "which crop").

**Limits.** The labels and question reviews were not made by human annotators. 22 to 28 questions per multi-step set gives 95% intervals about ±18 points, so only the drop in the graph's lead and the size of the gaps on graph-drafted questions are clear; the order on graph-free questions is not. One run per question, one small local model, and no tuning of any system. The graph was built by the same 7B model, so its facts contain extraction errors. The corpus is general encyclopaedia text, not local technical reports (see Data).

### Checking the scoring

**Correction, December 2026.** Earlier versions of this README said every answer was labelled by hand. That was wrong. The answer labels, and the question reviews described below, were made with a language model's help and have not been checked by an independent person. The scores are only as good as those labels.

A separate LLM judge (the same 7B model, [ragbench/judge.py](ragbench/judge.py)) agreed with the labels on 98% of the 291 real answers (Cohen's kappa 0.94), and a loose string match on 97% (kappa 0.91). Neither marked an answer correct that the labels call wrong; both missed paraphrases such as "DIMBOA" for its full chemical name. This shows that automatic ways of scoring agree with each other, not that they agree with a person. Labelling a sample blind by a person is the missing check; [scripts/judge_answers.py](scripts/judge_answers.py) reproduces the comparison.

## How the questions were made

Questions were drafted by the model from 1-, 2- and 3-step paths through the knowledge graph, filtered by rule-based and model-run checks, then every remaining question was reviewed against its passages, again with a language model's help ([data/question_review.csv](data/question_review.csv)). 98 survived, in [data/benchmark.jsonl](data/benchmark.jsonl): 70 single-step, 27 two-step and 1 three-step.

Only 138 of 3,216 drafts passed every check. The most common failure (2,249 drafts) was a multi-step question that named the linking fact it was supposed to hide, which turns it into a single lookup. Some kept questions are still wrong, because the graph sometimes joins two unrelated facts that share a name.

A review of 30 questions against their passages found the automatic checks are not enough on their own:

| Type | Reviewed | Correct | Correct and needs every passage |
|---|---|---|---|
| Single-step | 12 | 9 | 9 |
| Two-step | 15 | 10 | 4 |
| Three-step | 3 | 1 | 1 |

Wrong questions came from false joins (a resistance gene "maize is avirulent to", when the passage says this of the Ug99 rust strain), wrong gold answers (FAO instead of WHO) and fragments that are not real questions. Among the multi-step questions, most correct ones can be answered from a single passage, so they test nothing a single lookup can't. Two stricter automatic checks were tried on the sample: answering from each passage alone, and asking whether every statement in the question is backed by the passages. Run by the same 7B model, they agreed with the review no better than chance (3 good and 3 bad questions dropped, 13 bad kept), so they were not adopted. Every question was then checked against its passages. Each got one verdict: keep, keep as a single-step question (correct, but one passage is enough), or drop. [scripts/apply_review.py](scripts/apply_review.py) turns the verdicts into the benchmark file. Of 121 questions, 59 single-step, 17 two-step and 1 three-step are usable; 44 were dropped.

To get more genuine multi-step questions, a further round linked facts only through names: entities that are always capitalised where they appear, such as Rwanda, Ug99 or SWARMS. Most false joins had gone through common words ("virus", "beetles", "Turkey" and "turkeys"). Of the 36 questions from this round that passed the automatic checks, 10 were genuine two-step questions, 11 were usable as single-step questions and 15 were dropped. Three-step questions did not survive review in either round, so the comparison is effectively single-step against two-step.

Because the drafted questions come from the graph, a second set was written without it. [scripts/find_passage_pairs.py](scripts/find_passage_pairs.py) finds pairs of passages from different articles that mention the same specific name, using only the raw text. 22 two-step questions were written from such pairs, each describing a named thing by a fact from one passage and asking for a fact from the other ([data/independent_questions.jsonl](data/independent_questions.jsonl)).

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
python scripts/run_systems.py --questions data/independent_questions.jsonl
python scripts/judge_answers.py                   # LLM judge vs reference labels
python scripts/final_scores.py                    # results/final_scores.csv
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
| `ragbench/judge.py` | LLM judge and agreement with the reference labels (Cohen's kappa) |
| `notebook.ipynb` | Results and charts, from the saved files only |

## License

Code: MIT, see [LICENSE](LICENSE). The questions and quoted passages: CC BY-SA 4.0, from Wikipedia.
