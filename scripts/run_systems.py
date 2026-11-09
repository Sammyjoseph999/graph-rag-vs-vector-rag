"""Run the three systems on every benchmark question.

Needs the answering model served with an OpenAI-compatible API (see
scripts/build_questions.py), plus two small sentence-transformers models:
all-MiniLM-L6-v2 (embeddings) and cross-encoder/ms-marco-MiniLM-L-6-v2 (reranker).

    python scripts/run_systems.py                       # all systems, all questions
    python scripts/run_systems.py --systems vector --limit 10

Answers go to results/answers.jsonl, one line per (system, question); a re-run
skips pairs already done. Embeddings are cached in data/index/ (not committed).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ragbench.graph import Triple  # noqa: E402
from ragbench.llm import LLMError, generate  # noqa: E402
from ragbench.score import loose_correct, support_recall  # noqa: E402
from ragbench.systems import AgentRAG, GraphRAG, GraphRetriever, VectorIndex, VectorRAG  # noqa: E402

DATA, INDEX, RESULTS = ROOT / "data", ROOT / "data/index", ROOT / "results/answers.jsonl"
EMBEDDER, RERANKER = "sentence-transformers/all-MiniLM-L6-v2", "cross-encoder/ms-marco-MiniLM-L-6-v2"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")] if path.exists() else []


def cached(name: str, texts: list[str], encode) -> np.ndarray:
    """Embeddings for `texts`, cached on disk and rebuilt if the texts change."""
    INDEX.mkdir(parents=True, exist_ok=True)
    vec, keys = INDEX / f"{name}.npy", INDEX / f"{name}.json"
    if vec.exists() and keys.exists() and json.loads(keys.read_text()) == texts:
        return np.load(vec)
    matrix = encode(texts)
    np.save(vec, matrix)
    keys.write_text(json.dumps(texts))
    return matrix


def build_systems(names: list[str]):
    from sentence_transformers import CrossEncoder, SentenceTransformer

    embedder, cross = SentenceTransformer(EMBEDDER), CrossEncoder(RERANKER)

    def encode(texts):
        return embedder.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=len(texts) > 500)

    def rerank(query, texts):
        return [float(s) for s in cross.predict([(query, t) for t in texts])]

    passages = {r["passage_id"]: r["text"] for r in read_jsonl(DATA / "passages.jsonl")}
    index = VectorIndex(passages, encode, rerank, embeddings=cached("passages", list(passages.values()), encode))
    systems = {}
    if "vector" in names:
        systems["vector"] = VectorRAG(index, passages, generate)
    if "graph" in names:
        triples = [Triple(h, r, t, row["passage_id"])
                   for row in read_jsonl(DATA / "triples.jsonl") for h, r, t in row["triples"]]
        retriever = GraphRetriever(triples, passages, encode, rerank,
                                   encode_names=lambda names: cached("entities", names, encode))
        systems["graph"] = GraphRAG(retriever, passages, generate)
    if "agent" in names:
        systems["agent"] = AgentRAG(index, passages, generate)
    return systems


def summarise(rows: list[dict], questions: dict[str, dict]) -> None:
    groups = defaultdict(list)
    for r in rows:
        q = questions.get(r["qid"])
        if q:
            groups[(r["system"], q["hops"])].append((r, q))
            groups[(r["system"], "all")].append((r, q))
    print(f"{'system':8} {'steps':>5} {'n':>4} {'correct':>8} {'support':>8} {'calls':>6} {'tokens':>7} {'median s':>9}")
    for (system, hops), items in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        correct = statistics.mean(loose_correct(q["answer"], q["checks"].get("also_accept", []), r["answer"])
                                  for r, q in items)
        recall = statistics.mean(support_recall(q["supporting"], r["retrieved"]) for r, q in items)
        calls = statistics.mean(r["llm_calls"] for r, _ in items)
        tokens = statistics.mean(r["prompt_tokens"] + r["completion_tokens"] for r, _ in items)
        secs = statistics.median(r["seconds"] for r, _ in items)
        print(f"{system:8} {hops!s:>5} {len(items):>4} {correct:>8.0%} {recall:>8.0%} {calls:>6.1f} {tokens:>7.0f} {secs:>9.1f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--systems", nargs="+", default=["vector", "graph", "agent"])
    parser.add_argument("--questions", default=str(DATA / "benchmark.jsonl"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    questions = {q["qid"]: q for q in read_jsonl(Path(args.questions))}
    if not args.summary_only:
        done = {(r["system"], r["qid"]) for r in read_jsonl(RESULTS)}
        systems = build_systems(args.systems)
        RESULTS.parent.mkdir(exist_ok=True)
        todo = list(questions.values())[: args.limit]
        for name, system in systems.items():
            for q in todo:
                if (name, q["qid"]) in done:
                    continue
                try:
                    result = system.answer(q["question"])
                except LLMError as exc:
                    print(f"{name} {q['qid']}: {exc}")
                    continue
                with open(RESULTS, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"system": name, "qid": q["qid"], **asdict(result)}, ensure_ascii=False) + "\n")
            print(f"{name}: done")
    summarise(read_jsonl(RESULTS), questions)


if __name__ == "__main__":
    main()
