"""The three answering systems.

All three give the same answering model the same prompt and at most the same
number of passages. They differ only in how the passages are found:

    vector  embed the question, take the nearest passages, rerank them
    graph   find the entities the question names in the knowledge graph,
            collect their facts and their neighbours' facts, and pass the
            passages those facts came from (reranked) plus the facts themselves
    agent   retrieve like `vector`, have the model grade each passage, and if
            it cannot answer yet, write a new search query for what is missing
            (at most `max_rounds` searches)

Models are passed in as plain functions, so tests can use small fakes:
    encode(texts) -> array of shape (len(texts), dim)
    rerank(query, texts) -> one score per text
    generate(prompt, max_tokens=..., temperature=...) -> ragbench.llm.Reply
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Callable, TypedDict

import numpy as np

from ragbench.graph import GENERIC, Triple, build_graph, normalise_entity

Encode = Callable[[list[str]], np.ndarray]
Rerank = Callable[[str, list[str]], list[float]]

ANSWER_PROMPT = """Answer the question using only the passages{facts_note}. Some questions need
facts from two or three passages: first work out which thing the question
describes, then find the fact asked about it.

Reply with the short answer only, in a few words, with no explanation. If the
passages do not contain the answer, reply UNANSWERABLE.
{facts}
Passages:
{passages}

Question: {question}
Answer:"""

GRADE_PROMPT = """Could this passage help answer the question, either by giving the answer or
by identifying something the question describes?

Passage:
{passage}

Question: {question}

Reply YES or NO."""

REWRITE_PROMPT = """We are answering a question from an encyclopaedia, one search at a time.

Question: {question}

Passages found so far:
{passages}

The answer is not in these passages yet. Write one short search query for the
fact that is still missing. Use any names the passages give. Reply with the
query only."""


@dataclass
class Result:
    answer: str
    retrieved: list[str]               # passage ids shown to the answering model, in order
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    queries: list[str] = field(default_factory=list)


class Meter:
    """Wraps a generate function and counts calls and tokens."""

    def __init__(self, generate):
        self.generate, self.calls, self.prompt_tokens, self.completion_tokens = generate, 0, 0, 0

    def __call__(self, prompt: str, **kwargs):
        reply = self.generate(prompt, **kwargs)
        self.calls += 1
        self.prompt_tokens += reply.prompt_tokens
        self.completion_tokens += reply.completion_tokens
        return reply

    def result(self, answer: str, retrieved: list[str], start: float, queries=None) -> Result:
        return Result(answer, retrieved, self.calls, self.prompt_tokens, self.completion_tokens,
                      time.perf_counter() - start, list(queries or []))


def clean_answer(text: str) -> str:
    """First non-empty line, without an "Answer:" label or surrounding quotes."""
    for line in text.strip().splitlines():
        line = re.sub(r"^\s*(final\s+)?answer\s*:\s*", "", line, flags=re.I).strip().strip('"\'*').strip()
        if line:
            return line
    return ""


def is_unanswerable(answer: str) -> bool:
    return not answer or "unanswerable" in answer.lower()


def answer_prompt(question: str, ids: list[str], passages: dict[str, str], facts: list[str] = ()) -> str:
    texts = "\n\n".join(f"[{i}] {passages[pid]}" for i, pid in enumerate(ids, 1))
    fact_block = ("\nFacts from a knowledge graph built from the passages:\n"
                  + "\n".join(f"- {f}" for f in facts) + "\n") if facts else ""
    return ANSWER_PROMPT.format(facts_note=" and facts" if facts else "", facts=fact_block,
                                passages=texts, question=question)


def _unit(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


class VectorIndex:
    def __init__(self, passages: dict[str, str], encode: Encode, rerank: Rerank | None = None,
                 embeddings: np.ndarray | None = None):
        self.ids = list(passages)
        self.texts = [passages[i] for i in self.ids]
        self.encode, self.rerank = encode, rerank
        self.matrix = _unit(embeddings if embeddings is not None else encode(self.texts))

    def search(self, query: str, k: int = 5, candidates: int = 30, exclude: set[str] = frozenset()) -> list[str]:
        scores = self.matrix @ _unit(self.encode([query]))[0]
        order = [i for i in np.argsort(-scores) if self.ids[i] not in exclude][:candidates]
        if self.rerank and order:
            rr = self.rerank(query, [self.texts[i] for i in order])
            order = [i for _, i in sorted(zip(rr, order), key=lambda p: -p[0])]
        return [self.ids[i] for i in order[:k]]


class VectorRAG:
    name = "vector"

    def __init__(self, index: VectorIndex, passages: dict[str, str], generate, k: int = 5):
        self.index, self.passages, self.generate, self.k = index, passages, generate, k

    def answer(self, question: str) -> Result:
        start, meter = time.perf_counter(), Meter(self.generate)
        ids = self.index.search(question, self.k)
        reply = meter(answer_prompt(question, ids, self.passages), max_tokens=40, temperature=0.0)
        return meter.result(clean_answer(reply.text), ids, start)


class GraphRetriever:
    """Local search over the knowledge graph.

    Entities are linked to the question by name (whole words, longest first) and
    by embedding similarity of entity names. Facts touching a linked entity score
    1, facts one step further score 0.5, both divided by log of the entity's
    degree so hubs such as "maize" count for less. Passages are ranked by the
    total score of the facts they hold, then reranked."""

    def __init__(self, triples: list[Triple], passages: dict[str, str], encode: Encode,
                 rerank: Rerank | None = None, encode_names: Encode | None = None,
                 similar_names: int = 5, min_similarity: float = 0.6):
        self.graph = build_graph(triples)
        self.undirected = self.graph.to_undirected(as_view=True)
        self.passages, self.encode, self.rerank = passages, encode, rerank
        self.names = [n for n in self.graph.nodes if len(n) >= 3 and n not in GENERIC]
        self.by_length = sorted(self.names, key=len, reverse=True)
        self.name_matrix = _unit((encode_names or encode)(self.names))
        self.similar_names, self.min_similarity = similar_names, min_similarity

    def link(self, question: str) -> list[str]:
        words = [normalise_entity(w) for w in re.findall(r"[\w'’–-]+", question.lower())]
        text = f" {' '.join(words)} "
        found: list[str] = []
        for name in self.by_length:
            if f" {name} " in text and not any(f" {name} " in f" {f} " for f in found):
                found.append(name)
        scores = self.name_matrix @ _unit(self.encode([question]))[0]
        for i in np.argsort(-scores)[: self.similar_names]:
            if scores[i] >= self.min_similarity and self.names[i] not in found:
                found.append(self.names[i])
        return found

    def _weight(self, node: str) -> float:
        return 1.0 / math.log(2 + self.undirected.degree(node))

    def retrieve(self, question: str, k: int = 5, candidates: int = 30,
                 max_facts: int = 15) -> tuple[list[str], list[str], list[str]]:
        seeds = self.link(question)
        fact_score: dict[Triple, float] = {}
        for seed in seeds:
            w = self._weight(seed)
            for nb in self.undirected.neighbors(seed):
                for t in self._facts(seed, nb):
                    fact_score[t] = fact_score.get(t, 0) + w
                w2 = 0.5 * w * self._weight(nb)
                for nb2 in self.undirected.neighbors(nb):
                    if nb2 != seed:
                        for t in self._facts(nb, nb2):
                            fact_score[t] = fact_score.get(t, 0) + w2
        passage_score: dict[str, float] = {}
        for t, s in fact_score.items():
            if t.passage_id in self.passages:
                passage_score[t.passage_id] = passage_score.get(t.passage_id, 0) + s
        ranked = sorted(passage_score, key=lambda p: -passage_score[p])[:candidates]
        if self.rerank and ranked:
            rr = self.rerank(question, [self.passages[p] for p in ranked])
            ranked = [p for _, p in sorted(zip(rr, ranked), key=lambda x: -x[0])]
        ids = ranked[:k]
        chosen = set(ids)
        facts = sorted((t for t in fact_score if t.passage_id in chosen), key=lambda t: -fact_score[t])
        lines = list(dict.fromkeys(f"{t.head} | {t.relation} | {t.tail}" for t in facts))[:max_facts]
        return ids, lines, seeds

    def _facts(self, a: str, b: str) -> list[Triple]:
        out = []
        for u, v in ((a, b), (b, a)):
            if self.graph.has_edge(u, v):
                out.extend(d["triple"] for d in self.graph.get_edge_data(u, v).values())
        return out


class GraphRAG:
    name = "graph"

    def __init__(self, retriever: GraphRetriever, passages: dict[str, str], generate, k: int = 5):
        self.retriever, self.passages, self.generate, self.k = retriever, passages, generate, k

    def answer(self, question: str) -> Result:
        start, meter = time.perf_counter(), Meter(self.generate)
        ids, facts, seeds = self.retriever.retrieve(question, self.k)
        reply = meter(answer_prompt(question, ids, self.passages, facts), max_tokens=40, temperature=0.0)
        return meter.result(clean_answer(reply.text), ids, start, queries=seeds)


class AgentState(TypedDict):
    question: str
    query: str
    queries: list[str]
    seen: list[str]
    relevant: list[str]
    new: list[str]
    answer: str


class AgentRAG:
    """Retrieve, grade, answer, and rewrite the search if the answer is missing.
    Built as a LangGraph state graph."""

    name = "agent"

    def __init__(self, index: VectorIndex, passages: dict[str, str], generate,
                 k_per_search: int = 3, max_rounds: int = 3, max_passages: int = 5):
        self.index, self.passages, self.generate = index, passages, generate
        self.k, self.max_rounds, self.max_passages = k_per_search, max_rounds, max_passages

    def _build(self, meter: Meter):
        from langgraph.graph import END, StateGraph

        def retrieve(s: AgentState) -> dict:
            new = self.index.search(s["query"], self.k, exclude=set(s["seen"]))
            return {"new": new, "seen": s["seen"] + new, "queries": s["queries"] + [s["query"]]}

        def grade(s: AgentState) -> dict:
            keep = [pid for pid in s["new"] if meter(GRADE_PROMPT.format(
                passage=self.passages[pid], question=s["question"]), max_tokens=3,
                temperature=0.0).text.strip().upper().startswith("YES")]
            return {"relevant": (s["relevant"] + keep)[-self.max_passages:]}

        def answer(s: AgentState) -> dict:
            ids = s["relevant"] or s["new"]
            reply = meter(answer_prompt(s["question"], ids, self.passages), max_tokens=40, temperature=0.0)
            return {"answer": clean_answer(reply.text)}

        def rewrite(s: AgentState) -> dict:
            ids = s["relevant"] or s["new"]
            text = "\n\n".join(self.passages[p] for p in ids) or "(none)"
            reply = meter(REWRITE_PROMPT.format(question=s["question"], passages=text),
                          max_tokens=30, temperature=0.0)
            return {"query": clean_answer(reply.text) or s["question"]}

        def route(s: AgentState) -> str:
            done = not is_unanswerable(s["answer"]) or len(s["queries"]) >= self.max_rounds
            return END if done else "rewrite"

        g = StateGraph(AgentState)
        for name, fn in (("retrieve", retrieve), ("grade", grade), ("answer", answer), ("rewrite", rewrite)):
            g.add_node(name, fn)
        g.set_entry_point("retrieve")
        g.add_edge("retrieve", "grade")
        g.add_edge("grade", "answer")
        g.add_conditional_edges("answer", route, {"rewrite": "rewrite", END: END})
        g.add_edge("rewrite", "retrieve")
        return g.compile()

    def answer(self, question: str) -> Result:
        start, meter = time.perf_counter(), Meter(self.generate)
        state = self._build(meter).invoke(
            {"question": question, "query": question, "queries": [], "seen": [], "relevant": [],
             "new": [], "answer": ""}, {"recursion_limit": 4 * self.max_rounds + 4})
        ids = state["relevant"] or state["new"]
        return meter.result(state["answer"], ids, start, queries=state["queries"])
