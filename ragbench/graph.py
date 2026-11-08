"""Knowledge-graph pieces shared by question drafting (part A) and the graph
retriever (part B): the triple-extraction prompt and parser, entity name
normalisation, the graph itself, and multi-step path sampling."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass

import networkx as nx

TRIPLE_PROMPT = """Extract facts from the passage as (subject, relation, object) triples.
Use short noun phrases for subject and object (crops, pests, diseases, hazards, places,
practices, organisations, quantities). Use a short verb phrase for the relation.
Only include facts stated in the passage. Return a JSON list like
[["maize", "is attacked by", "fall armyworm"], ...] and nothing else.

Passage:
{passage}
"""


@dataclass(frozen=True)
class Triple:
    head: str
    relation: str
    tail: str
    passage_id: str


_ARTICLES = re.compile(r"^(the|a|an)\s+")


def normalise_entity(name: str) -> str:
    """Lower case, no leading article, no trailing punctuation, single spaces.
    A plural "s" is dropped only on long words, so "maize" and "pests"
    behave but "grass" or "virus" are left alone."""
    name = re.sub(r"\s+", " ", name.strip().lower())
    name = _ARTICLES.sub("", name).strip(" .,;:")
    words = name.split(" ")
    last = words[-1]
    if len(last) > 4 and last.endswith("s") and not last.endswith(("ss", "us", "is")):
        words[-1] = last[:-1]
    return " ".join(words)


def parse_triples(reply: str, passage_id: str) -> list[Triple]:
    """Parse the model's JSON list of triples. Malformed items are skipped;
    a reply with no JSON list gives no triples."""
    match = re.search(r"\[.*\]", reply, re.S)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    triples = []
    for item in items:
        if (isinstance(item, list) and len(item) == 3
                and all(isinstance(x, str) and x.strip() for x in item)):
            head, rel, tail = (x.strip() for x in item)
            if normalise_entity(head) != normalise_entity(tail):
                triples.append(Triple(head, rel, tail, passage_id))
    return triples


def build_graph(triples: list[Triple]) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for t in triples:
        h, d = normalise_entity(t.head), normalise_entity(t.tail)
        graph.add_node(h, label=t.head)
        graph.add_node(d, label=t.tail)
        graph.add_edge(h, d, relation=t.relation, passage_id=t.passage_id, triple=t)
    return graph


def sample_paths(graph: nx.MultiDiGraph, hops: int, n: int, seed: int = 0,
                 max_degree: int = 40, tries_per_path: int = 50) -> list[list[Triple]]:
    """Sample up to n chains of `hops` linked facts, a -> b -> c ...

    Each fact in a chain comes from a different passage, so answering needs
    every passage. Hubs (degree above max_degree, e.g. "Kenya") are not used
    as the linking entities, since questions bridged by them are vague. Edges
    are followed in either direction. No two chains share all their facts."""
    rng = random.Random(seed)
    undirected = graph.to_undirected(as_view=True)
    starts = [v for v in graph.nodes if 0 < undirected.degree(v) <= max_degree]
    found: list[list[Triple]] = []
    seen: set[frozenset] = set()
    if not starts:
        return found
    for _ in range(n * tries_per_path):
        if len(found) >= n:
            break
        node = rng.choice(starts)
        path: list[Triple] = []
        visited = {node}
        for step in range(hops):
            edges = [(node, nb, data) for nb in undirected.neighbors(node) if nb not in visited
                     for data in _edge_data(graph, node, nb)]
            if step < hops - 1:  # the next node is a bridge: no hubs
                edges = [e for e in edges if undirected.degree(e[1]) <= max_degree]
            used = {t.passage_id for t in path}
            edges = [e for e in edges if e[2]["passage_id"] not in used]
            if not edges:
                break
            _, nxt, data = rng.choice(edges)
            path.append(data["triple"])
            visited.add(nxt)
            node = nxt
        key = frozenset(path)
        if len(path) == hops and key not in seen:
            seen.add(key)
            found.append(path)
    return found


def _edge_data(graph: nx.MultiDiGraph, a: str, b: str) -> list[dict]:
    out = []
    if graph.has_edge(a, b):
        out.extend(graph.get_edge_data(a, b).values())
    if graph.has_edge(b, a):
        out.extend(graph.get_edge_data(b, a).values())
    return out
