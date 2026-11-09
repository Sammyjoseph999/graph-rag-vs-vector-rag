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
practices, organisations, quantities), copied word for word from the passage.
Use a short verb phrase for the relation. Only include facts stated in the passage.
Give at most 12 triples, the most specific facts first. Return a JSON list like
[["maize", "is attacked by", "fall armyworm"], ...] and nothing else.

Passage:
{passage}
"""


# The main prompt leads the model to skip passages that are not about crops or
# hazards (history, genetics, names), returning []. Those passages are run once
# more with this broader prompt.
FALLBACK_PROMPT = """Every sentence in the passage below states at least one fact. Write each fact as a
(subject, relation, object) triple, with subject and object copied word for word from
the passage (people, places, dates, numbers, organisations, things) and a short verb
phrase as the relation. Give at most 12 triples as a JSON list like
[["maize genome", "contains", "32,540 genes"], ...] and nothing else.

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
    if len(last) > 5 and last.endswith("oes"):  # potatoes, tomatoes
        words[-1] = last[:-2]
    elif len(last) > 4 and last.endswith("s") and not last.endswith(("ss", "us", "is")):
        words[-1] = last[:-1]
    return " ".join(words)


_ITEM = re.compile(r'\[\s*("(?:[^"\\]|\\.)*"\s*,\s*"(?:[^"\\]|\\.)*"\s*,\s*"(?:[^"\\]|\\.)*")\s*\]')


def parse_triples(reply: str, passage_id: str) -> list[Triple]:
    """Parse the model's JSON list of triples. Malformed items are skipped.
    If the reply was cut off mid-list, the complete items before the cut are
    kept."""
    match = re.search(r"\[.*\]", reply, re.S)
    try:
        items = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        items = None
    if not isinstance(items, list):
        items = []
        for m in _ITEM.finditer(reply):
            try:
                items.append(json.loads(f"[{m.group(1)}]"))
            except json.JSONDecodeError:
                continue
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


# Linking entities that are too vague to make a fair question.
GENERIC = {
    "it", "they", "this", "these", "those", "area", "region", "country", "people",
    "challenge", "problem", "issue", "impact", "effect", "factor", "condition",
    "contamination", "crop", "food crop", "plant", "farmer", "production", "yield",
    "use", "study", "research", "report", "government", "population", "year",
    "water", "food", "land", "soil", "climate", "temperature", "rainfall", "disease",
    "pest", "species", "variety", "system", "practice", "method", "technique", "time",
    "researcher", "scientist", "expert", "program", "programme", "project", "policy",
    "organization", "organisation", "community", "household", "economy", "sector",
}


def is_good_bridge(name: str) -> bool:
    """A linking entity should be a short, specific name: at most four words,
    with letters, and not a generic word such as "challenges" or "food crops"."""
    words = name.split()
    return (0 < len(words) <= 4 and any(c.isalpha() for c in name)
            and name not in GENERIC)


_VAGUE_START = re.compile(r"^(an? |the )?(additional|other|some|more|many|several|its|their|his|her|this|that|such)\b")


def is_good_answer(name: str) -> bool:
    """An answer should be a specific thing: at most five words, not generic,
    and not a vague phrase such as "an additional challenge"."""
    norm = normalise_entity(name)
    words = norm.split()
    return (0 < len(words) <= 5 and any(c.isalnum() for c in norm)
            and norm not in GENERIC and not _VAGUE_START.match(name.strip().lower()))


def named_entities(triples: list[Triple]) -> set[str]:
    """Entities that look like names: every time they appear in a fact they
    start with a capital letter (Rwanda, Ug99, SWARMS). Common words that are
    sometimes capitalised ("Maize" at the start of a sentence, but "maize"
    elsewhere) are left out. Linking facts only through names avoids false
    joins such as Turkey the country and turkeys the birds."""
    forms: dict[str, set[str]] = {}
    for t in triples:
        for name in (t.head, t.tail):
            forms.setdefault(normalise_entity(name), set()).add(name.strip())
    return {key for key, names in forms.items()
            if all(n[:1].isupper() for n in names) and is_good_bridge(key)}


def doc_of(passage_id: str) -> str:
    return passage_id.split("#", 1)[0]


def sample_paths(graph: nx.MultiDiGraph, hops: int, n: int, seed: int = 0,
                 max_degree: int = 40, tries_per_path: int = 50,
                 bridges: set[str] | None = None) -> list[list[Triple]]:
    """Sample up to n chains of `hops` linked facts, a -> b -> c ...

    Each fact in a chain comes from a different document, so answering needs
    passages from more than one article. The linking entities must be
    specific (see is_good_bridge), the subject of at least one fact (subjects
    are nearly always real things, objects often are not), and not hubs (degree
    above max_degree, e.g. "Kenya"), since questions bridged by them are vague.
    Edges are followed in either direction. No two chains share all their facts.
    If `bridges` is given, linking entities must also be in it."""
    rng = random.Random(seed)
    undirected = graph.to_undirected(as_view=True)
    subjects = {v for v in graph.nodes if graph.out_degree(v) > 0}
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
            if step < hops - 1:  # the next node is a bridge: specific, no hubs
                edges = [e for e in edges if undirected.degree(e[1]) <= max_degree
                         and is_good_bridge(e[1]) and e[1] in subjects
                         and (bridges is None or e[1] in bridges)]
            used = {doc_of(t.passage_id) for t in path}
            edges = [e for e in edges if doc_of(e[2]["passage_id"]) not in used]
            if not edges:
                break
            _, nxt, data = rng.choice(edges)
            path.append(data["triple"])
            visited.add(nxt)
            node = nxt
        key = frozenset(path)
        if len(path) == hops and key not in seen and is_good_answer(path_answer(path)):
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


def path_answer(path: list[Triple]) -> str:
    """The far end of the chain: the entity of the last fact that does not link
    back to the fact before it. Facts can be followed against their direction,
    so this is not always the last fact's object."""
    last = path[-1]
    if len(path) == 1:
        return last.tail
    before = {normalise_entity(path[-2].head), normalise_entity(path[-2].tail)}
    return last.head if normalise_entity(last.tail) in before else last.tail
