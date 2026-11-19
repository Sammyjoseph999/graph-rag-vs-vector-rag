"""Find pairs of passages, from different articles, that mention the same
specific name. Used to write two-step questions without the knowledge graph,
to check whether the graph system's lead depends on questions drawn from it.

A name is a run of capitalised words (not at the start of a sentence) found
in passages from 2 to 4 different articles: rare enough to be specific.

    python scripts/find_passage_pairs.py > pairs.txt
"""

import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ragbench.graph import doc_of  # noqa: E402

NAME = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-zA-Z0-9–-]{2,}(?:\s+(?:of\s+)?[A-Z][a-zA-Z0-9–-]+){0,3})")
SKIP = {"The", "This", "These", "However", "In", "It", "Africa", "African", "Asia", "Europe", "United",
        "States", "World", "English", "Climate", "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"}


def main(seed: int = 0, per_name: int = 1, limit: int = 120) -> None:
    passages = [json.loads(line) for line in open(ROOT / "data/passages.jsonl", encoding="utf-8")]
    where = defaultdict(lambda: defaultdict(list))
    for p in passages:
        for m in NAME.finditer(p["text"]):
            name = m.group(1).strip()
            if name.split()[0] not in SKIP and len(name) > 3:
                where[name][doc_of(p["passage_id"])].append(p["passage_id"])
    rng = random.Random(seed)
    names = [n for n, docs in where.items() if 2 <= len(docs) <= 4]
    rng.shuffle(names)
    text = {p["passage_id"]: p["text"] for p in passages}
    shown = 0
    for name in names:
        docs = list(where[name])
        a_doc, b_doc = rng.sample(docs, 2)
        a, b = rng.choice(where[name][a_doc]), rng.choice(where[name][b_doc])
        print(f"### {name}\n[{a}] {snippet(text[a], name)}\n[{b}] {snippet(text[b], name)}\n")
        shown += 1
        if shown >= limit:
            break


def snippet(text: str, name: str, width: int = 260) -> str:
    i = text.find(name)
    return " ".join(text[max(0, i - width): i + width].split())


if __name__ == "__main__":
    main()
