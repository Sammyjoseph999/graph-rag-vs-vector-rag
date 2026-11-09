"""Pick the questions from one extra drafting round that passed every
automatic check (one per answer) and write them to their own file, ready for
the per-question review.

    python scripts/select_round.py --round 3      # -> data/questions_r3.jsonl
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ragbench.questions import Question, keep  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--round", type=int, required=True, dest="round_")
args = parser.parse_args()
prefix = f"r{args.round_}-"
existing = {json.loads(line)["answer"].lower().strip()
            for line in open(ROOT / "data/questions.jsonl", encoding="utf-8")}
chosen, seen = [], set(existing)
for line in open(ROOT / "data/checked.jsonl", encoding="utf-8"):
    q = Question(**json.loads(line))
    key = q.answer.lower().strip()
    if q.qid.startswith(prefix) and keep(q) and key not in seen:
        seen.add(key)
        chosen.append(q)
out = ROOT / f"data/questions_r{args.round_}.jsonl"
out.write_text("".join(q.to_json() + "\n" for q in chosen), encoding="utf-8")
print(f"{len(chosen)} questions -> {out.relative_to(ROOT)}:", dict(Counter(q.hops for q in chosen)))
