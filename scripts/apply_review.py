"""Write data/benchmark.jsonl: the drafted questions after the per-question review."""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ragbench.questions import Question  # noqa: E402
from ragbench.review import apply_review, read_review  # noqa: E402

questions = [Question(**json.loads(line)) for line in open(ROOT / "data/questions.jsonl", encoding="utf-8")]
kept = apply_review(questions, read_review(ROOT / "data/question_review.csv"))
(ROOT / "data/benchmark.jsonl").write_text("".join(q.to_json() + "\n" for q in kept), encoding="utf-8")
counts = Counter(q.hops for q in kept)
print(f"{len(kept)} of {len(questions)} questions kept: " + ", ".join(f"{n} {h}-step" for h, n in sorted(counts.items())))
