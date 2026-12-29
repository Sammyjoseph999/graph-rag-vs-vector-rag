"""Accuracy from the reference labels (data/answer_labels.csv), by system and question
set, with 95% Wilson intervals; writes results/final_scores.csv."""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


sets = {}
for line in open(ROOT / "data/benchmark.jsonl", encoding="utf-8"):
    q = json.loads(line)
    sets[q["qid"]] = "graph-drafted, single-step" if q["hops"] == 1 else "graph-drafted, multi-step"
for line in open(ROOT / "data/independent_questions.jsonl", encoding="utf-8"):
    sets[json.loads(line)["qid"]] = "written without the graph, two-step"
labels = list(csv.DictReader(open(ROOT / "data/answer_labels.csv", encoding="utf-8")))
rows = []
for name in dict.fromkeys(sets.values()):
    for system in ("vector", "graph", "agent"):
        marks = [r["correct"] == "y" for r in labels if r["system"] == system and sets.get(r["qid"]) == name]
        lo, hi = wilson(sum(marks), len(marks))
        rows.append({"questions": name, "system": system, "n": len(marks), "correct": sum(marks),
                     "accuracy": round(sum(marks) / len(marks), 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
        print(f"{name:38} {system:7} {sum(marks):3}/{len(marks):<3} {sum(marks)/len(marks):5.0%}  [{lo:.0%}–{hi:.0%}]")
with open(ROOT / "results/final_scores.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
