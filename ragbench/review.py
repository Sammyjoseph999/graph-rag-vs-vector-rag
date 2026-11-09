"""Apply the per-question review in data/question_review.csv.

Each drafted question gets one verdict:
    keep    use as drafted (with a corrected answer if one is given)
    single  correct, but one passage is enough: use it as a single-step
            question supported by that passage
    drop    wrong, ambiguous or not a real question
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

from ragbench.questions import Question

VERDICTS = {"keep", "single", "drop"}


def read_review(path: Path) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = {r["qid"]: r for r in csv.DictReader(f)}
    bad = {r["verdict"] for r in rows.values()} - VERDICTS
    if bad:
        raise ValueError(f"unknown verdicts: {sorted(bad)}")
    return rows


def apply_review(questions: list[Question], review: dict[str, dict]) -> list[Question]:
    missing = [q.qid for q in questions if q.qid not in review]
    if missing:
        raise ValueError(f"no review verdict for {missing}")
    out = []
    for q in questions:
        r = review[q.qid]
        if r["verdict"] == "drop":
            continue
        q = replace(q, answer=r["fixed_answer"] or q.answer)
        if r["verdict"] == "single":
            if r["answer_passage"] not in q.supporting:
                raise ValueError(f"{q.qid}: answer passage is not one of its passages")
            q = replace(q, hops=1, supporting=[r["answer_passage"]], bridges=[], path=[])
        q.checks = {**q.checks, "also_accept": [a.strip() for a in r["also_accept"].split(";") if a.strip()]}
        out.append(q)
    return out
