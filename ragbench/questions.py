"""Benchmark questions: drafting from graph paths, answerability filters, and
the sample set aside for a person to check.

A question keeps the passages that support it. The filters here are rules
that need no model; the model-based check (can the answer be given from the
supporting passages alone?) uses `answer_check_prompt` and `same_answer`.
"""

from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .graph import Triple, normalise_entity, path_answer  # noqa: F401  (path_answer re-exported)

DRAFT_PROMPT = """Write one quiz question from a chain of facts. The answer is "{answer}".
The question must need every fact: start from what the first fact says, and
never write the linking {link_word} ({bridges}). Instead, describe each linking
thing by what an earlier fact says about it.

Example
Facts:
1. maize lethal necrosis | is spread by | thrips
2. thrips | increase during | long dry spells
Bad: "What weather do thrips increase during?" (names the link, thrips)
Good: "The insects that spread maize lethal necrosis become more common during
what kind of weather?"
Answer: long dry spells

Facts:
{facts}

Passages the facts come from:
{passages}

Return JSON only: {{"question": "...", "answer": "..."}}
"""

REPAIR_PROMPT = """This quiz question breaks a rule: {problem}.
Rewrite it so that it keeps the same answer ("{answer}") and still needs every
fact below, but does not break the rule. Describe a linking thing by what an
earlier fact says about it instead of naming it.

Facts:
{facts}

Question: {question}

Return JSON only: {{"question": "...", "answer": "{answer}"}}
"""

CLARITY_PROMPT = """Here is a quiz question and its answer.

Question: {question}
Answer: {answer}

Reply YES only if all of these hold:
- the question makes sense on its own, without seeing any document (it does not
  say "the study", "the passage", "this period" or similar without saying which);
- it has one specific answer, and the given answer is that answer, not a vague
  phrase;
- it is about farming, food, climate, weather, pests or diseases, land or the
  environment.
Otherwise reply NO. Reply with one word."""

OFF_TOPIC_PROMPT = """The questions in this quiz should be about farming, crops, livestock, food and
nutrition, plant diseases and pests, weather, climate (for example El Nino, droughts,
floods), water, soil or land use, in any country.

Is the question below mainly about something else, such as history, politics, war,
religion, a person's life, or geology and astronomy unrelated to farming or climate?

Question: {question}

Reply YES if it is mainly about something else, or NO if it fits the quiz."""

ANSWER_CHECK_PROMPT = """Answer the question using only the passages. If they do not
contain the answer, reply UNANSWERABLE. Give the answer only, in a few words.

Passages:
{passages}

Question: {question}
Answer:"""


@dataclass
class Question:
    qid: str
    question: str
    answer: str
    hops: int
    supporting: list[str]          # passage ids, in path order
    bridges: list[str] = field(default_factory=list)  # linking entities
    path: list[list[str]] = field(default_factory=list)  # [head, relation, tail]
    origin: str = "graph-path"
    checks: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def _facts(path: list[Triple]) -> str:
    return "\n".join(f"{i + 1}. {t.head} | {t.relation} | {t.tail}" for i, t in enumerate(path))


def draft_prompt(path: list[Triple], passages: dict[str, str]) -> str:
    texts = "\n\n".join(f"[{t.passage_id}]\n{passages[t.passage_id]}" for t in path)
    bridges = bridge_entities(path)
    return DRAFT_PROMPT.format(answer=path_answer(path),
                               link_word="things" if len(bridges) > 1 else "thing",
                               bridges=", ".join(bridges) or "none",
                               facts=_facts(path), passages=texts)


def draft_problem(q: Question) -> str | None:
    """What a draft gets wrong that a rewrite can fix, or None."""
    leaked = [b for b in q.bridges if _mentions(q.question, b)]
    if leaked:
        return f'it names the linking thing "{leaked[0]}"'
    if _contains(q.question, q.answer):
        return "it contains its own answer"
    return None


def repair_prompt(q: Question, path: list[Triple], problem: str) -> str:
    return REPAIR_PROMPT.format(problem=problem, answer=q.answer, facts=_facts(path),
                                question=q.question)


def bridge_entities(path: list[Triple]) -> list[str]:
    """Entities that link one fact to the next, as written in the earlier fact."""
    out = []
    for a, b in zip(path, path[1:]):
        later = {normalise_entity(b.head), normalise_entity(b.tail)}
        out.extend(name for name in (a.head, a.tail) if normalise_entity(name) in later)
    return out


def parse_draft(reply: str) -> dict | None:
    match = re.search(r"\{.*\}", reply, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    q, a = str(data.get("question", "")).strip(), str(data.get("answer", "")).strip()
    if not q or not a:
        return None
    return {"question": q, "answer": a}


def question_from_path(qid: str, path: list[Triple], draft: dict) -> Question:
    return Question(
        qid=qid, question=draft["question"], answer=draft["answer"], hops=len(path),
        supporting=[t.passage_id for t in path], bridges=bridge_entities(path),
        path=[[t.head, t.relation, t.tail] for t in path],
    )


def _norm(text: str) -> str:
    """Lower case words and numbers; a full stop is kept only inside a number."""
    text = re.sub(r"[^a-z0-9%.]+", " ", text.lower())
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _contains(haystack: str, needle: str) -> bool:
    return f" {_norm(needle)} " in f" {_norm(haystack)} "


def _stems(text: str) -> str:
    return " ".join(w for w in (normalise_entity(w) for w in _norm(text).split()) if w)


def _mentions(text: str, entity: str) -> bool:
    """Like _contains, but "thrips" also matches "thrip"."""
    stem = _stems(entity)
    return bool(stem) and f" {stem} " in f" {_stems(text)} "


def rule_checks(q: Question, passages: dict[str, str], max_answer_words: int = 12) -> dict:
    """Checks that need no model. Each is True when the question passes."""
    texts = [passages.get(pid) for pid in q.supporting]
    checks = {
        "passages_exist": all(t is not None for t in texts),
        "answer_short": 0 < len(q.answer.split()) <= max_answer_words,
        "answer_in_support": any(t and _contains(t, q.answer) for t in texts),
        "answer_not_in_question": not _contains(q.question, q.answer),
        "bridges_hidden": not any(_mentions(q.question, b) for b in q.bridges),
        "is_question": q.question.rstrip().endswith("?"),
    }
    if q.hops > 1:
        checks["distinct_passages"] = len(set(q.supporting)) == len(q.supporting)
    return checks


def clarity_prompt(q: Question) -> str:
    return CLARITY_PROMPT.format(question=q.question, answer=q.answer)


def off_topic_prompt(q: Question) -> str:
    return OFF_TOPIC_PROMPT.format(question=q.question)


def is_yes(reply: str) -> bool:
    return reply.strip().upper().startswith("YES")


def answer_check_prompt(q: Question, passages: dict[str, str]) -> str:
    texts = "\n\n".join(passages[pid] for pid in q.supporting)
    return ANSWER_CHECK_PROMPT.format(passages=texts, question=q.question)


def same_answer(gold: str, reply: str) -> bool:
    """Loose match used by the answerability filter: one answer contains the
    other once case, punctuation and leading articles are removed."""
    g, r = normalise_entity(_norm(gold)), normalise_entity(_norm(reply))
    if not g or not r or "unanswerable" in r:
        return False
    return f" {g} " in f" {r} " or f" {r} " in f" {g} "


def keep(q: Question) -> bool:
    return bool(q.checks) and all(q.checks.values())


def review_sample(questions: list[Question], n: int = 30, seed: int = 0) -> list[Question]:
    """A sample for a person to check, spread across hop counts in proportion
    to how many questions each has (at least one per hop count present)."""
    rng = random.Random(seed)
    by_hops: dict[int, list[Question]] = {}
    for q in questions:
        by_hops.setdefault(q.hops, []).append(q)
    total = len(questions)
    if total <= n:
        return list(questions)
    quota = {h: max(1, round(n * len(qs) / total)) for h, qs in by_hops.items()}
    while sum(quota.values()) > n:
        biggest = max(quota, key=quota.get)
        quota[biggest] -= 1
    while sum(quota.values()) < n:
        room = [h for h in quota if quota[h] < len(by_hops[h])]
        quota[max(room, key=lambda h: len(by_hops[h]) - quota[h])] += 1
    sample = []
    for h in sorted(by_hops):
        sample.extend(rng.sample(by_hops[h], quota[h]))
    return sample


REVIEW_FIELDS = ["qid", "hops", "question", "answer", "supporting",
                 "correct (y/n)", "answerable from passages (y/n)", "comment"]


def write_review_csv(sample: list[Question], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for q in sample:
            writer.writerow({"qid": q.qid, "hops": q.hops, "question": q.question,
                             "answer": q.answer, "supporting": " ".join(q.supporting)})
