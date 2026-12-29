"""An LLM judge for answers, and agreement statistics against the reference labels."""

from __future__ import annotations

JUDGE_PROMPT = """You are marking answers to a quiz. Decide whether the given answer means the
same as the reference answer. Wording, abbreviations, extra detail and missing
articles do not matter. A different thing, a vaguer category, or a list that
does not include the reference is wrong.

Question: {question}
Reference answer: {reference}
Given answer: {answer}

Reply CORRECT or WRONG."""


def judge_prompt(question: str, reference: str, also_accept: list[str], answer: str) -> str:
    ref = reference + "".join(f" (also accept: {a})" for a in also_accept)
    return JUDGE_PROMPT.format(question=question, reference=ref, answer=answer)


def parse_verdict(reply: str) -> bool:
    return reply.strip().upper().startswith("CORRECT")


def agreement(a: list[bool], b: list[bool]) -> tuple[float, float]:
    """Share of items where two labellings agree, and Cohen's kappa."""
    if len(a) != len(b) or not a:
        raise ValueError("need two non-empty labellings of the same length")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    kappa = 1.0 if expected == 1 else (observed - expected) / (1 - expected)
    return observed, kappa
