"""Quick automatic scoring. The final evaluation uses an LLM judge checked
against the reference labels (part C); this loose match is for development only."""

from __future__ import annotations

from ragbench.questions import same_answer


def loose_correct(gold: str, also_accept: list[str], answer: str) -> bool:
    return any(same_answer(g, answer) for g in [gold, *also_accept])


def support_recall(supporting: list[str], retrieved: list[str]) -> float:
    """Share of the question's supporting passages that the system retrieved."""
    need = set(supporting)
    return len(need & set(retrieved)) / len(need) if need else 0.0
