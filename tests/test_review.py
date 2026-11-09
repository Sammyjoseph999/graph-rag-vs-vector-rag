import pytest

from ragbench.questions import Question
from ragbench.review import apply_review


def q(qid, hops=2):
    return Question(qid, "Q?", "a", hops, ["p#1", "p#2"][:hops], bridges=["b"], path=[["x", "r", "y"]])


def row(verdict, passage="", fixed="", also=""):
    return {"verdict": verdict, "answer_passage": passage, "fixed_answer": fixed, "also_accept": also}


def test_apply_review_keeps_drops_and_relabels():
    out = apply_review([q("a"), q("b"), q("c")], {
        "a": row("keep", fixed="better"),
        "b": row("drop"),
        "c": row("single", passage="p#2", also="x; y"),
    })
    assert [x.qid for x in out] == ["a", "c"]
    assert out[0].answer == "better" and out[0].hops == 2
    assert out[1].hops == 1 and out[1].supporting == ["p#2"] and out[1].bridges == []
    assert out[1].checks["also_accept"] == ["x", "y"]


def test_apply_review_rejects_missing_verdict_and_wrong_passage():
    with pytest.raises(ValueError):
        apply_review([q("a")], {})
    with pytest.raises(ValueError):
        apply_review([q("a")], {"a": row("single", passage="other#9")})
