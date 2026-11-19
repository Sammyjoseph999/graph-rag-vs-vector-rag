import pytest

from ragbench.judge import agreement, judge_prompt, parse_verdict


def test_judge_prompt_and_verdict():
    text = judge_prompt("Q?", "Peru", ["Lima"], "peru")
    assert "Reference answer: Peru (also accept: Lima)" in text and "Given answer: peru" in text
    assert parse_verdict(" correct") and not parse_verdict("WRONG")


def test_agreement_and_kappa():
    assert agreement([True, False], [True, False]) == (1.0, 1.0)
    observed, kappa = agreement([True, True, False, False], [True, False, False, False])
    assert observed == 0.75 and kappa == pytest.approx(0.5)
    with pytest.raises(ValueError):
        agreement([True], [])
