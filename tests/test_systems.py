import numpy as np

from ragbench.graph import Triple
from ragbench.llm import Reply
from ragbench.score import loose_correct, support_recall
from ragbench.systems import (AgentRAG, GraphRAG, GraphRetriever, VectorIndex, VectorRAG, clean_answer,
                              is_unanswerable)

VOCAB = ["rwanda", "flood", "banana", "highland", "maize", "rust", "ug99", "kenya", "sr21", "wheat"]


def encode(texts):
    return np.array([[t.lower().count(w) + 0.01 for w in VOCAB] for t in texts], dtype=float)


def rerank(query, texts):
    q = set(query.lower().split())
    return [len(q & set(t.lower().split())) for t in texts]


PASSAGES = {
    "a#1": "In May 2020 floods killed 80 people in Rwanda .",
    "b#1": "East African Highland banana is grown in Rwanda and Uganda .",
    "c#1": "Ug99 is a wheat stem rust race first found in Uganda , avirulent on Sr21 .",
    "d#1": "Maize is grown widely in Kenya .",
}


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return Reply(self.replies.pop(0), prompt_tokens=10, completion_tokens=2, seconds=0.0)


def test_clean_answer_and_unanswerable():
    assert clean_answer('Answer: "Rwanda"\nbecause...') == "Rwanda"
    assert is_unanswerable("UNANSWERABLE") and is_unanswerable("") and not is_unanswerable("Rwanda")


def test_vector_search_and_answer():
    index = VectorIndex(PASSAGES, encode, rerank)
    assert index.search("Which rust race is avirulent on Sr21 ?", k=1) == ["c#1"]
    assert index.search("rust Sr21", k=1, exclude={"c#1"}) != ["c#1"]
    llm = FakeLLM(["Ug99"])
    result = VectorRAG(index, PASSAGES, llm, k=2).answer("Which rust race is avirulent on Sr21 ?")
    assert result.answer == "Ug99" and result.llm_calls == 1 and result.prompt_tokens == 10
    assert "[1] Ug99 is a wheat stem rust race" in llm.prompts[0]


def test_graph_links_entities_and_passes_facts():
    triples = [Triple("Rwanda", "had", "floods in May 2020", "a#1"),
               Triple("East African Highland banana", "is grown in", "Rwanda", "b#1"),
               Triple("Ug99", "is avirulent on", "Sr21", "c#1")]
    retriever = GraphRetriever(triples, PASSAGES, encode, rerank, min_similarity=2.0)
    assert retriever.link("Where are East African Highland bananas grown?") == ["east african highland banana"]
    ids, facts, seeds = retriever.retrieve("Which country growing East African Highland bananas had floods?", k=2)
    assert set(ids) == {"a#1", "b#1"}
    assert "Rwanda | had | floods in May 2020" in facts
    llm = FakeLLM(["Rwanda"])
    result = GraphRAG(retriever, PASSAGES, llm, k=2).answer("Which country growing East African Highland bananas had floods?")
    assert result.answer == "Rwanda" and "Facts from a knowledge graph" in llm.prompts[0]


def test_agent_rewrites_until_it_can_answer():
    index = VectorIndex(PASSAGES, encode, rerank)
    # round 1: grade 1 passage, answer fails, rewrite; round 2: grade, answer
    llm = FakeLLM(["NO", "UNANSWERABLE", "Rwanda floods", "YES", "Rwanda"])
    agent = AgentRAG(index, PASSAGES, llm, k_per_search=1, max_rounds=3)
    result = agent.answer("Which banana country had floods in 2020?")
    assert result.answer == "Rwanda"
    assert result.queries == ["Which banana country had floods in 2020?", "Rwanda floods"]
    assert result.llm_calls == 5 and result.retrieved == ["b#1"]  # a#1 was graded NO in round 1


def test_agent_stops_after_max_rounds():
    index = VectorIndex(PASSAGES, encode, rerank)
    llm = FakeLLM(["NO", "UNANSWERABLE", "q2", "NO", "UNANSWERABLE"])
    result = AgentRAG(index, PASSAGES, llm, k_per_search=1, max_rounds=2).answer("Unknown thing?")
    assert is_unanswerable(result.answer) and len(result.queries) == 2


def test_scoring():
    assert loose_correct("Ug99", [], "ug99") and loose_correct("Peru", ["Lima"], "Lima")
    assert not loose_correct("Ug99", [], "UNANSWERABLE")
    assert support_recall(["a", "b"], ["b", "c"]) == 0.5
