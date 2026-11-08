from ragbench.graph import (Triple, build_graph, normalise_entity, parse_triples,
                            sample_paths)
from ragbench.questions import (Question, bridge_entities, draft_prompt, keep,
                                parse_draft, question_from_path, review_sample,
                                rule_checks, same_answer, write_review_csv)

PASSAGES = {
    "a#0": "Maize lethal necrosis is spread by thrips and aphids.",
    "b#0": "Thrips populations rise during long dry spells.",
    "c#0": "Long dry spells are more frequent in Kenya during a negative Indian Ocean Dipole.",
}

PATH = [
    Triple("Maize lethal necrosis", "is spread by", "thrips", "a#0"),
    Triple("thrips", "increase during", "long dry spells", "b#0"),
    Triple("long dry spells", "are more frequent under", "negative Indian Ocean Dipole", "c#0"),
]


def test_normalise_entity():
    assert normalise_entity("  The Fall Armyworms. ") == "fall armyworm"
    assert normalise_entity("grass") == "grass"
    assert normalise_entity("virus") == "virus"
    assert normalise_entity("Maize") == "maize"


def test_parse_triples_skips_bad_items():
    reply = 'Here you go: [["maize", "needs", "rain"], ["x"], ["Maize", "is", "maize"], [1, 2, 3]]'
    triples = parse_triples(reply, "p#1")
    assert triples == [Triple("maize", "needs", "rain", "p#1")]
    assert parse_triples("no list here", "p") == []
    assert parse_triples("[not json", "p") == []


def test_sample_paths_use_distinct_passages_and_avoid_hubs():
    triples = list(PATH)
    # a hub: many facts about Kenya, each from its own passage
    triples += [Triple("Kenya", "grows", f"crop {i}", f"k#{i}") for i in range(50)]
    triples.append(Triple("thrips", "found in", "Kenya", "d#0"))
    graph = build_graph(triples)
    paths = sample_paths(graph, hops=3, n=20, seed=1, max_degree=10)
    assert paths
    for path in paths:
        assert len(path) == 3
        assert len({t.passage_id for t in path}) == 3
        bridges = bridge_entities(path)
        assert "kenya" not in bridges
    assert len({frozenset(p) for p in paths}) == len(paths)


def test_bridge_entities_and_prompt():
    assert bridge_entities(PATH) == ["thrips", "long dry spells"]
    prompt = draft_prompt(PATH, PASSAGES)
    assert '"negative Indian Ocean Dipole"' in prompt
    assert "[b#0]" in prompt and "Thrips populations" in prompt


def test_parse_draft():
    assert parse_draft('x {"question": "Q?", "answer": "A"} y') == {"question": "Q?", "answer": "A"}
    assert parse_draft('{"question": "", "answer": "A"}') is None
    assert parse_draft("nothing") is None


def make_question(question, answer="negative Indian Ocean Dipole"):
    return question_from_path("q1", PATH, {"question": question, "answer": answer})


def test_rule_checks_pass_a_good_question():
    q = make_question("Which climate driver makes the conditions that favour the insects "
                      "spreading maize lethal necrosis more common in Kenya?")
    q.checks = rule_checks(q, PASSAGES)
    assert keep(q), q.checks


def test_rule_checks_catch_leaks_and_bad_answers():
    leak = make_question("When are thrips most common?")
    assert rule_checks(leak, PASSAGES)["bridges_hidden"] is False
    given = make_question("Is the negative Indian Ocean Dipole linked to maize disease?")
    assert rule_checks(given, PASSAGES)["answer_not_in_question"] is False
    unsupported = make_question("What drives it?", answer="La Niña")
    assert rule_checks(unsupported, PASSAGES)["answer_in_support"] is False
    missing = Question("q", "Q?", "A", 2, ["a#0", "zz#9"])
    assert rule_checks(missing, PASSAGES)["passages_exist"] is False
    assert keep(Question("q", "Q?", "A", 1, ["a#0"])) is False  # never checked


def test_same_answer():
    assert same_answer("negative Indian Ocean Dipole", "A negative Indian Ocean Dipole.")
    assert same_answer("Thrips", "thrips")
    assert not same_answer("thrips", "aphids")
    assert not same_answer("thrips", "UNANSWERABLE")


def test_review_sample_spreads_over_hop_counts(tmp_path):
    qs = ([Question(f"s{i}", "Q?", "A", 1, ["a#0"]) for i in range(50)]
          + [Question(f"t{i}", "Q?", "A", 2, ["a#0", "b#0"]) for i in range(80)]
          + [Question(f"u{i}", "Q?", "A", 3, ["a#0", "b#0", "c#0"]) for i in range(20)])
    sample = review_sample(qs, n=30, seed=0)
    assert len(sample) == 30
    assert len({q.qid for q in sample}) == 30
    counts = {h: sum(q.hops == h for q in sample) for h in (1, 2, 3)}
    assert counts == {1: 10, 2: 16, 3: 4}
    assert review_sample(qs[:5], n=30) == qs[:5]
    out = tmp_path / "review.csv"
    write_review_csv(sample, out)
    assert out.read_text().splitlines()[0].startswith("qid,hops,question,answer")
