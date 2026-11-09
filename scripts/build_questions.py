"""Build the benchmark questions from the fetched corpus.

Needs the local model served with an OpenAI-compatible API, e.g.
    mlx_lm.server --model <path to Qwen2.5-7B-Instruct-4bit> --port 8080

Stages (each saves its output, and a re-run skips work already done):
    passages  split data/text/*.txt into data/passages.jsonl
    triples   extract facts from passages into data/triples.jsonl
    draft     sample 1-, 2- and 3-step paths and draft a question for each
    check     rule checks, a clarity check by the model, then the model answers
              from the supporting passages
    select    pick the final set and the review sample

    python scripts/build_questions.py all
    python scripts/build_questions.py triples --limit 200
    python scripts/build_questions.py triples --retry-empty
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ragbench.graph import (FALLBACK_PROMPT, TRIPLE_PROMPT, Triple, build_graph, named_entities, parse_triples,
                            sample_paths)  # noqa: E402
from ragbench.llm import LLMError, generate  # noqa: E402
from ragbench.questions import (Question, answer_check_prompt, clarity_prompt, draft_problem,  # noqa: E402
                                draft_prompt, is_yes, keep, repair_prompt, off_topic_prompt,  # noqa: E402
                                parse_draft, question_from_path, review_sample,
                                rule_checks, same_answer, write_review_csv)
from ragbench.sources import TEXT_DIR, load_sources  # noqa: E402
from ragbench.text import split_passages  # noqa: E402

DATA = ROOT / "data"
PASSAGES = DATA / "passages.jsonl"
TRIPLES = DATA / "triples.jsonl"
DRAFTS = DATA / "drafts.jsonl"
CHECKED = DATA / "checked.jsonl"
QUESTIONS = DATA / "questions.jsonl"
REVIEW = DATA / "review_sample.csv"

# Candidate paths to draft from, per hop count. More than needed, since
# many drafts fail the checks: with the local 7B model, most multi-step drafts
# name the linking entity or cannot be answered from the passages.
CANDIDATES = {1: 150, 2: 700, 3: 500}
# Extra rounds of multi-step candidates from fresh paths, used when the first round
# leaves too few multi-step questions after the checks. Round r uses seed + 1000 * r
# and question ids like "r2-h2-000"; paths already drafted are skipped.
EXTRA_ROUND = {2: 900, 3: 1200}
# Final set: about 150 questions, about 100 of them multi-step.
TARGET = {1: 50, 2: 60, 3: 40}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def stage_passages() -> None:
    rows = []
    for source in load_sources():
        if not source.text_path.exists():
            continue
        text = source.text_path.read_text(encoding="utf-8")
        for p in split_passages(source.doc_id, text):
            rows.append(asdict(p))
    PASSAGES.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                        encoding="utf-8")
    docs = Counter(r["doc_id"] for r in rows)
    print(f"{len(rows)} passages from {len(docs)} documents")


def load_passages() -> dict[str, str]:
    return {r["passage_id"]: r["text"] for r in read_jsonl(PASSAGES)}


def stage_triples(limit: int | None, retry_empty: bool = False) -> None:
    passages = read_jsonl(PASSAGES)
    rows = read_jsonl(TRIPLES)
    prompt, prompt_name = TRIPLE_PROMPT, "main"
    if retry_empty:  # run passages that gave no facts once more, with the broader prompt
        prompt, prompt_name = FALLBACK_PROMPT, "fallback"
        rows = [r for r in rows if r["triples"]]
        TRIPLES.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                           encoding="utf-8")
    done = {r["passage_id"] for r in rows}
    todo = [p for p in passages if p["passage_id"] not in done]
    if limit is not None:
        todo = todo[:limit]
    print(f"{len(done)} passages done, {len(todo)} to go")
    seconds = 0.0
    for i, p in enumerate(todo, 1):
        try:
            reply = generate(prompt.format(passage=p["text"]), max_tokens=600)
        except LLMError as exc:
            print(f"{p['passage_id']}: {exc}")
            continue
        seconds += reply.seconds
        triples = parse_triples(reply.text, p["passage_id"])
        append_jsonl(TRIPLES, {"passage_id": p["passage_id"],
                               "triples": [[t.head, t.relation, t.tail] for t in triples],
                               "prompt": prompt_name,
                               "seconds": round(reply.seconds, 2)})
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}, {seconds / i:.1f} s per passage")


def load_triples() -> list[Triple]:
    return [Triple(h, r, t, row["passage_id"])
            for row in read_jsonl(TRIPLES) for h, r, t in row["triples"]]


def path_key(path) -> tuple:
    return tuple((t[0], t[1], t[2]) if isinstance(t, (list, tuple)) else (t.head, t.relation, t.tail) for t in path)


def stage_draft(seed: int, round_: int = 1, named: bool = False) -> None:
    passages = load_passages()
    triples = load_triples()
    graph = build_graph(triples)
    bridges = named_entities(triples) if named else None
    print(f"graph: {graph.number_of_nodes()} entities, {graph.number_of_edges()} facts")
    existing = read_jsonl(DRAFTS)
    done = {r["qid"] for r in existing}
    seen_paths = {path_key(r["question"]["path"]) for r in existing if r.get("question")}
    plan = CANDIDATES if round_ == 1 else EXTRA_ROUND
    prefix = "" if round_ == 1 else f"r{round_}-"
    for hops, n in plan.items():
        paths = sample_paths(graph, hops=hops, n=n, seed=seed + hops + 1000 * (round_ - 1), bridges=bridges)
        if round_ > 1:
            paths = [p for p in paths if path_key(p) not in seen_paths]
        print(f"{hops}-step paths: {len(paths)}")
        for i, path in enumerate(paths):
            qid = f"{prefix}h{hops}-{i:03d}"
            if qid in done:
                continue
            try:
                reply = generate(draft_prompt(path, passages), max_tokens=200, temperature=0.3)
            except LLMError as exc:
                print(f"{qid}: {exc}")
                continue
            draft = parse_draft(reply.text)
            row = {"qid": qid, "draft_ok": draft is not None, "repaired": False}
            if draft:
                q = question_from_path(qid, path, draft)
                problem = draft_problem(q)
                if problem:  # one rewrite, told exactly what is wrong
                    try:
                        fixed = parse_draft(generate(repair_prompt(q, path, problem),
                                                     max_tokens=200, temperature=0.3).text)
                    except LLMError:
                        fixed = None
                    if fixed:
                        q = question_from_path(qid, path, fixed)
                        row["repaired"] = True
                row["question"] = asdict(q)
            append_jsonl(DRAFTS, row)


def stage_check() -> None:
    passages = load_passages()
    done = {r["qid"] for r in read_jsonl(CHECKED)}
    for row in read_jsonl(DRAFTS):
        if not row["draft_ok"] or row["qid"] in done:
            continue
        q = Question(**row["question"])
        q.checks = rule_checks(q, passages)
        if all(q.checks.values()):
            # The corpus articles also cover history and politics; keep the benchmark on its subject.
            q.checks["on_topic"] = not is_yes(generate(off_topic_prompt(q), max_tokens=5).text)
        if all(q.checks.values()):
            q.checks["clear"] = is_yes(generate(clarity_prompt(q), max_tokens=5).text)
        if all(q.checks.values()):
            reply = generate(answer_check_prompt(q, passages), max_tokens=40)
            q.checks["answerable_from_support"] = same_answer(q.answer, reply.text)
            if q.hops > 1:
                # A multi-step question should not be answerable from its last passage alone.
                last_only = Question(q.qid, q.question, q.answer, 1, q.supporting[-1:])
                reply = generate(answer_check_prompt(last_only, passages), max_tokens=40)
                q.checks["needs_every_passage"] = not same_answer(q.answer, reply.text)
        append_jsonl(CHECKED, asdict(q))


def stage_select(seed: int) -> None:
    checked = [Question(**r) for r in read_jsonl(CHECKED)]
    drafts = read_jsonl(DRAFTS)
    fails = Counter(name for q in checked for name, ok in q.checks.items() if not ok)
    print(f"drafted {len(drafts)}, parsed {sum(r['draft_ok'] for r in drafts)}, "
          f"checked {len(checked)}, kept {sum(keep(q) for q in checked)}")
    print("checks failed:", dict(fails.most_common()))
    rng = random.Random(seed)
    chosen: list[Question] = []
    for hops, n in TARGET.items():
        kept = [q for q in checked if q.hops == hops and keep(q)]
        # one question per answer, so no answer dominates
        seen, unique = set(), []
        for q in kept:
            key = q.answer.lower().strip()
            if key not in seen:
                seen.add(key)
                unique.append(q)
        rng.shuffle(unique)
        chosen.extend(sorted(unique[:n], key=lambda q: q.qid))
        print(f"{hops}-step: {len(kept)} kept, {len(unique)} with distinct answers, {min(n, len(unique))} chosen")
    QUESTIONS.write_text("".join(q.to_json() + "\n" for q in chosen), encoding="utf-8")
    write_review_csv(review_sample(chosen, n=30, seed=seed), REVIEW)
    print(f"{len(chosen)} questions -> {QUESTIONS.relative_to(ROOT)}; 30 for review -> {REVIEW.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["passages", "triples", "draft", "check", "select", "all"])
    parser.add_argument("--limit", type=int, default=None, help="triples: passages to process")
    parser.add_argument("--retry-empty", action="store_true",
                        help="triples: redo passages that gave no facts, with a broader prompt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--round", type=int, default=1, dest="round_",
                        help="draft: 1 for the main candidates, 2+ for extra multi-step rounds")
    parser.add_argument("--named-bridges", action="store_true",
                        help="draft: link facts only through names (see named_entities)")
    args = parser.parse_args()
    if not any(TEXT_DIR.glob("*.txt")):
        raise SystemExit("No documents in data/text/. Run scripts/fetch_corpus.py first.")
    stages = ["passages", "triples", "draft", "check", "select"] if args.stage == "all" else [args.stage]
    for stage in stages:
        print(f"== {stage}")
        if stage == "passages":
            stage_passages()
        elif stage == "triples":
            stage_triples(args.limit, args.retry_empty)
        elif stage == "draft":
            stage_draft(args.seed, args.round_, args.named_bridges)
        elif stage == "check":
            stage_check()
        else:
            stage_select(args.seed)


if __name__ == "__main__":
    main()
