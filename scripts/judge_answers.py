"""Judge every answer in results/answers.jsonl with the LLM judge, and compare
the judge and the loose match with the reference labels in data/answer_labels.csv.

UNANSWERABLE replies are always wrong (every question has an answer), so only
real answers are sent to the judge and compared.

    python scripts/judge_answers.py      # -> results/judgements.jsonl
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ragbench.judge import agreement, judge_prompt, parse_verdict  # noqa: E402
from ragbench.llm import generate  # noqa: E402
from ragbench.score import loose_correct  # noqa: E402
from ragbench.systems import is_unanswerable  # noqa: E402

OUT = ROOT / "results/judgements.jsonl"
questions = {}
for name in ("benchmark.jsonl", "independent_questions.jsonl"):
    for line in open(ROOT / "data" / name, encoding="utf-8"):
        q = json.loads(line)
        questions[q["qid"]] = q
done = {(r["system"], r["qid"]) for r in map(json.loads, open(OUT))} if OUT.exists() else set()
for line in open(ROOT / "results/answers.jsonl", encoding="utf-8"):
    r = json.loads(line)
    q = questions.get(r["qid"])
    if not q or (r["system"], r["qid"]) in done:
        continue
    if is_unanswerable(r["answer"]):
        verdict = False
    else:
        reply = generate(judge_prompt(q["question"], q["answer"], q["checks"].get("also_accept", []), r["answer"]),
                         max_tokens=3, temperature=0.0)
        verdict = parse_verdict(reply.text)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps({"system": r["system"], "qid": r["qid"], "judge": verdict}) + "\n")

judge = {(r["system"], r["qid"]): r["judge"] for r in map(json.loads, open(OUT))}
answers = {(r["system"], r["qid"]): r["answer"] for r in map(json.loads, open(ROOT / "results/answers.jsonl"))}
labels = {(r["system"], r["qid"]): r["correct"] == "y"
          for r in csv.DictReader(open(ROOT / "data/answer_labels.csv", encoding="utf-8"))}
keys = [k for k in labels if not is_unanswerable(answers[k])]
reference = [labels[k] for k in keys]
loose = [loose_correct(questions[k[1]]["answer"], questions[k[1]]["checks"].get("also_accept", []), answers[k])
         for k in keys]
for name, auto in (("LLM judge", [judge[k] for k in keys]), ("loose match", loose)):
    agree, kappa = agreement(reference, auto)
    fp = sum(a and not h for a, h in zip(auto, reference))
    fn = sum(h and not a for a, h in zip(auto, reference))
    print(f"{name:12} agreement {agree:.0%}  kappa {kappa:.2f}  "
          f"called correct but wrong {fp}  called wrong but correct {fn}  (n={len(keys)})")
