"""Reproduce the report tables from the per-question metrics, without API access."""
from collections import Counter
import csv
from pathlib import Path
from statistics import mean


def summarize():
    with Path(__file__).with_name("metrics.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    models = ("BGE", "E5", "v4")
    ids = {r["question_id"] for r in rows}
    pairs = Counter((r["question_id"], r["model"]) for r in rows)
    if len(ids) != 60 or pairs != Counter((qid, model) for qid in ids for model in models):
        raise ValueError("Expected one record for every question and model")
    print("model  recall5  all5  recall10  all10  sent10  full_sent  ms  EM  F1  abstain")
    for model in models:
        group = [r for r in rows if r["model"] == model]

        def avg(key):
            return mean(float(r[key]) for r in group)

        def count(key):
            return sum(float(r[key]) == 1 for r in group)

        print(model, f"{avg('recall5'):.2%}", count("all5"), f"{avg('recall10'):.2%}",
              count("all10"), f"{avg('sentence_coverage10'):.2%}", count("sentence_coverage10"),
              round(avg("retrieval_ms")), f"{avg('em'):.2%}", f"{avg('f1'):.2%}", count("abstain"))
    print("type  records  all10  exact")
    for kind in sorted({r["question_type"] for r in rows}):
        group = [r for r in rows if r["question_type"] == kind]
        print(kind, len(group), sum(int(r["all10"]) for r in group), sum(int(r["em"]) for r in group))
    print("all10  records  exact  answered_but_not_exact  abstain")
    for status in ("1", "0"):
        group = [r for r in rows if r["all10"] == status]
        exact = sum(int(r["em"]) for r in group)
        abstain = sum(int(r["abstain"]) for r in group)
        print(status, len(group), exact, len(group) - exact - abstain, abstain)


if __name__ == "__main__":
    summarize()
