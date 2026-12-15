"""Measure each search method on eval/questions.jsonl.

Usage: python -m aufenthalt_rag.evaluate [--methods keyword] [--out eval/results/rerank.json]
"""

import argparse
import json
import time
from pathlib import Path

from .chunk import load_chunks
from .retrieve import METHODS, build_searchers


def first_hit_rank(found: list[str], gold: list[str]) -> int | None:
    return next((rank for rank, pid in enumerate(found, 1) if pid in gold), None)


def summarize(ranks: list[int | None]) -> dict:
    n = len(ranks)
    return {
        "questions": n,
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@5": sum(r is not None and r <= 5 for r in ranks) / n,
        "mrr@10": sum(1 / r for r in ranks if r) / n,
    }


def evaluate(searcher, questions: list[dict]) -> dict:
    """Only questions with a gold paragraph count. The others test refusal, in a later step."""
    details, seconds = [], []
    for q in (q for q in questions if q["gold"]):
        start = time.perf_counter()
        found = [h.chunk.paragraph_id for h in searcher.search(q["question"], 10)]
        seconds.append(time.perf_counter() - start)
        rank = first_hit_rank(found, q["gold"])
        details.append({"id": q["id"], "lang": q["lang"], "rank": rank, "top3": found[:3]})
    result = {"all": summarize([d["rank"] for d in details])}
    for lang in sorted({d["lang"] for d in details}):
        result[lang] = summarize([d["rank"] for d in details if d["lang"] == lang])
    result["median_ms"] = round(sorted(seconds)[len(seconds) // 2] * 1000, 1)
    result["details"] = details
    return result


def table(results: dict) -> str:
    rows = ["| Method | Questions | n | hit@1 | hit@5 | MRR@10 |", "|---|---|---|---|---|---|"]
    for name, result in results.items():
        for group in ("all", "en", "de"):
            if s := result.get(group):
                rows.append(
                    f"| {name} | {group} | {s['questions']} | {s['hit@1']:.0%} "
                    f"| {s['hit@5']:.0%} | {s['mrr@10']:.2f} |"
                )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lines = Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines]
    searchers = build_searchers(load_chunks(), args.methods)
    results = {name: evaluate(s, questions) for name, s in searchers.items()}
    print(table(results))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
