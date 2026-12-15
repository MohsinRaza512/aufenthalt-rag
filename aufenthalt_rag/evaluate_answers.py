"""Let the model answer every test question and measure what comes out.

python -m aufenthalt_rag.evaluate_answers run       writes eval/results/answers.jsonl (slow)
python -m aufenthalt_rag.evaluate_answers summary   prints the table

Whether an answer is right cannot be measured with a simple rule. The field "grade" is filled in
by reading the answer next to the law text: correct, partly, wrong.
"""

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

from .answer import MODEL, Answerer

OUT = Path("eval/results/answers.jsonl")


def read(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def run() -> None:
    from .chunk import load_chunks
    from .retrieve import build_searchers

    answerer = Answerer(build_searchers(load_chunks(), ("rerank",))["rerank"])
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for q in read("eval/questions.jsonl"):
            start = time.perf_counter()
            answer = answerer(q["question"])
            row = {
                "id": q["id"],
                "model": MODEL,
                "answer": answer.text,
                "refused_because": answer.refused_because,
                "sources": sorted({h.chunk.paragraph_id for h in answer.sources}),
                "seconds": round(time.perf_counter() - start, 1),
                "grade": "",
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


def summarize(questions: list[dict], rows: list[dict]) -> dict:
    by_id = {q["id"]: q for q in questions}
    answerable = [r for r in rows if by_id[r["id"]]["gold"]]
    unanswerable = [r for r in rows if not by_id[r["id"]]["gold"]]
    shown = [r for r in answerable if not r["refused_because"]]
    facts = [r for r in answerable if by_id[r["id"]]["fact"]]
    return {
        "answerable": len(answerable),
        "answered": len(shown),
        "cites the gold paragraph": sum(
            bool(set(r["sources"]) & set(by_id[r["id"]]["gold"])) for r in shown
        ),
        "with a checkable fact": len(facts),
        "fact is in the answer": sum(
            not r["refused_because"] and bool(re.search(by_id[r["id"]]["fact"], r["answer"]))
            for r in facts
        ),
        "grades of shown answers": dict(Counter(r["grade"] or "not graded" for r in shown)),
        "unanswerable": len(unanswerable),
        "correctly refused": sum(bool(r["refused_because"]) for r in unanswerable),
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    for name, value in summarize(read("eval/questions.jsonl"), read(OUT)).items():
        print(f"{name}: {value}")
