import json
from pathlib import Path

import pytest

from aufenthalt_rag.chunk import load_chunks
from aufenthalt_rag.evaluate import evaluate, first_hit_rank, summarize
from aufenthalt_rag.retrieve import KeywordSearch


def test_rank_of_first_gold_paragraph():
    assert first_hit_rank(["a", "b", "c"], ["c", "b"]) == 2
    assert first_hit_rank(["a"], ["z"]) is None


def test_summary_numbers():
    s = summarize([1, 2, None, 10])
    assert (s["hit@1"], s["hit@5"]) == (0.25, 0.5)
    assert s["mrr@10"] == pytest.approx((1 + 0.5 + 0.1) / 4)


def test_every_gold_paragraph_exists_in_the_corpus():
    known = {c.paragraph_id for c in load_chunks()}
    for line in Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines():
        assert set(json.loads(line)["gold"]) <= known


def test_unanswerable_questions_are_not_scored():
    questions = [
        {"id": "1", "lang": "de", "question": "Was regelt § 18c?", "gold": ["AufenthG § 18c"]},
        {"id": "2", "lang": "de", "question": "BAföG?", "gold": []},
    ]
    assert evaluate(KeywordSearch(load_chunks()), questions)["all"]["questions"] == 1


def test_answer_summary():
    from aufenthalt_rag.evaluate_answers import summarize as summarize_answers

    questions = [
        {"id": "1", "gold": ["A § 1"], "fact": "140"},
        {"id": "2", "gold": ["A § 2"], "fact": ""},
        {"id": "3", "gold": [], "fact": ""},
    ]
    row = {"answer": "140 days", "refused_because": "", "sources": ["A § 1"], "grade": "correct"}
    rows = [
        row | {"id": "1"},
        row | {"id": "2", "refused_because": "x", "grade": ""},
        row | {"id": "3", "refused_because": "x", "grade": ""},
    ]
    s = summarize_answers(questions, rows)
    assert (s["answered"], s["fact is in the answer"], s["correctly refused"]) == (1, 1, 1)
    assert s["grades of shown answers"] == {"correct": 1}
