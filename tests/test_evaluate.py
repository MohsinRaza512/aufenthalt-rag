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
