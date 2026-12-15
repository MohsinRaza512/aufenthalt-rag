import json
from pathlib import Path

from aufenthalt_rag.translate import is_german, split_sentences


def test_language_check_is_right_for_every_test_question():
    for line in Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        assert is_german(q["question"]) == (q["lang"] == "de"), q["question"]


def test_sentences_are_kept():
    assert split_sentences("I graduated. Can I stay?") == ["I graduated.", "Can I stay?"]
