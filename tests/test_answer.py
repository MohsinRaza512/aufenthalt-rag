from aufenthalt_rag.answer import NOT_FOUND, Answerer, build_prompt, check, numbers_in
from aufenthalt_rag.chunk import Chunk
from aufenthalt_rag.retrieve import Hit

HITS = [
    Hit(Chunk("AufenthG § 16b", "Studium", "", "bis zu 140 Arbeitstage im Jahr"), 1.0),
    Hit(Chunk("StAG § 10", "", "", "seit fünf Jahren, 45,3 Prozent"), 0.5),
]


def test_good_answer_passes():
    a = check("Up to 140 working days per year [1].", HITS)
    assert a.refused_because == "" and [h.chunk.paragraph_id for h in a.sources] == [
        "AufenthG § 16b"
    ]


def test_model_can_refuse():
    assert check(NOT_FOUND, HITS).refused_because


def test_answer_without_a_real_source_is_refused():
    assert "cites no source" in check("140 days.", HITS).refused_because
    assert "cites no source" in check("140 days [7].", HITS).refused_because


def test_invented_number_is_refused():
    assert "120" in check("Up to 120 days [1].", HITS).refused_because


def test_number_must_be_in_the_source_that_is_cited():
    assert check("Up to 140 days [2].", HITS).refused_because


def test_number_words_and_decimal_commas_match():
    assert check("After 5 years, 45.3 percent [2].", HITS).refused_because == ""
    assert numbers_in("zwölf Monate") == {"12"}


def test_prompt_contains_sources_and_language():
    prompt = build_prompt("Wie viele Tage darf ich arbeiten?", HITS)
    assert "[1] AufenthG § 16b" in prompt and prompt.endswith("Answer in German.")


def test_answerer_connects_search_model_and_checks():
    class Search:
        def passages(self, question, k):
            return HITS[:k]

    answerer = Answerer(Search(), generate=lambda system, user: "140 days [1].", sources=1)
    assert answerer("How many days?").sources == HITS[:1]


def test_polite_refusals_count_as_refusals():
    for text in (
        "This is not directly specified in the provided sources. [1]",
        "There is no direct mention of licences in the sources. [1]",
        "Das ist in den Quellen nicht angegeben [1].",
    ):
        assert "found no answer" in check(text, HITS).refused_because


def test_number_from_the_question_is_allowed():
    assert check("At 17 she needs German [1].", HITS).refused_because
    assert not check("At 17 she needs German [1].", HITS, "She is 17.").refused_because


def test_source_labels_match_the_text():
    answer = check("After 5 years [2].", HITS)
    assert answer.cited == [2] and answer.sources == [HITS[1]]
