import numpy as np

from aufenthalt_rag.chunk import Chunk
from aufenthalt_rag.retrieve import DenseSearch, HybridSearch, KeywordSearch, tokenize


def chunk(pid, text):
    return Chunk(pid, "", "", text)


CHUNKS = [
    chunk("A § 1", "Blaue Karte Gehalt"),
    chunk("A § 1", "Blaue Karte Arbeitgeber"),
    chunk("A § 2", "Studium Arbeitstage"),
    chunk("A § 18g", "Familie Nachzug"),
    # BM25 gives a word weight 0 when half of all chunks contain it, so add some others.
    chunk("B § 1", "Gebühren Visum"),
    chunk("B § 2", "Passpflicht Ausweis"),
]


def fake_encode(texts):
    """Stand-in for the model: one axis per topic, so tests need no download."""
    topics = [("karte", "card"), ("studium", "student"), ("familie", "family")]
    v = np.array([[float(any(w in t.lower() for w in ws)) for ws in topics] for t in texts])
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def ids(hits):
    return [h.chunk.paragraph_id for h in hits]


def test_paragraph_sign_and_number_are_one_token():
    assert tokenize("Was regelt § 18g?") == ["was", "regelt", "§18g"]


def test_keyword_finds_a_paragraph_number():
    assert ids(KeywordSearch(CHUNKS).search("§ 18g"))[0] == "A § 18g"


def test_keyword_returns_nothing_without_shared_words():
    assert KeywordSearch(CHUNKS).search("salary") == []


def test_each_paragraph_appears_once():
    assert ids(KeywordSearch(CHUNKS).search("Blaue Karte")).count("A § 1") == 1


def test_dense_search_crosses_languages():
    assert ids(DenseSearch(CHUNKS, fake_encode).search("student jobs"))[0] == "A § 2"


def test_hybrid_rewards_agreement():
    both = HybridSearch(DenseSearch(CHUNKS, fake_encode), KeywordSearch(CHUNKS))
    assert ids(both.search("card for Studium Arbeitstage"))[0] == "A § 2"


def test_cached_vectors_are_reused(tmp_path):
    calls = []

    def counting_encode(texts):
        calls.append(len(texts))
        return fake_encode(texts)

    DenseSearch(CHUNKS, counting_encode, tmp_path)
    DenseSearch(CHUNKS, counting_encode, tmp_path)
    assert calls == [len(CHUNKS)]
