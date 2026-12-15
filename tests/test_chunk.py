from aufenthalt_rag.chunk import load_chunks, split_absaetze, split_long


def test_one_chunk_per_absatz():
    text = "(1) Erster Satz nach Absatz (2) bleibt.\n\n(2) Zweiter.\n\n(2a) Dritter."
    assert [a[:4] for a in split_absaetze(text)] == ["(1) ", "(2) ", "(2a)"]


def test_long_text_is_split_without_losing_words():
    text = "\n".join(f"{i}. ein Punkt der Liste" for i in range(200))
    pieces = split_long(text, limit=300)
    assert all(len(p) <= 300 for p in pieces)
    assert " ".join(pieces).split() == text.split()


def test_real_corpus_loads():
    chunks = load_chunks()
    assert len({c.paragraph_id for c in chunks}) == 391
    blue_card = [c for c in chunks if c.paragraph_id == "AufenthG § 18g"]
    assert "Blaue Karte EU" in blue_card[0].search_text
