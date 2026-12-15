from aufenthalt_rag.ingest import build, clean, parse


def row(law, number, text, title=""):
    return {
        "directory_name": law,
        "paragraph": number,
        "text_t": text,
        "title": title,
        "url_s": f"https://example.org/{law}/{number}",
    }


def test_clean_joins_wrapped_lines_but_keeps_blocks():
    assert clean("(1) Einer Fachkraft\nwird erteilt.\n\n\n(2) Satz") == (
        "(1) Einer Fachkraft wird erteilt.\n\n(2) Satz"
    )


def test_clean_joins_words_split_at_a_hyphen():
    assert clean("der Schengen-\nStaat mit Anpassungs-\noder Ausgleich") == (
        "der Schengen-Staat mit Anpassungs- oder Ausgleich"
    )


def test_law_without_a_paragraph_title():
    record = parse([row("rustag", "10", "StAG\n§ 10\n\n\n(1) Ein Ausländer")])
    assert (record["id"], record["title"]) == ("StAG § 10", "")


def test_repealed_paragraph_is_dropped():
    assert parse([row("beschv_2013", "33", "BeschV\n§ 33 (weggefallen)\n")]) is None


def test_chapter_heading_is_ignored_but_points_table_is_kept():
    rows = [
        row("aufenthg_2004", "20a", "AufenthG\n§ 20a Chancenkarte\n\nText.", "§ 20a"),
        row("aufenthg_2004", "20a", "AufenthG\nAnlage (zu § 20a)", "Anlage (zu § 20a)"),
        row("aufenthg_2004", "20a", "AufenthG\nTabelle\n\n*   *   sechs Punkte", "Tabelle"),
    ]
    text = parse(rows)["text"]
    assert "sechs Punkte" in text and "zu § 20a" not in text


def test_other_laws_are_skipped():
    import json

    assert build([json.dumps(row("bgb", "1", "BGB\n§ 1 X\n\nText"))]) == []
