"""Turn the raw dataset into one clean record per law paragraph (data/laws.jsonl).

Usage: python -m aufenthalt_rag.ingest data/raw/gesetze.jsonl
"""

import json
import re
import sys
from pathlib import Path

LAWS = {
    "aufenthg_2004": "AufenthG",
    "beschv_2013": "BeschV",
    "aufenthv": "AufenthV",
    "rustag": "StAG",  # the dataset still uses the old short name RuStAG
}
OUT = Path("data/laws.jsonl")


def clean(text: str) -> str:
    """Undo the fixed-width line wrapping but keep the blank lines between blocks."""
    text = text.replace("\\.", ".")
    text = re.sub(r"\n[ \t]*\n\s*", "\n\n", text)
    # "Schengen-\nStaat" is one word, "Anpassungs-\noder" is not.
    text = re.sub(r"(?<=\w-)\n(?!\n)\s*(?!(?:und|oder|bzw|sowie)\b)(?=\w)", "", text)
    text = re.sub(r"(?<!\n)\n(?!\n)\s*", " ", text)
    text = re.sub(r"(?m)^[*\s]+(?=\S|$)", "", text) if "\n* " in text else text  # table markup
    return re.sub(r"[ \t]+", " ", text).strip()


def parse(rows: list[dict]) -> dict | None:
    """Merge all rows that share one paragraph number.

    The dataset files chapter headings and annexes under the paragraph before them.
    Headings and form samples are noise. The points table of the Chancenkarte is not,
    so it stays attached to § 20a AufenthG.
    """
    law, number = LAWS[rows[0]["directory_name"]], rows[0]["paragraph"]
    main = rows[0]["text_t"]
    match = re.search(r"^§ \S+ ?(.*)$", main, re.MULTILINE)
    if not match or "(weggefallen)" in match.group(0):
        return None
    body = clean(main[match.end() :])
    if law == "AufenthG":
        for row in rows[1:]:
            if row["title"].startswith("Tabelle"):
                table = re.sub(r"[*\s]+", " ", row["text_t"].split("Tabelle", 1)[1]).strip()
                body += "\n\nAnlage, Punktetabelle: " + table
    if not body:
        return None
    return {
        "id": f"{law} § {number}",
        "law": law,
        "paragraph": number,
        "title": match.group(1).strip(),
        "text": body,
        "url": rows[0]["url_s"],
    }


def build(lines) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for line in lines:
        row = json.loads(line)
        if row.get("directory_name") in LAWS and row.get("paragraph"):
            groups.setdefault((row["directory_name"], row["paragraph"]), []).append(row)
    return [record for rows in groups.values() if (record := parse(rows))]


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        records = build(f)
    with OUT.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"{len(records)} paragraphs written to {OUT}")
