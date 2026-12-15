"""Split paragraphs into search units: one unit per Absatz, long ones split further."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 1200  # roughly 300-400 tokens, below the 512-token limit of the embedding model


@dataclass(frozen=True)
class Chunk:
    paragraph_id: str  # "AufenthG § 18g"
    title: str
    url: str
    text: str

    @property
    def search_text(self) -> str:
        """The heading says what the paragraph is about, so every chunk carries it."""
        return f"{self.paragraph_id} {self.title}\n{self.text}"


def split_absaetze(text: str) -> list[str]:
    """Split before every "(1)", "(2a)" ... that starts a line."""
    return [part.strip() for part in re.split(r"(?m)^(?=\(\d+[a-z]?\) )", text) if part.strip()]


def split_long(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Pack lines, or sentences when one line is too long, into pieces up to the limit."""
    units: list[str] = []
    for line in filter(None, (line.strip() for line in text.split("\n"))):
        units += [line] if len(line) <= limit else re.split(r"(?<=[a-zß]\.) (?=[A-ZÄÖÜ])", line)
    pieces: list[str] = []
    for unit in units:
        if pieces and len(pieces[-1]) + len(unit) < limit:
            pieces[-1] += "\n" + unit
        else:
            pieces.append(unit)
    return pieces


def load_chunks(path: str | Path = "data/laws.jsonl") -> list[Chunk]:
    chunks = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        for absatz in split_absaetze(r["text"]):
            chunks += [Chunk(r["id"], r["title"], r["url"], piece) for piece in split_long(absatz)]
    return chunks
