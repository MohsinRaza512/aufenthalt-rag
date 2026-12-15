"""Three ways to find the right paragraph: keywords, meaning, and both combined."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunk import Chunk

MODEL = "intfloat/multilingual-e5-small"


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def tokenize(text: str) -> list[str]:
    """Lowercase words. "§ 18g" becomes the single token "§18g" so it can be looked up."""
    return re.findall(r"§\d+[a-z]?|\w+", re.sub(r"§+\s*(?=\d)", "§", text.lower()))


def best_per_paragraph(chunks: list[Chunk], scores, k: int) -> list[Hit]:
    """Rank paragraphs by their best chunk, because the citation is the paragraph."""
    hits: dict[str, Hit] = {}
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        if len(hits) == k:
            break
        hits.setdefault(chunks[i].paragraph_id, Hit(chunks[i], float(scores[i])))
    return list(hits.values())


class KeywordSearch:
    """BM25: counts shared words, rare words count more."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.search_text) for c in chunks])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        hits = best_per_paragraph(self.chunks, self.bm25.get_scores(tokenize(query)), k)
        return [h for h in hits if h.score > 0]


class DenseSearch:
    """Multilingual embeddings: English questions and German law share one vector space."""

    def __init__(self, chunks: list[Chunk], encode=None, cache_dir: Path | None = None):
        self.chunks = chunks
        self.encode = encode or load_encoder()
        # The e5 models were trained with these two prefixes and need them.
        self.vectors = self._vectors(["passage: " + c.search_text for c in chunks], cache_dir)

    def _vectors(self, texts: list[str], cache_dir: Path | None):
        """Encoding the corpus takes over a minute on a CPU, so keep the result on disk.

        The file name depends on the model and the texts: change either one and the
        vectors are computed again.
        """
        if cache_dir is None:
            return self.encode(texts)
        key = hashlib.sha256("\0".join([MODEL, *texts]).encode()).hexdigest()[:16]
        path = cache_dir / f"{key}.npy"
        if not path.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(path, self.encode(texts))
        return np.load(path)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        scores = self.vectors @ self.encode(["query: " + query])[0]
        return best_per_paragraph(self.chunks, scores, k)


class HybridSearch:
    """Reciprocal rank fusion: adds 1 / (60 + rank) from each list, ignores raw scores."""

    def __init__(self, *searchers, depth: int = 20, constant: int = 60):
        self.searchers, self.depth, self.constant = searchers, depth, constant

    def search(self, query: str, k: int = 5) -> list[Hit]:
        points: dict[str, float] = {}
        chunk: dict[str, Chunk] = {}
        for searcher in self.searchers:
            for rank, hit in enumerate(searcher.search(query, self.depth), 1):
                pid = hit.chunk.paragraph_id
                points[pid] = points.get(pid, 0) + 1 / (self.constant + rank)
                chunk.setdefault(pid, hit.chunk)
        ranked = sorted(points, key=points.get, reverse=True)[:k]
        return [Hit(chunk[pid], points[pid]) for pid in ranked]


def load_encoder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL, device="cpu")
    return lambda texts: model.encode(texts, normalize_embeddings=True, batch_size=32)


def build_searchers(chunks: list[Chunk], names=("keyword", "dense", "hybrid")) -> dict:
    keyword = KeywordSearch(chunks)
    if tuple(names) == ("keyword",):
        return {"keyword": keyword}
    dense = DenseSearch(chunks, cache_dir=Path("data/index"))
    every = {"keyword": keyword, "dense": dense, "hybrid": HybridSearch(dense, keyword)}
    return {name: every[name] for name in names}
