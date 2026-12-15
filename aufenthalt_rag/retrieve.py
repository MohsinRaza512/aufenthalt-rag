"""Five ways to find the right paragraph, from shared words to a reranking model."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunk import Chunk

MODEL = "intfloat/multilingual-e5-base"
RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
METHODS = ("keyword", "dense", "hybrid", "translated", "rerank")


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

    def scores(self, query: str):
        return self.vectors @ self.encode(["query: " + query])[0]

    def top(self, query: str, n: int) -> list[int]:
        """Positions of the n best chunks."""
        return [int(i) for i in np.argsort(-self.scores(query), kind="stable")[:n]]

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return best_per_paragraph(self.chunks, self.scores(query), k)


def fuse(lists: list[list[Hit]], constant: int = 60) -> list[Hit]:
    """Reciprocal rank fusion: adds 1 / (60 + rank) from each list, ignores raw scores."""
    points: dict[str, float] = {}
    chunk: dict[str, Chunk] = {}
    for hits in lists:
        for rank, hit in enumerate(hits, 1):
            pid = hit.chunk.paragraph_id
            points[pid] = points.get(pid, 0) + 1 / (constant + rank)
            chunk.setdefault(pid, hit.chunk)
    ranked = sorted(points, key=points.get, reverse=True)
    return [Hit(chunk[pid], points[pid]) for pid in ranked]


class HybridSearch:
    """Keyword and dense results, fused by rank."""

    def __init__(self, *searchers, depth: int = 20):
        self.searchers, self.depth = searchers, depth

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return fuse([s.search(query, self.depth) for s in self.searchers])[:k]


class TranslatedSearch:
    """Dense search with the original question and its German translation, then fused."""

    def __init__(self, dense: DenseSearch, translate, depth: int = 20):
        self.dense, self.translate, self.depth = dense, translate, depth

    def search(self, query: str, k: int = 5) -> list[Hit]:
        lists = [self.dense.search(q, self.depth) for q in {query: 1, self.translate(query): 1}]
        return fuse(lists)[:k]


class RerankSearch:
    """Dense search collects candidates, then a slower model reads question and text together.

    An embedding squeezes each text into one vector before it sees the question. The reranker
    sees both at once, so it judges better, but it is too slow to run on the whole corpus.
    """

    def __init__(self, dense: DenseSearch, translate, score=None, candidates: int = 25):
        self.dense, self.translate, self.candidates = dense, translate, candidates
        self.score = score or load_reranker()

    def passages(self, query: str, k: int = 6) -> list[Hit]:
        """The best chunks. Several may come from one paragraph, which an answer often needs."""
        german = self.translate(query)
        picked = sorted({i for q in (query, german) for i in self.dense.top(q, self.candidates)})
        chunks = [self.dense.chunks[i] for i in picked]
        scores = self.score([(german, c.search_text) for c in chunks])
        order = np.argsort(-np.asarray(scores), kind="stable")
        hits = paragraphs_named_in(query, self.dense.chunks)
        hits += [
            Hit(chunks[i], float(scores[i]))
            for i in order
            if chunks[i] not in {h.chunk for h in hits}
        ]
        return hits[:k]

    def search(self, query: str, k: int = 5) -> list[Hit]:
        """The best paragraphs, each shown by its best chunk."""
        best: dict[str, Hit] = {}
        for hit in self.passages(query, k=len(self.dense.chunks)):
            best.setdefault(hit.chunk.paragraph_id, hit)
        return list(best.values())[:k]


def paragraphs_named_in(query: str, chunks: list[Chunk]) -> list[Hit]:
    """ "Was regelt § 18c AufenthG?" names its answer, so no search is needed for it."""
    hits: dict[str, Hit] = {}
    laws = "|".join(sorted({c.paragraph_id.split(" ")[0] for c in chunks}))
    for number, law in re.findall(rf"§\s*(\d+[a-z]?)(?:\s+({laws})\b)?", query):
        for c in chunks:
            chunk_law, _, chunk_number = c.paragraph_id.split(" ")
            if chunk_number == number and law in ("", chunk_law):
                hits.setdefault(c.paragraph_id, Hit(c, 1.0))
    return list(hits.values())


def load_reranker():
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(RERANKER, max_length=512, device="cpu")
    return lambda pairs: model.predict(pairs, batch_size=16)


def load_encoder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL, device="cpu")
    return lambda texts: model.encode(texts, normalize_embeddings=True, batch_size=32)


def build_searchers(chunks: list[Chunk], names=METHODS) -> dict:
    """Load only the models that the requested methods need."""
    found = {}
    if {"keyword", "hybrid"} & set(names):
        found["keyword"] = KeywordSearch(chunks)
    if set(names) - {"keyword"}:
        dense = found["dense"] = DenseSearch(chunks, cache_dir=Path("data/index"))
    if "hybrid" in names:
        found["hybrid"] = HybridSearch(dense, found["keyword"])
    if {"translated", "rerank"} & set(names):
        from .translate import Translator

        translate = Translator()
        if "translated" in names:
            found["translated"] = TranslatedSearch(dense, translate)
        if "rerank" in names:
            found["rerank"] = RerankSearch(dense, translate)
    return {name: found[name] for name in names}
