"""Four retrievers, from simplest to best, all returning chunk ids in rank order:

1. BM25: keyword match (written here, no library).
2. Dense: cosine similarity of sentence embeddings (bge-small-en-v1.5).
3. Hybrid: BM25 and dense lists merged with reciprocal rank fusion (RRF).
4. Hybrid + rerank: the top 30 hybrid chunks re-scored by a cross-encoder that reads question and
   chunk together.
"""

import math
import re
from collections import Counter

import numpy as np

from paperpilot.ingest import Chunk

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge's instruction for queries

STOP = set(
    "a an and are as at be by for from has have how i in is it its of on or that the this to was what when "
    "where which who why will with does do can".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(t)) for t in texts]
        self.len = np.array([sum(c.values()) for c in self.tf], dtype=float)
        self.avg = self.len.mean()
        df = Counter(t for c in self.tf for t in c)
        n = len(texts)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        s = np.zeros(len(self.tf))
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            s[i] = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q if t in tf)
        return s

    def rank(self, query: str, k: int) -> list[int]:
        s = self.scores(query)
        return [int(i) for i in np.argsort(-s)[:k] if s[i] > 0]


class Dense:
    def __init__(self, embeddings: np.ndarray, model=None):
        self.emb = embeddings  # rows are L2-normalised
        self._model = model

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(EMBED_MODEL, device="cpu")
        return self._model

    @staticmethod
    def embed_chunks(texts: list[str], model) -> np.ndarray:
        return model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)

    def rank(self, query: str, k: int) -> list[int]:
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        return [int(i) for i in np.argsort(-(self.emb @ q))[:k]]


def rrf(rankings: list[list[int]], k: int, c: int = 60) -> list[int]:
    """Reciprocal rank fusion: each list gives 1 / (c + rank). No score scales to tune."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for r, i in enumerate(ranking):
            score[i] = score.get(i, 0.0) + 1.0 / (c + r + 1)
    return sorted(score, key=lambda i: -score[i])[:k]


class Reranker:
    def __init__(self, name: str = RERANK_MODEL):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(name, device="cpu")

    def rerank(self, query: str, ids: list[int], chunks: list[Chunk], k: int) -> list[int]:
        scores = self.model.predict([(query, chunks[i].search_text) for i in ids])
        return [ids[j] for j in np.argsort(-scores)[:k]]


class Retriever:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, reranker: str | None = RERANK_MODEL):
        self.chunks = chunks
        self.bm25 = BM25([c.search_text for c in chunks])
        self.dense = Dense(embeddings)
        self.reranker = Reranker(reranker) if reranker else None

    def search(self, query: str, mode: str = "rerank", k: int = 5, pool: int = 30) -> list[int]:
        if mode == "bm25":
            return self.bm25.rank(query, k)
        if mode == "dense":
            return self.dense.rank(query, k)
        fused = rrf([self.bm25.rank(query, pool), self.dense.rank(query, pool)], pool)
        if mode == "hybrid":
            return fused[:k]
        if mode == "rerank":
            return self.reranker.rerank(query, fused, self.chunks, k)
        raise ValueError(f"unknown mode {mode}")
