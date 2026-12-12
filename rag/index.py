"""Persist the retrieval structures: BM25 statistics and dense vectors."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .arabic import tokenize


class BM25:
    """Okapi BM25 over the tokenizer in rag.arabic."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {}
        self.postings: list[dict[int, int]] = []
        self.doc_len: list[int] = []
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.avgdl: float = 0.0
        self.n_docs: int = 0

    def fit(self, docs: list[list[str]]) -> "BM25":
        df: dict[str, int] = {}
        self.postings = []
        self.doc_len = []
        for tokens in docs:
            tf: dict[int, int] = {}
            for tok in tokens:
                idx = self.vocab.setdefault(tok, len(self.vocab))
                tf[idx] = tf.get(idx, 0) + 1
                df[tok] = df.get(tok, 0) + 1
            self.postings.append(tf)
            self.doc_len.append(len(tokens))
        self.n_docs = len(docs)
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        idf = np.zeros(len(self.vocab), dtype=np.float32)
        for term, idx in self.vocab.items():
            n = df.get(term, 0)
            idf[idx] = math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5))
        self.idf = idf
        return self

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        out = np.zeros(self.n_docs, dtype=np.float32)
        if not self.n_docs or not self.avgdl:
            return out
        for tok in query_tokens:
            idx = self.vocab.get(tok)
            if idx is None:
                continue
            idf = float(self.idf[idx])
            for d, tf in enumerate(self.postings):
                f = tf.get(idx)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_len[d] / self.avgdl)
                out[d] += idf * f * (self.k1 + 1) / denom
        return out

    def term_idf(self, token: str) -> float:
        idx = self.vocab.get(token)
        return float(self.idf[idx]) if idx is not None else float(np.max(self.idf) if self.idf.size else 1.0)

    def to_dict(self) -> dict:
        return {
            "k1": self.k1, "b": self.b, "avgdl": self.avgdl, "n_docs": self.n_docs,
            "vocab": self.vocab,
            "postings": [{str(k): v for k, v in tf.items()} for tf in self.postings],
            "doc_len": self.doc_len, "idf": self.idf.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BM25":
        obj = cls(k1=data["k1"], b=data["b"])
        obj.vocab = data["vocab"]
        obj.postings = [{int(k): v for k, v in tf.items()} for tf in data["postings"]]
        obj.doc_len = data["doc_len"]
        obj.idf = np.asarray(data["idf"], dtype=np.float32)
        obj.avgdl = data["avgdl"]
        obj.n_docs = data["n_docs"]
        return obj


def build_bm25(chunks: list[dict]) -> BM25:
    docs = [tokenize(ch["text"], variants=True) for ch in chunks]
    return BM25().fit(docs)


def save_bm25(bm25: BM25, path: str | Path) -> None:
    Path(path).write_text(json.dumps(bm25.to_dict(), ensure_ascii=False), encoding="utf-8")


def load_bm25(path: str | Path) -> BM25:
    return BM25.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def cosine_scores(matrix: np.ndarray, query_vec: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.zeros(0, dtype=np.float32)
    return (matrix @ query_vec).astype(np.float32)
