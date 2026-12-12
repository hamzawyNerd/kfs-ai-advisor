"""Retrieval: BM25, dense vectors, reciprocal-rank fusion and a cross-encoder rerank."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .arabic import arabic_ratio, tokenize
from .index import cosine_scores, load_bm25

EMBED_MODEL = os.environ.get("ADVISOR_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
RERANK_MODEL = os.environ.get("ADVISOR_RERANK_MODEL", "BAAI/bge-reranker-v2-m3-int8")
RRF_K = 60


@lru_cache(maxsize=2)
def _embedder(model_name: str = EMBED_MODEL):
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=model_name)


@lru_cache(maxsize=2)
def _reranker(model_name: str = RERANK_MODEL):
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=model_name)


def embed_texts(texts: list[str], model_name: str = EMBED_MODEL, batch_size: int = 16) -> np.ndarray:
    # a small batch keeps peak memory inside the 2 GB this box gives us
    vectors = np.asarray(list(_embedder(model_name).embed(texts, batch_size=batch_size)), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-9, None)


def embed_query(query: str, model_name: str = EMBED_MODEL) -> np.ndarray:
    return embed_texts([query], model_name)[0]


class Retriever:
    """Loads a built index and answers ranked chunk lists for a question."""

    def __init__(self, index_dir: str | Path, use_dense: bool = True, use_rerank: bool = False):
        self.dir = Path(index_dir)
        self.chunks = [json.loads(line) for line in (self.dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.bm25 = load_bm25(self.dir / "bm25.json")
        self.config = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        self.use_dense = bool(use_dense) and (self.dir / "embeddings.npy").exists()
        self.vectors = np.load(self.dir / "embeddings.npy") if self.use_dense else np.zeros((0, 0), dtype=np.float32)
        self.use_rerank = bool(use_rerank)
        self._dense_ok = self.use_dense
        # Arabic-first advisor: mostly-English chunks (course catalogues,
        # accreditation self-studies) stay searchable but rank below Arabic rules
        self.ar_weight = np.array([1.0 if arabic_ratio(c["text"]) >= 0.10 else 0.85 for c in self.chunks])
        if self.use_rerank:
            try:
                _reranker()
            except Exception:
                self.use_rerank = False

    def bm25_scores(self, query: str) -> np.ndarray:
        return self.bm25.scores(tokenize(query, variants=True))

    def dense_scores(self, query: str, qvec: np.ndarray | None = None) -> np.ndarray:
        if qvec is not None:
            return cosine_scores(self.vectors, qvec)
        if not self._dense_ok:
            return np.zeros(len(self.chunks), dtype=np.float32)
        try:
            return cosine_scores(self.vectors, embed_query(query))
        except Exception:
            self._dense_ok = False
            return np.zeros(len(self.chunks), dtype=np.float32)

    def coverage(self, query: str) -> float:
        """Share of the question's weighted terms that the bylaws actually contain.

        A token counts as found when the word or a light stem of it is in the
        corpus vocabulary, so a question in dialect ("أتخرج" for "تخرج") is not
        punished for its ending.
        """
        tokens = tokenize(query, variants=False)
        if not tokens:
            return 0.0
        vocab = self.bm25.vocab

        def found(tok: str) -> bool:
            if tok in vocab:
                return True
            for pre in ("وال", "بال", "ال", "و", "ف", "ب", "ل", "ي", "ت", "ن", "أ", "م"):
                if tok.startswith(pre) and tok[len(pre):] in vocab:
                    return True
            for suf in ("ات", "ون", "ين", "ها", "هم", "نا", "ه", "ة", "ي", "ا"):
                if tok.endswith(suf) and tok[: -len(suf)] in vocab:
                    return True
                for pre in ("ال", "و", "ب", "ل", "ي", "ت", "ن", "أ", "م"):
                    stem = tok[len(pre):] if tok.startswith(pre) else tok
                    if stem.endswith(suf) and stem[: -len(suf)] in vocab:
                        return True
            return False

        total = sum(self.bm25.term_idf(t) for t in tokens)
        hit = sum(self.bm25.term_idf(t) for t in tokens if found(t))
        return hit / total if total else 0.0

    def _top(self, scores: np.ndarray, k: int) -> list[int]:
        if scores.size == 0:
            return []
        k = min(k, scores.size)
        idx = np.argpartition(-scores, k - 1)[:k]
        return [int(i) for i in idx[np.argsort(-scores[idx])]]

    def search(self, query: str, k: int = 8, mode: str = "hybrid", rerank_pool: int = 20,
               qvec: np.ndarray | None = None, corpora: list[str] | None = None,
               prefer: list[str] | None = None) -> list[dict]:
        bm = self.bm25_scores(query)
        de = self.dense_scores(query, qvec) if mode in ("dense", "hybrid", "hybrid_rerank") else np.zeros(len(self.chunks), dtype=np.float32)

        if mode == "bm25":
            fused = bm
            if prefer:
                fused = fused * np.array([1.08 if c["corpus"] in prefer else 1.0 for c in self.chunks])
            order = self._top(fused, k)
        elif mode == "dense":
            order = self._top(de, k)
            fused = de
        else:
            pool = max(k, rerank_pool)
            fused = np.zeros(len(self.chunks), dtype=np.float32)
            for rank, i in enumerate(self._top(bm, pool)):
                fused[i] += 1.0 / (RRF_K + rank + 1)
            for rank, i in enumerate(self._top(de, pool)):
                fused[i] += 1.0 / (RRF_K + rank + 1)
            fused = fused * self.ar_weight
            if prefer:
                fused = fused * np.array([1.08 if c["corpus"] in prefer else 1.0 for c in self.chunks])
            order = self._top(fused, pool if mode == "hybrid_rerank" else k)

        if corpora:
            keep = np.array([c["corpus"] in corpora for c in self.chunks])
            order = [i for i in order if keep[i]]

        results = [{
            "chunk_id": self.chunks[i]["id"],
            "kind": self.chunks[i]["kind"],
            "corpus": self.chunks[i].get("corpus"),
            "doc_title": self.chunks[i].get("doc_title"),
            "ocr": self.chunks[i].get("ocr", False),
            "label": self.chunks[i].get("label", ""),
            "article_no": self.chunks[i].get("article_no"),
            "title": self.chunks[i].get("title", ""),
            "page_start": self.chunks[i]["page_start"],
            "page_end": self.chunks[i]["page_end"],
            "text": self.chunks[i]["text"],
            "bm25": float(bm[i]),
            "dense": float(de[i]) if de.size else None,
            "score": float(fused[i]),
        } for i in order]

        if mode == "hybrid_rerank" and self.use_rerank and results:
            try:
                pairs = list(_reranker().rerank(query, [r["text"] for r in results]))
                for r, s in zip(results, pairs):
                    r["rerank"] = float(s)
                results.sort(key=lambda r: r["rerank"], reverse=True)
                results = results[:k]
            except Exception:
                self.use_rerank = False
                results = results[:k]
        return results
