"""Four-mode retrieval engine with pre-ranking access/validity filtering."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Literal

from rank_bm25 import BM25Okapi

from .config import settings
from .corpus import Chunk, filter_chunks, load_corpus

logger = logging.getLogger(__name__)

RetrievalMode = Literal["keyword", "vector", "hybrid", "hybrid+rerank"]
VALID_MODES: tuple[str, ...] = ("keyword", "vector", "hybrid", "hybrid+rerank")

_TOKEN_RE = re.compile(r"[a-zа-яіїєґ0-9]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower().replace("’", "'").replace("ʼ", "'"))


@dataclass
class RetrievalResult:
    chunks: list[Chunk]
    mode_used: str
    rerank_failed: bool = False


class Retriever:
    """Manages corpus chunks, BM25, local HuggingFace embeddings, and cross-encoder reranking."""

    def __init__(
        self,
        chunks: list[Chunk] | None = None,
        *,
        load_models: bool = True,
        use_e5_prefixes: bool = True,
    ) -> None:
        self.all_chunks: list[Chunk] = chunks if chunks is not None else load_corpus(settings.docs_dir)
        self.use_e5_prefixes = use_e5_prefixes
        self.embedder: Any = None
        self.reranker: Any = None
        self.rerank_load_error: str | None = None
        self.embed_load_error: str | None = None
        self._chunk_embeddings: dict[str, list[float]] = {}
        self._chunk_embeddings_no_prefix: dict[str, list[float]] = {}

        if load_models:
            self._init_models()

    def _init_models(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            self.embedder = SentenceTransformer(settings.embedding_model_name)
            self._precompute_embeddings()
        except Exception as exc:
            self.embed_load_error = str(exc)
            logger.warning("Failed to load embedding model %s: %s", settings.embedding_model_name, exc)

        try:
            from sentence_transformers import CrossEncoder

            self.reranker = CrossEncoder(settings.reranker_model_name)
        except Exception as exc:
            self.rerank_load_error = str(exc)
            logger.warning("Failed to load reranker model %s: %s", settings.reranker_model_name, exc)

    def _precompute_embeddings(self) -> None:
        if self.embedder is None or not self.all_chunks:
            return
        texts_prefixed = [f"passage: {c.clean_text}" for c in self.all_chunks]
        vecs = self.embedder.encode(texts_prefixed, normalize_embeddings=True)
        for chunk, vec in zip(self.all_chunks, vecs):
            self._chunk_embeddings[chunk.chunk_id] = vec.tolist()

    def _encode_query(self, query: str, use_prefix: bool) -> list[float]:
        text = f"query: {query}" if use_prefix else query
        vec = self.embedder.encode([text], normalize_embeddings=True)[0]
        return vec.tolist()

    def _get_passage_vecs(self, allowed: list[Chunk], use_prefix: bool) -> list[list[float]]:
        if use_prefix:
            missing = [c for c in allowed if c.chunk_id not in self._chunk_embeddings]
            if missing:
                vecs = self.embedder.encode([f"passage: {c.clean_text}" for c in missing], normalize_embeddings=True)
                for c, v in zip(missing, vecs):
                    self._chunk_embeddings[c.chunk_id] = v.tolist()
            return [self._chunk_embeddings[c.chunk_id] for c in allowed]
        else:
            missing = [c for c in allowed if c.chunk_id not in self._chunk_embeddings_no_prefix]
            if missing:
                vecs = self.embedder.encode([c.clean_text for c in missing], normalize_embeddings=True)
                for c, v in zip(missing, vecs):
                    self._chunk_embeddings_no_prefix[c.chunk_id] = v.tolist()
            return [self._chunk_embeddings_no_prefix[c.chunk_id] for c in allowed]

    def _rank_keyword(self, query: str, allowed: list[Chunk]) -> list[Chunk]:
        if not allowed:
            return []
        tokenized_docs = [tokenize(c.clean_text) for c in allowed]
        bm25 = BM25Okapi(tokenized_docs)
        scores = bm25.get_scores(tokenize(query))
        ranked = sorted(zip(allowed, scores), key=lambda x: x[1], reverse=True)
        return [c for c, _ in ranked]

    def _rank_vector(self, query: str, allowed: list[Chunk]) -> list[Chunk]:
        if not allowed:
            return []
        if self.embedder is None:
            return self._rank_keyword(query, allowed)
        q_vec = self._encode_query(query, self.use_e5_prefixes)
        p_vecs = self._get_passage_vecs(allowed, self.use_e5_prefixes)
        scored = []
        for chunk, p_vec in zip(allowed, p_vecs):
            # Vectors are L2-normalized, so dot product == cosine similarity
            sim = sum(a * b for a, b in zip(q_vec, p_vec))
            scored.append((chunk, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [c for c, _ in scored]

    def _rank_hybrid(self, query: str, allowed: list[Chunk], k_rrf: int = 60) -> list[Chunk]:
        if not allowed:
            return []
        kw_list = self._rank_keyword(query, allowed)
        vec_list = self._rank_vector(query, allowed)
        rrf_scores: dict[str, float] = {c.chunk_id: 0.0 for c in allowed}
        by_id = {c.chunk_id: c for c in allowed}
        for rank, c in enumerate(kw_list, start=1):
            rrf_scores[c.chunk_id] += 1.0 / (k_rrf + rank)
        for rank, c in enumerate(vec_list, start=1):
            rrf_scores[c.chunk_id] += 1.0 / (k_rrf + rank)
        ordered_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
        return [by_id[cid] for cid in ordered_ids]

    def search(
        self,
        query: str,
        role: str,
        *,
        mode: str = "hybrid+rerank",
        top_k: int = 3,
        today: str | None = None,
    ) -> RetrievalResult:
        """Search corpus with pre-ranking access and validity filtering."""
        if mode not in VALID_MODES:
            mode = "hybrid+rerank"
        effective_today = today or settings.today

        # CRITICAL: Access & validity filter MUST run BEFORE any ranking.
        allowed = filter_chunks(self.all_chunks, role, settings.role_audiences, effective_today)
        if not allowed:
            return RetrievalResult(chunks=[], mode_used=mode, rerank_failed=False)

        if mode == "keyword":
            return RetrievalResult(chunks=self._rank_keyword(query, allowed)[:top_k], mode_used="keyword")

        if mode == "vector":
            used = "vector" if self.embedder is not None else "keyword (embed_failed)"
            return RetrievalResult(chunks=self._rank_vector(query, allowed)[:top_k], mode_used=used)

        hybrid_candidates = self._rank_hybrid(query, allowed)
        if mode == "hybrid":
            return RetrievalResult(chunks=hybrid_candidates[:top_k], mode_used="hybrid")

        # hybrid+rerank: rerank up to 20 hybrid candidates and keep top_k (3)
        candidates = hybrid_candidates[:20]
        if self.reranker is None:
            return RetrievalResult(
                chunks=candidates[:top_k],
                mode_used="hybrid (rerank_failed)",
                rerank_failed=True,
            )
        try:
            pairs = [(query, c.clean_text) for c in candidates]
            scores = self.reranker.predict(pairs)
            reranked = sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)
            return RetrievalResult(chunks=[c for c, _ in reranked[:top_k]], mode_used="hybrid+rerank")
        except Exception as exc:
            logger.warning("Reranker failed at query time, falling back to hybrid: %s", exc)
            return RetrievalResult(
                chunks=candidates[:top_k],
                mode_used="hybrid (rerank_failed)",
                rerank_failed=True,
            )
