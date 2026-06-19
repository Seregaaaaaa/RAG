"""Поиск релевантных чанков: dense (bge-m3) или hybrid (RRF из 4 армов).

Hybrid: dense(norm) + dense(hyde) + sparse(hyde) + BM25(norm) → RRF слияние.
К результату применяется source-weighting (/help/articles/ выше, /help/t/ ниже).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _source_weight(chunk: dict) -> float:
    """Вес чанка по URL: FAQ выше, нав-страницы ниже."""
    from config import (
        SOURCE_HELP_BOOST,
        SOURCE_HELPARTICLES_BOOST,
        SOURCE_NAV_PENALTY,
        SOURCE_PDF_PENALTY,
        SOURCE_WEIGHTING,
    )

    if not SOURCE_WEIGHTING:
        return 1.0

    url = (chunk.get("url") or "").lower()
    title = (chunk.get("title") or "").lower()
    weight = 1.0

    if ".pdf" in url or ".pdf" in title:
        weight *= SOURCE_PDF_PENALTY
    if "/help/articles/" in url or "/faq/" in url:
        weight *= SOURCE_HELPARTICLES_BOOST
    elif "/help/" in url:
        weight *= SOURCE_HELP_BOOST
    if "/help/t/" in url:
        weight *= SOURCE_NAV_PENALTY
    return weight


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12
    return x / norms


@contextmanager
def _silent_tqdm():
    old, sys.stderr = sys.stderr, io.StringIO()
    try:
        yield
    finally:
        sys.stderr = old


def _encode_dense(model, texts: list[str], batch_size: int = 32) -> np.ndarray:
    result = model.encode(
        texts, batch_size=batch_size, max_length=512,
        return_dense=True, return_sparse=False, return_colbert_vecs=False,
    )
    return _normalize_rows(result["dense_vecs"].astype(np.float32))


def _encode_dual(model, texts: list[str], batch_size: int = 32):
    """Один проход → (dense L2-нормированные, sparse lexical_weights)."""
    result = model.encode(
        texts, batch_size=batch_size, max_length=512,
        return_dense=True, return_sparse=True, return_colbert_vecs=False,
    )
    dense = _normalize_rows(result["dense_vecs"].astype(np.float32))
    sparse = result["lexical_weights"]
    return dense, sparse


class BM25Index:
    def __init__(self, chunks: list[dict]) -> None:
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.bm25 = BM25Okapi([_tokenize(c["text"]) for c in chunks])
        self.source_weights = np.array([_source_weight(c) for c in chunks], dtype=np.float32)

    def ranked_indices(self, query: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(_tokenize(query)) * self.source_weights
        return list(np.argsort(scores)[::-1][:n])


class SparseIndex:
    """Inverted index по bge-m3 lexical_weights. Скор = Σ q_w × d_w."""

    def __init__(self, chunks: list[dict], lexical_weights: list[dict]) -> None:
        self.chunks = chunks
        self.source_weights = np.array([_source_weight(c) for c in chunks], dtype=np.float32)

        t0 = time.perf_counter()
        self.inverted: dict[str, list[tuple[int, float]]] = {}
        for chunk_idx, lw in enumerate(lexical_weights):
            for token, weight in lw.items():
                self.inverted.setdefault(token, []).append((chunk_idx, float(weight)))
        elapsed = time.perf_counter() - t0
        print(
            f"  [sparse] Inverted index готов за {elapsed*1000:.0f} мс "
            f"({len(self.inverted)} уникальных токенов, {len(chunks)} чанков)"
        )

    def _score(self, query_lw: dict) -> np.ndarray:
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        for token, q_weight in query_lw.items():
            postings = self.inverted.get(token)
            if not postings:
                continue
            for chunk_idx, d_weight in postings:
                scores[chunk_idx] += q_weight * d_weight
        return scores * self.source_weights

    def ranked_indices(self, query_lw: dict, n: int) -> list[int]:
        return list(np.argsort(self._score(query_lw))[::-1][:n])


def _cache_key(chunks: list[dict], model_name: str, csv_path: Path, with_sparse: bool) -> str:
    stat = csv_path.stat()
    sample = (chunks[0]["text"] + chunks[-1]["text"]).encode()
    sp_flag = "sp1" if with_sparse else "sp0"
    key = f"{len(chunks)}:{model_name}:{sp_flag}:{stat.st_size}:{int(stat.st_mtime)}:"
    return hashlib.md5(key.encode() + sample).hexdigest()[:12]


class DenseIndex:
    """bge-m3 dense + (опц.) sparse, всё одним encode-проходом."""

    def __init__(
        self,
        chunks: list[dict],
        model_name: str,
        cache_dir: Path | None,
        csv_path: Path,
        build_sparse: bool = False,
    ) -> None:
        self.chunks = chunks
        self.model_name = model_name
        self.csv_path = csv_path
        self.build_sparse = build_sparse
        self.source_weights = np.array([_source_weight(c) for c in chunks], dtype=np.float32)
        self.embeddings, self.sparse = self._load_or_build(model_name, chunks, cache_dir)

    def _load_model(self, model_name: str):
        if hasattr(self, "_model"):
            return self._model

        from FlagEmbedding import BGEM3FlagModel

        from config import HF_TOKEN, LOCAL_FILES_ONLY

        if HF_TOKEN and not os.environ.get("HF_TOKEN"):
            os.environ["HF_TOKEN"] = HF_TOKEN
        if LOCAL_FILES_ONLY and not os.environ.get("HF_HUB_OFFLINE"):
            os.environ["HF_HUB_OFFLINE"] = "1"

        print(f"  [dense] Загружаю модель {model_name}…")
        _stderr, sys.stderr = sys.stderr, io.StringIO()
        try:
            self._model = BGEM3FlagModel(
                model_name, use_fp16=True, local_files_only=LOCAL_FILES_ONLY,
            )
        finally:
            sys.stderr = _stderr
        print("  [dense] модель загружена.")
        return self._model

    def _load_or_build(
        self, model_name: str, chunks: list[dict], cache_dir: Path | None,
    ) -> tuple[np.ndarray, SparseIndex | None]:
        emb_file = sparse_file = meta_file = None

        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            key = _cache_key(chunks, model_name, self.csv_path, self.build_sparse)
            emb_file = cache_dir / f"embeddings_{key}.npy"
            meta_file = cache_dir / f"embeddings_{key}.json"
            sparse_file = cache_dir / f"sparse_{key}.pkl"

            if emb_file.exists() and meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                ok = (
                    meta.get("model_name") == model_name
                    and meta.get("num_chunks") == len(chunks)
                    and meta.get("csv_size") == self.csv_path.stat().st_size
                    and meta.get("csv_mtime") == int(self.csv_path.stat().st_mtime)
                )
                if ok:
                    arr = np.load(str(emb_file))
                    if arr.shape[0] == len(chunks):
                        embeddings = arr.astype(np.float32)
                        print(f"  [dense] Эмбеддинги из кеша ({emb_file.name})")

                        sparse_idx = None
                        if self.build_sparse and sparse_file.exists():
                            with open(sparse_file, "rb") as f:
                                sparse_lw = pickle.load(f)
                            if len(sparse_lw) == len(chunks):
                                print(f"  [sparse] Sparse из кеша ({sparse_file.name})")
                                sparse_idx = SparseIndex(chunks, sparse_lw)

                        if not self.build_sparse or sparse_idx is not None:
                            return embeddings, sparse_idx

        model = self._load_model(model_name)
        texts = [c["text"] for c in chunks]
        kind = "dense + sparse" if self.build_sparse else "dense"
        print(f"  [dense] Кодирую {len(chunks)} чанков ({kind})…")

        if self.build_sparse:
            embeddings, sparse_lw = _encode_dual(model, texts)
        else:
            embeddings = _encode_dense(model, texts)
            sparse_lw = None

        if cache_dir is not None:
            np.save(str(emb_file), embeddings)
            meta = {
                "model_name": model_name,
                "csv_path": str(self.csv_path),
                "csv_size": self.csv_path.stat().st_size,
                "csv_mtime": int(self.csv_path.stat().st_mtime),
                "num_chunks": len(chunks),
                "with_sparse": self.build_sparse,
            }
            meta_file.write_text(json.dumps(meta, ensure_ascii=True), encoding="utf-8")
            print(f"  [dense] Эмбеддинги сохранены ({emb_file.name})")
            if sparse_lw is not None:
                with open(sparse_file, "wb") as f:
                    pickle.dump(sparse_lw, f)
                print(f"  [sparse] Sparse сохранён ({sparse_file.name})")

        sparse_idx = SparseIndex(chunks, sparse_lw) if sparse_lw is not None else None
        return embeddings, sparse_idx

    def _query_dense(self, query: str) -> np.ndarray:
        with _silent_tqdm():
            return _encode_dense(self._load_model(self.model_name), [query])[0]

    def _query_sparse(self, query: str) -> dict:
        with _silent_tqdm():
            result = self._load_model(self.model_name).encode(
                [query], return_dense=False, return_sparse=True, return_colbert_vecs=False,
            )
        return result["lexical_weights"][0]

    def search(self, query: str, k: int) -> list[dict]:
        q_emb = self._query_dense(query)
        scores = (self.embeddings @ q_emb) * self.source_weights
        top_idx = np.argsort(scores)[::-1][:k]
        return [
            {**self.chunks[i], "score": float(scores[i]), "_chunk_idx": int(i)}
            for i in top_idx
        ]

    def ranked_indices(self, query: str, n: int) -> list[int]:
        q_emb = self._query_dense(query)
        scores = (self.embeddings @ q_emb) * self.source_weights
        return list(np.argsort(scores)[::-1][:n])

    def ranked_indices_vec(self, q_emb: np.ndarray, n: int) -> list[int]:
        scores = (self.embeddings @ q_emb) * self.source_weights
        return list(np.argsort(scores)[::-1][:n])


class HybridIndex:
    """RRF-слияние армов: dense + sparse (+ BM25). RRF = Σ 1/(k + rank + 1)."""

    def __init__(self, dense: DenseIndex, rrf_k: int, bm25: BM25Index | None = None) -> None:
        if dense.sparse is None:
            raise ValueError("Для HybridIndex DenseIndex должен быть построен с build_sparse=True")
        self.dense = dense
        self.bm25 = bm25
        self.rrf_k = rrf_k

    def search(
        self, query: str, k: int, candidate_n: int = 200, raw_query: str | None = None,
    ) -> list[dict]:
        from config import SPARSE_USE_RAW_QUERY
        lexical_query = raw_query if (raw_query and SPARSE_USE_RAW_QUERY) else query

        dense_ranks = self.dense.ranked_indices(query, candidate_n)
        sparse_lw = self.dense._query_sparse(lexical_query)
        sparse_ranks = self.dense.sparse.ranked_indices(sparse_lw, candidate_n)

        rrf_scores: dict[int, float] = {}
        k60 = self.rrf_k
        for rank, idx in enumerate(dense_ranks):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k60 + rank + 1)
        for rank, idx in enumerate(sparse_ranks):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k60 + rank + 1)
        if self.bm25 is not None:
            for rank, idx in enumerate(self.bm25.ranked_indices(lexical_query, candidate_n)):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k60 + rank + 1)

        top_idx = sorted(rrf_scores, key=rrf_scores.__getitem__, reverse=True)[:k]
        chunks = self.dense.chunks
        return [
            {**chunks[i], "score": rrf_scores[i], "_chunk_idx": int(i)}
            for i in top_idx
        ]

    def search_routed(
        self,
        normalized_query: str,
        hyde_passage: str,
        context_dependent: bool,
        k: int,
        candidate_n: int = 200,
    ) -> list[dict]:
        """Hybrid с маршрутизацией: dense=normalized + (опц.) dense=hyde, sparse=hyde.

        Оба dense-арма кодируются ОДНИМ batch-вызовом.
        """
        from config import DENSE_USE_HYDE_ARM

        model = self.dense._load_model(self.dense.model_name)
        use_hyde_arm = DENSE_USE_HYDE_ARM and not context_dependent and bool(hyde_passage)
        sparse_text = hyde_passage if hyde_passage else normalized_query

        with _silent_tqdm():
            if use_hyde_arm:
                pair = _encode_dense(model, [normalized_query, hyde_passage])
                q_emb_norm, q_emb_hyde = pair[0], pair[1]
            else:
                q_emb_norm = _encode_dense(model, [normalized_query])[0]
                q_emb_hyde = None

            sparse_result = model.encode(
                [sparse_text],
                return_dense=False, return_sparse=True, return_colbert_vecs=False,
                batch_size=1, max_length=512,
            )
        sparse_lw = sparse_result["lexical_weights"][0]

        dense_ranks_norm = self.dense.ranked_indices_vec(q_emb_norm, candidate_n)
        dense_ranks_hyde = (
            self.dense.ranked_indices_vec(q_emb_hyde, candidate_n) if q_emb_hyde is not None else []
        )
        sparse_ranks = self.dense.sparse.ranked_indices(sparse_lw, candidate_n)

        dense_rank_of = {idx: rank for rank, idx in enumerate(dense_ranks_norm)}
        sparse_rank_of = {idx: rank for rank, idx in enumerate(sparse_ranks)}

        rrf_scores: dict[int, float] = {}
        k60 = self.rrf_k
        for rank, idx in enumerate(dense_ranks_norm):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k60 + rank + 1)
        for rank, idx in enumerate(dense_ranks_hyde):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k60 + rank + 1)
        for rank, idx in enumerate(sparse_ranks):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k60 + rank + 1)
        if self.bm25 is not None:
            for rank, idx in enumerate(self.bm25.ranked_indices(normalized_query, candidate_n)):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k60 + rank + 1)

        top_idx = sorted(rrf_scores, key=rrf_scores.__getitem__, reverse=True)[:k]
        chunks = self.dense.chunks
        return [
            {
                **chunks[i],
                "score": rrf_scores[i],
                "_chunk_idx": int(i),
                "_dense_rank": dense_rank_of.get(i, -1),
                "_sparse_rank": sparse_rank_of.get(i, -1),
            }
            for i in top_idx
        ]


_index: DenseIndex | HybridIndex | None = None


def build_index(chunks: list[dict]) -> None:
    """Построить индекс по RETRIEVAL_METHOD ('dense' или 'hybrid')."""
    global _index
    from config import (
        CACHE_DIR,
        DENSE_MODEL,
        HYBRID_USE_BM25,
        RETRIEVAL_METHOD,
        RRF_K,
        WEBSITES_CSV,
    )

    if RETRIEVAL_METHOD == "dense":
        print("  [retrieve] Строю dense-индекс (bge-m3)…")
        _index = DenseIndex(chunks, DENSE_MODEL, CACHE_DIR, csv_path=WEBSITES_CSV)
    elif RETRIEVAL_METHOD == "hybrid":
        print("  [retrieve] Строю hybrid-индекс (bge-m3 dense + sparse)…")
        dense = DenseIndex(chunks, DENSE_MODEL, CACHE_DIR, csv_path=WEBSITES_CSV, build_sparse=True)
        bm25 = BM25Index(chunks) if HYBRID_USE_BM25 else None
        if bm25 is not None:
            print("  [retrieve] BM25 подключён как дополнительный арм RRF.")
        _index = HybridIndex(dense, RRF_K, bm25=bm25)
    else:
        raise ValueError(
            f"Неизвестный RETRIEVAL_METHOD={RETRIEVAL_METHOD!r}. Допустимо: 'dense' | 'hybrid'."
        )


def _get_dense_index() -> DenseIndex | None:
    if isinstance(_index, DenseIndex):
        return _index
    if isinstance(_index, HybridIndex):
        return _index.dense
    return None


def warmup() -> None:
    dense = _get_dense_index()
    if dense is not None:
        dense._load_model(dense.model_name)


def get_dense_embeddings(chunk_indices: list[int]) -> np.ndarray | None:
    dense = _get_dense_index()
    if dense is None:
        return None
    return dense.embeddings[chunk_indices]


def encode_query(text: str) -> np.ndarray | None:
    dense = _get_dense_index()
    if dense is None:
        return None
    return dense._query_dense(text)


def search_routed(
    normalized_query: str, hyde_passage: str, context_dependent: bool, k: int,
) -> list[dict]:
    """Hybrid с маршрутизацией dense=normalized, sparse=HyDE; для dense-only — обычный поиск."""
    if _index is None:
        raise RuntimeError("Индекс не построен. Сначала вызовите build_index(chunks).")
    if isinstance(_index, HybridIndex):
        from config import RETRIEVAL_CANDIDATE_N
        candidate_n = max(RETRIEVAL_CANDIDATE_N, k)
        return _index.search_routed(
            normalized_query, hyde_passage, context_dependent, k=k, candidate_n=candidate_n,
        )
    return _index.search(normalized_query, k=k)


def search(query: str, k: int = 5) -> list[dict]:
    if _index is None:
        raise RuntimeError("Индекс не построен. Сначала вызовите build_index(chunks).")
    from config import RERANK_TOP_N, USE_RERANKER

    if USE_RERANKER:
        from src.rerank import rerank
        candidates = _index.search(query, k=RERANK_TOP_N)
        return rerank(query, candidates, top_k=k)

    return _index.search(query, k=k)
