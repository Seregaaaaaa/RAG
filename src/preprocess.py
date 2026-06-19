"""Чанкование корпуса с кешем. Чанк = {chunk_id, web_id, url, title, text}."""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
from pathlib import Path

csv.field_size_limit(10_000_000)


def _cache_key(
    csv_path: Path,
    title_prefix: bool,
    logic_version: int,
    sem_max_tokens: int,
    sem_min_tokens: int,
    sem_percentile: float,
    sem_embedder: str,
    boilerplate_min_pages: int,
    doc_target: int,
    doc_overlap: int,
    doc_embedder: str,
) -> str:
    stat = csv_path.stat()
    key = (
        f"{csv_path.name}:{stat.st_size}:{int(stat.st_mtime)}"
        f":v{logic_version}"
        f":pfx_{int(title_prefix)}"
        f":sem_{sem_max_tokens}_{sem_min_tokens}_{sem_percentile}_{sem_embedder}_{boilerplate_min_pages}"
        f":doc_{doc_target}_{doc_overlap}_{doc_embedder}"
    )
    return hashlib.md5(key.encode()).hexdigest()[:12]


def load_chunks(
    csv_path: Path,
    title_prefix: bool = True,
    cache_dir: Path | None = None,
    artifact_path: Path | None = None,
) -> list[dict]:
    from config import (
        CHUNK_BOILERPLATE_MIN_PAGES,
        CHUNK_LOGIC_VERSION,
        CHUNK_SEMANTIC_EMBEDDER,
        CHUNK_SEMANTIC_MAX_TOKENS,
        CHUNK_SEMANTIC_MIN_TOKENS,
        CHUNK_SEMANTIC_PERCENTILE,
        CHUNK_TITLE_PREFIX,
        DOC_CHUNK_EMBEDDER,
        DOC_CHUNK_OVERLAP,
        DOC_CHUNK_TARGET,
    )
    from src.chunkers import chunk_pages

    title_prefix = CHUNK_TITLE_PREFIX

    cache_file: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = _cache_key(
            csv_path, title_prefix, CHUNK_LOGIC_VERSION,
            CHUNK_SEMANTIC_MAX_TOKENS, CHUNK_SEMANTIC_MIN_TOKENS,
            CHUNK_SEMANTIC_PERCENTILE, CHUNK_SEMANTIC_EMBEDDER,
            CHUNK_BOILERPLATE_MIN_PAGES,
            DOC_CHUNK_TARGET, DOC_CHUNK_OVERLAP, DOC_CHUNK_EMBEDDER,
        )
        cache_file = cache_dir / f"chunks_{key}.pkl"
        if cache_file.exists():
            print(f"  [preprocess] Чанки из кеша ({cache_file.name})")
            with open(cache_file, "rb") as f:
                return pickle.load(f)

    rows: list[dict] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if len(row.get("text", "").strip()) >= 50:
                rows.append(dict(row))
    print(f"  [preprocess] Загружено {len(rows)} страниц из {csv_path.name}")

    chunks = chunk_pages(
        rows,
        max_tokens=CHUNK_SEMANTIC_MAX_TOKENS,
        min_tokens=CHUNK_SEMANTIC_MIN_TOKENS,
        adaptive_percentile=CHUNK_SEMANTIC_PERCENTILE,
        embedder_name=CHUNK_SEMANTIC_EMBEDDER,
        boilerplate_min_pages=CHUNK_BOILERPLATE_MIN_PAGES,
        doc_target_tokens=DOC_CHUNK_TARGET,
        doc_overlap_tokens=DOC_CHUNK_OVERLAP,
        doc_embedder=DOC_CHUNK_EMBEDDER,
        title_prefix=title_prefix,
    )

    if cache_file is not None:
        with open(cache_file, "wb") as f:
            pickle.dump(chunks, f)
        print(f"  [preprocess] Кеш сохранён: {len(chunks)} чанков → {cache_file.name}")

    if artifact_path is not None:
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        with open(artifact_path, "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    return chunks


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import ARTIFACTS_DIR, CACHE_DIR, CHUNK_TITLE_PREFIX, resolved_corpus_path

    corpus = resolved_corpus_path()
    print(f"Чанкую корпус: {corpus}")
    chunks = load_chunks(
        corpus,
        title_prefix=CHUNK_TITLE_PREFIX,
        cache_dir=CACHE_DIR,
        artifact_path=ARTIFACTS_DIR / "chunks.jsonl",
    )
    print(f"Всего чанков: {len(chunks)}")
    print("Пример:", chunks[0])
