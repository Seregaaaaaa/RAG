"""Диспетчер чанкеров: html → semantic, document → recursive."""

from __future__ import annotations


def chunk_pages(
    rows: list[dict],
    max_tokens: int,
    min_tokens: int,
    adaptive_percentile: float,
    embedder_name: str,
    boilerplate_min_pages: int,
    doc_target_tokens: int,
    doc_overlap_tokens: int,
    doc_embedder: str,
    title_prefix: bool,
) -> list[dict]:
    from src.chunkers.recursive import chunk_document_pages
    from src.chunkers.semantic import chunk_html_pages, detect_boilerplate

    html_rows = [r for r in rows if r.get("kind") == "html"]
    doc_rows = [r for r in rows if r.get("kind") == "document"]

    print(f"  [chunker] {len(html_rows)} HTML страниц → semantic chunker")
    print(f"  [chunker] {len(doc_rows)} document страниц → recursive chunker")

    chunks: list[dict] = []

    if html_rows:
        print(f"  [chunker] Ищу boilerplate по {len(html_rows)} HTML страницам…")
        boilerplate = detect_boilerplate(html_rows, min_pages=boilerplate_min_pages)
        print(f"  [chunker] Найдено {len(boilerplate)} boilerplate-строк.")

        html_chunks = chunk_html_pages(
            html_rows,
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            adaptive_percentile=adaptive_percentile,
            embedder_name=embedder_name,
            boilerplate=boilerplate,
        )
        print(f"  [chunker] HTML → {len(html_chunks)} чанков")
        chunks.extend(html_chunks)

    if doc_rows:
        doc_chunks = chunk_document_pages(
            doc_rows,
            target_tokens=doc_target_tokens,
            overlap_tokens=doc_overlap_tokens,
            embedder_name=doc_embedder,
            title_prefix=title_prefix,
        )
        print(f"  [chunker] documents → {len(doc_chunks)} чанков")
        chunks.extend(doc_chunks)

    return chunks
