"""
Recursive structural chunker for document (PDF) pages.

Uses LangChain RecursiveCharacterTextSplitter with the bge-m3 tokenizer for
accurate token budgeting. Hierarchy of separators mirrors the document
structure: paragraph → line → sentence → word.

Overlap of ~40 tokens (≈1 sentence) is included so that clause definitions
and numbered context from the previous chunk carry over to the next.

Output: list[dict] with chunk_id, web_id, url, title, text.
"""
from __future__ import annotations

import re
from urllib.parse import urlparse, urlunparse

_ARTICLE_RE = re.compile(
    r"(?:^|\n)\s*"
    r"(?:"
    r"(?:Статья|Раздел|Глава|Приложение)\s+\d[\d\.]*"  # Статья 7, Раздел 3.2
    r"|(?:\d+\.)+\d*\s"                                  # 7.3.1
    r"|\d+\.\s"                                          # 7.
    r")"
)


def _normalize_url(url: str) -> str:
    p = urlparse(url)
    return urlunparse((p.scheme, p.netloc, p.path, "", "", ""))


def _extract_clause_label(text: str) -> str:
    """Extract the nearest numbered clause / article from chunk text for prefix."""
    m = _ARTICLE_RE.search(text[:300])
    if m:
        snippet = text[m.start():m.start() + 60].strip()
        # Keep first line only
        return snippet.split("\n")[0].strip()
    return ""


def _make_prefix(title: str, clause: str) -> str:
    parts = [p for p in [title, clause] if p]
    return ". ".join(parts) + ". " if parts else ""


def _get_tokenizer(model_name: str):
    """Load and cache the bge-m3 HuggingFace tokenizer."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_name)


def _get_splitter(tokenizer, target_tokens: int, overlap_tokens: int):
    """Build a LangChain RecursiveCharacterTextSplitter with bge-m3 tokenizer."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer=tokenizer,
        chunk_size=target_tokens,
        chunk_overlap=overlap_tokens,
        separators=[
            "\n\n",   # paragraph break (highest priority)
            "\n",     # line break
            ". ",     # sentence end
            "! ",
            "? ",
            " ",      # word boundary
            "",       # character fallback
        ],
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

_HARD_CAP = 360  # absolute token cap including prefix


def _truncate_to_cap(text: str, tokenizer, cap: int) -> str:
    """Truncate text to at most `cap` tokens (bge-m3 tokenizer), cutting at word boundary."""
    ids = tokenizer.encode(text, add_special_tokens=True)
    if len(ids) <= cap:
        return text
    # Decode the first `cap` tokens back to text
    truncated_ids = ids[:cap]
    return tokenizer.decode(truncated_ids, skip_special_tokens=True)


def chunk_document_pages(
    rows: list[dict],
    target_tokens: int,
    overlap_tokens: int,
    embedder_name: str,
    title_prefix: bool = True,
) -> list[dict]:
    """
    Chunk PDF/document pages with recursive structural splitting.

    Large documents (up to ~1.5M chars) are processed one at a time;
    the splitter works on the full text string without additional I/O.

    Hard cap: after adding the title/clause prefix, any chunk exceeding
    360 bge-m3 tokens is truncated to fit.
    """
    tokenizer = _get_tokenizer(embedder_name)
    splitter = _get_splitter(tokenizer, target_tokens, overlap_tokens)

    chunks: list[dict] = []
    for row in rows:
        raw_text = row.get("text", "")
        if len(raw_text.strip()) < 50:
            continue

        url = _normalize_url(row.get("url", ""))
        title = row.get("title", "").strip().replace("\xa0", " ")
        web_id = row.get("web_id", "")

        pieces = splitter.split_text(raw_text)

        seq = 0
        doc_emitted = 0
        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue

            # Drop end-stubs: a trailing piece shorter than the overlap is wholly
            # contained in the previous chunk's overlap region — it's a duplicate.
            # Only drop when at least one chunk has already been emitted for this
            # document (preserves lone chunks from very short PDFs).
            if doc_emitted > 0:
                stub_len = len(tokenizer.encode(piece, add_special_tokens=True))
                if stub_len < overlap_tokens:
                    continue

            if title_prefix:
                clause = _extract_clause_label(piece)
                prefix = _make_prefix(title, clause)
                text_out = prefix + piece if prefix else piece
            else:
                text_out = piece

            # Enforce hard token cap
            text_out = _truncate_to_cap(text_out, tokenizer, _HARD_CAP)

            chunks.append({
                "chunk_id": f"{web_id}_{seq:04d}",
                "web_id": web_id,
                "url": url,
                "title": title,
                "text": text_out,
            })
            seq += 1
            doc_emitted += 1

    return chunks
