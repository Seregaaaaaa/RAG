"""
Semantic chunker for HTML pages.

Pipeline per page:
  1. Cross-corpus boilerplate removal (nav/footer lines seen in ≥N pages;
     content lines with digits/prices/phones/tables are always protected)
  2. Per-page noise cleaning (short stubs, blank runs)
  3. Sentence segmentation via razdel (Russian-aware)
  4. AdaptiveSemanticChunker — bge-m3 embeddings + percentile-based threshold
     Embeddings are pre-computed in a single batch across the whole corpus.
  5. Merge short bodies (< min_tokens) with the next chunk
  6. Split oversized bodies (> max_tokens) with RecursiveCharacterTextSplitter
  7. Title + URL breadcrumb prefix prepended to each chunk body

Chunk contract (unchanged): dict with chunk_id, web_id, url, title, text.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any
from urllib.parse import urlparse, urlunparse

import numpy as np
from chonkie.embeddings.base import BaseEmbeddings


# ---------------------------------------------------------------------------
# URL helpers
# ---------------------------------------------------------------------------

def _normalize_url(url: str) -> str:
    p = urlparse(url)
    return urlunparse((p.scheme, p.netloc, p.path, "", "", ""))


def _url_breadcrumbs(url: str) -> str:
    segments = [
        s for s in urlparse(url).path.split("/")
        if s and not s.isdigit() and len(s) > 1
    ]
    return " › ".join(segments)


def _make_prefix(title: str, url: str) -> str:
    title = title.replace("\xa0", " ").strip()
    parts = [p for p in [title, _url_breadcrumbs(url)] if p]
    return ". ".join(parts) + ". " if parts else ""


# ---------------------------------------------------------------------------
# Cross-corpus boilerplate detection  (Priority-1 fix)
# ---------------------------------------------------------------------------

_PHONE_RE = re.compile(r"\+7|\b8\s*\(?\d{3}|\d{3}[\s\-]\d{2}[\s\-]\d{2}")


def _is_content_line(s: str) -> bool:
    """Return True if the line must NOT be treated as boilerplate.

    Protects: numbers (rates, limits, amounts), price symbols, phone numbers,
    table-cell markers (|).  These are exactly the factual details that drive
    recall on the evaluation metric.
    """
    if re.search(r"\d", s):
        return True
    if any(c in s for c in ("%", "₽")):
        return True
    if "руб" in s.lower():
        return True
    if "|" in s:
        return True
    if _PHONE_RE.search(s):
        return True
    return False


def _is_nav_fragment(s: str) -> bool:
    """Return True if the line looks like a menu/nav/footer item.

    Heuristic: no terminal sentence punctuation → likely a navigation label.
    Complete sentences (ending in . ! ?) are kept even when repeated.
    """
    return not s.rstrip().endswith((".", "!", "?"))


def detect_boilerplate(rows: list[dict], min_pages: int, min_len: int = 8) -> frozenset[str]:
    """Identify navigation/footer lines appearing in ≥ min_pages distinct pages.

    A line is eligible for removal ONLY when ALL three conditions hold:
      1. appears in ≥ min_pages pages
      2. contains no content signals (digits, %, ₽, phone, table |)
      3. is a nav fragment (no terminal punctuation)

    This protects phone numbers, rates, limits, and table cells from removal.
    """
    line_page_count: Counter = Counter()
    for row in rows:
        seen: set[str] = set()
        for line in row.get("text", "").split("\n"):
            s = line.strip()
            if len(s) >= min_len and s not in seen:
                seen.add(s)
                line_page_count[s] += 1

    boilerplate = frozenset(
        line
        for line, cnt in line_page_count.items()
        if cnt >= min_pages
        and not _is_content_line(line)
        and _is_nav_fragment(line)
    )
    return boilerplate


# ---------------------------------------------------------------------------
# Per-page text cleaning
# ---------------------------------------------------------------------------

def _clean_html_text(text: str, boilerplate: frozenset[str], min_line_len: int = 8) -> str:
    lines = []
    for line in text.split("\n"):
        s = line.strip()
        if not s or s in boilerplate or len(s) < min_line_len:
            continue
        lines.append(s)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Russian sentence segmentation (razdel)
# ---------------------------------------------------------------------------

def _presegment(text: str, min_sent_chars: int = 20) -> str:
    from razdel import sentenize
    sentences = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        for sent in sentenize(line):
            s = sent.text.strip()
            if len(s) >= min_sent_chars:
                sentences.append(s)
    return "\n".join(sentences)


# ---------------------------------------------------------------------------
# bge-m3 embedding adapter — implements chonkie BaseEmbeddings
# ---------------------------------------------------------------------------

class BGEM3Embeddings(BaseEmbeddings):
    """Wraps BGEM3FlagModel as a chonkie BaseEmbeddings.

    embed_batch() uses a pre_computed dict (populated externally before chunking)
    for O(1) lookup during AdaptiveSemanticChunker calls.  Any sentence not in
    the cache falls back to a live model call.
    """

    _DIM = 1024

    def __init__(self, model_name: str) -> None:
        super().__init__()
        self.model_name = model_name
        self._flag_model = None
        self._hf_tokenizer = None
        self.pre_computed: dict[str, np.ndarray] = {}

    # --- required abstract interface ----------------------------------------

    def embed(self, text: str) -> np.ndarray:
        if text in self.pre_computed:
            return self.pre_computed[text]
        v = self._flag().encode([text], batch_size=1, max_length=512)["dense_vecs"][0]
        v = v.astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-12)

    @property
    def dimension(self) -> int:
        return self._DIM

    def get_tokenizer(self) -> Any:
        return self._tok()

    # --- override for performance -------------------------------------------

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        if self.pre_computed:
            # ChonKie may include delimiters (\n) in sentence strings; strip for cache lookup.
            # Trailing whitespace is semantically irrelevant for embeddings.
            keys = [t.strip() for t in texts]
            missing = [k for k in keys if k not in self.pre_computed]
            if missing:
                vecs = self._flag().encode(missing, batch_size=64, max_length=512)["dense_vecs"]
                vecs = vecs.astype(np.float32)
                norms = np.linalg.norm(vecs, axis=-1, keepdims=True) + 1e-12
                vecs = vecs / norms
                for s, v in zip(missing, vecs):
                    self.pre_computed[s] = v
            return [self.pre_computed[k] for k in keys]

        vecs = self._flag().encode(texts, batch_size=64, max_length=512)["dense_vecs"]
        vecs = vecs.astype(np.float32)
        norms = np.linalg.norm(vecs, axis=-1, keepdims=True) + 1e-12
        return list(vecs / norms)

    def similarity(self, u: np.ndarray, v: np.ndarray) -> np.float32:
        return np.float32(np.dot(u, v))

    # --- internal lazy loading ----------------------------------------------

    def _flag(self):
        if self._flag_model is not None:
            return self._flag_model
        try:
            from src.retrieve import _get_dense_index
            dense = _get_dense_index()
            if dense is not None and hasattr(dense, "_model"):
                self._flag_model = dense._model
                return self._flag_model
        except Exception:
            pass
        from FlagEmbedding import BGEM3FlagModel
        print(f"  [semantic-chunker] Loading {self.model_name} for boundary detection...")
        self._flag_model = BGEM3FlagModel(self.model_name, use_fp16=True)
        print("  [semantic-chunker] Model ready.")
        return self._flag_model

    def _tok(self):
        if self._hf_tokenizer is not None:
            return self._hf_tokenizer
        from transformers import AutoTokenizer
        self._hf_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        return self._hf_tokenizer


# ---------------------------------------------------------------------------
# Adaptive threshold wrapper around SemanticChunker
# ---------------------------------------------------------------------------

class AdaptiveSemanticChunker:
    """SemanticChunker with per-document percentile-based threshold.

    skip_window=0 — SDPMChunker skip-merge is disabled; it merges semantically
    distant fragments which breaks FAQ Q&A separation.
    """

    def __init__(
        self,
        embedding_model: BGEM3Embeddings,
        max_tokens: int,
        adaptive_percentile: float,
        similarity_window: int = 2,
        min_characters_per_sentence: int = 20,
    ) -> None:
        from chonkie import SemanticChunker

        self._percentile = adaptive_percentile
        self._inner = SemanticChunker(
            embedding_model=embedding_model,
            chunk_size=max_tokens,
            threshold=0.5,
            similarity_window=similarity_window,
            min_sentences_per_chunk=1,
            min_characters_per_sentence=min_characters_per_sentence,
            delim=["\n"],
            include_delim="prev",
            skip_window=0,
            filter_window=5,
            filter_polyorder=3,
            filter_tolerance=0.2,
        )

    def chunk(self, text: str) -> list:
        inner = self._inner

        sentences = inner._prepare_sentences(text)
        if not sentences:
            return []
        if len(sentences) <= inner.similarity_window:
            return inner.chunk(text)

        similarities = inner._get_similarity(sentences)

        if len(similarities) >= inner.filter_window:
            adaptive_thresh = float(np.percentile(similarities, self._percentile))
            adaptive_thresh = max(0.05, min(0.95, adaptive_thresh))
        else:
            adaptive_thresh = inner.threshold

        saved = inner.threshold
        inner.threshold = adaptive_thresh
        try:
            split_indices = inner._get_split_indices(similarities)
            groups = inner._group_sentences(sentences, split_indices)
            final_groups = inner._split_groups(groups)
            chunks = inner._create_chunks(final_groups)
        finally:
            inner.threshold = saved

        return chunks


# ---------------------------------------------------------------------------
# Post-processing: merge short chunks, split oversized chunks
# ---------------------------------------------------------------------------

def _merge_short_bodies(bodies: list[str], min_tokens: int, tokenizer) -> list[str]:
    """Left-to-right greedy merge: body < min_tokens is joined with the next chunk."""
    if not bodies or min_tokens <= 0:
        return bodies

    def tok_len(t: str) -> int:
        return len(tokenizer.encode(t, add_special_tokens=True))

    result = list(bodies)
    changed = True
    while changed and len(result) > 1:
        changed = False
        new: list[str] = []
        i = 0
        while i < len(result):
            if tok_len(result[i]) < min_tokens and i < len(result) - 1:
                new.append(result[i] + "\n" + result[i + 1])
                i += 2
                changed = True
            else:
                new.append(result[i])
                i += 1
        result = new
    return result


def _split_oversized_bodies(
    bodies: list[str], max_tokens: int, tokenizer
) -> list[str]:
    """Split any body exceeding max_tokens using RecursiveCharacterTextSplitter.

    Uses max_tokens as the target for bodies (prefix is ~8-30 tokens, so final
    chunks stay safely within 360 after prefix is prepended).
    Extended separator set includes | and ; to break dense table rows and lists.
    overlap=0 — semantic boundaries are already set by the outer chunker.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    # Build the splitter lazily (cached for the duration of this call)
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer=tokenizer,
        chunk_size=max_tokens,
        chunk_overlap=0,
        separators=["\n\n", "\n", ". ", "! ", "? ", "| ", "; ", ", ", " ", ""],
    )

    result: list[str] = []
    for body in bodies:
        tok_count = len(tokenizer.encode(body, add_special_tokens=True))
        if tok_count <= max_tokens:
            result.append(body)
        else:
            pieces = splitter.split_text(body)
            result.extend(p.strip() for p in pieces if p.strip())
    return result


# ---------------------------------------------------------------------------
# Batch pre-computation of sentence embeddings  (Priority-3b speedup)
# ---------------------------------------------------------------------------

def _precompute_embeddings(
    emb: BGEM3Embeddings,
    page_sentences: list[list[str]],
    batch_size: int = 512,
) -> None:
    """Encode all unique sentences from the corpus in one large batch.

    Populates emb.pre_computed so subsequent embed_batch() calls are O(1)
    dict lookups instead of model forward passes.
    """
    import time

    unique = list(dict.fromkeys(s for sentences in page_sentences for s in sentences))
    if not unique:
        return

    t0 = time.perf_counter()
    model = emb._flag()
    vecs = model.encode(unique, batch_size=batch_size, max_length=512)["dense_vecs"]
    vecs = vecs.astype(np.float32)
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True) + 1e-12
    vecs = vecs / norms
    emb.pre_computed = {s: v for s, v in zip(unique, vecs)}
    elapsed = time.perf_counter() - t0
    print(
        f"  [semantic-chunker] Batch encoded {len(unique)} sentences "
        f"({elapsed:.0f}s, batch_size={batch_size})"
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def chunk_html_pages(
    rows: list[dict],
    max_tokens: int,
    min_tokens: int,
    adaptive_percentile: float,
    embedder_name: str,
    boilerplate: frozenset[str],
) -> list[dict]:
    """Chunk HTML pages with the adaptive semantic chunker.

    Steps:
      1. Clean + presegment all pages (fast, CPU only)
      2. Batch-encode all unique sentences in one bge-m3 pass (P3b speedup)
      3. Per-page: AdaptiveSemanticChunker → merge short → split oversized
      4. Prepend title+URL prefix to each body
    """
    emb = BGEM3Embeddings(embedder_name)
    tokenizer = emb._tok()
    chunker = AdaptiveSemanticChunker(
        embedding_model=emb,
        max_tokens=max_tokens,
        adaptive_percentile=adaptive_percentile,
    )

    # --- Pass 1: clean + presegment all pages --------------------------------
    page_data: list[tuple[dict, str, str, str]] = []   # (row, segmented, prefix)
    page_sentences: list[list[str]] = []

    for row in rows:
        raw_text = row.get("text", "")
        if len(raw_text.strip()) < 50:
            continue

        cleaned = _clean_html_text(raw_text, boilerplate)
        if len(cleaned.strip()) < 50:
            continue

        segmented = _presegment(cleaned)
        if not segmented.strip():
            continue

        url = _normalize_url(row.get("url", ""))
        title = row.get("title", "").strip()
        prefix = _make_prefix(title, url)

        sentences = [s for s in segmented.split("\n") if s.strip()]
        page_data.append((row, segmented, prefix))
        page_sentences.append(sentences)

    # --- Pass 2: batch-encode all unique sentences ---------------------------
    _precompute_embeddings(emb, page_sentences)

    # --- Pass 3: chunk each page using cached embeddings ---------------------
    chunks: list[dict] = []
    for (row, segmented, prefix), _ in zip(page_data, page_sentences):
        web_id = row["web_id"]
        url = _normalize_url(row.get("url", ""))
        title = row.get("title", "").strip()

        page_chunks = chunker.chunk(segmented)
        bodies = [c.text.strip() for c in page_chunks if c.text.strip()]
        bodies = _merge_short_bodies(bodies, min_tokens, tokenizer)
        bodies = _split_oversized_bodies(bodies, max_tokens, tokenizer)

        for seq, body in enumerate(bodies):
            text_out = prefix + body if prefix else body
            # Prefix adds ~20–50 tokens; truncate if total exceeds cap.
            ids = tokenizer.encode(text_out, add_special_tokens=True)
            if len(ids) > max_tokens:
                text_out = tokenizer.decode(ids[:max_tokens], skip_special_tokens=True)
            chunks.append({
                "chunk_id": f"{web_id}_{seq:04d}",
                "web_id": web_id,
                "url": url,
                "title": title,
                "text": text_out,
            })

    return chunks
