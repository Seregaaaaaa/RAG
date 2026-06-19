"""Кросс-энкодер реранкер bge-reranker-v2-m3.

Через transformers напрямую: FlagEmbedding несовместим с transformers >= 5.9 / Py 3.13.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

_model = None
_tokenizer = None
_device = None


def _get_reranker():
    global _model, _tokenizer, _device
    if _model is not None:
        return _model, _tokenizer, _device

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import HF_TOKEN, LOCAL_FILES_ONLY, RERANKER_MODEL

    if HF_TOKEN and not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = HF_TOKEN
    if LOCAL_FILES_ONLY and not os.environ.get("HF_HUB_OFFLINE"):
        os.environ["HF_HUB_OFFLINE"] = "1"

    print(f"  [rerank] Загружаю {RERANKER_MODEL}…")

    # Глушим варнинги transformers о torch_dtype/dtype при загрузке.
    _stderr, sys.stderr = sys.stderr, io.StringIO()
    try:
        _tokenizer = AutoTokenizer.from_pretrained(
            RERANKER_MODEL, use_fast=True, local_files_only=LOCAL_FILES_ONLY,
        )
        _model = AutoModelForSequenceClassification.from_pretrained(
            RERANKER_MODEL, dtype=torch.float16, local_files_only=LOCAL_FILES_ONLY,
        )
    finally:
        sys.stderr = _stderr

    if torch.backends.mps.is_available():
        _device = torch.device("mps")
    elif torch.cuda.is_available():
        _device = torch.device("cuda")
    else:
        _device = torch.device("cpu")

    _model = _model.to(_device).eval()
    print(f"  [rerank] загружен на {_device}.")
    return _model, _tokenizer, _device


def warmup() -> None:
    _get_reranker()


def rerank(query: str, chunks: list[dict], top_k: int | None = None) -> list[dict]:
    """Отсортировать chunks по релевантности к query. К чанку добавляется rerank_score."""
    import torch

    model, tokenizer, device = _get_reranker()

    pairs = [[query, c["text"]] for c in chunks]
    inputs = tokenizer(
        pairs, padding=True, truncation=True, max_length=512, return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits.squeeze(-1)
        scores = torch.sigmoid(logits).cpu().float().tolist()

    if isinstance(scores, float):
        scores = [scores]

    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    if top_k is not None:
        ranked = ranked[:top_k]
    return [{**c, "rerank_score": float(s)} for s, c in ranked]
