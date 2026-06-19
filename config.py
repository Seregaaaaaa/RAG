"""Конфигурация RAG-пайплайна. Бэкенд выбирается переменной RAG_BACKEND=mlx|together."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

# Пути
ROOT = Path(__file__).parent
WEBSITES_CSV = ROOT / "data" / "websites.csv"
QUESTIONS_CSV = ROOT / "data" / "questions.csv"
DEDUP_WEBSITES_CSV = ROOT / "artifacts" / "websites_dedup.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
SUBMISSIONS_DIR = ROOT / "submissions"
CACHE_DIR = ROOT / ".cache"


def resolved_corpus_path() -> Path:
    if DEDUP_ENABLED and DEDUP_WEBSITES_CSV.exists():
        return DEDUP_WEBSITES_CSV
    return WEBSITES_CSV


# Бэкенд генерации
BACKEND = os.environ.get("RAG_BACKEND", "mlx").lower()
if BACKEND not in {"mlx", "together"}:
    raise ValueError(
        f"Неподдерживаемый RAG_BACKEND={BACKEND!r}. Допустимо: 'mlx' или 'together'."
    )

TOGETHER_API_KEY = os.environ.get("TOGETHER_API_KEY", "")
TOGETHER_MODEL = "Qwen/Qwen3.5-9B"
TOGETHER_MAX_TOKENS = 800
TOGETHER_TEMPERATURE = 0.1

MLX_MODEL = "/Users/sergei/.lmstudio/models/lmstudio-community/Qwen3.5-9B-MLX-8bit"
MLX_MAX_TOKENS = 700

MAX_ANSWER_CHARS = 1800

# Дедупликация корпуса
DEDUP_ENABLED = True
DEDUP_KEEP = "newest"
NEAR_DUP_METHOD = "minhash"
# 0.92: на 0.85 ловили ложные совпадения на коротких страницах с общим nav/footer.
MINHASH_THRESHOLD = 0.92
MINHASH_NUM_PERM = 128
MINHASH_SHINGLE = 5
EMB_DUP_COSINE = 0.97

# Чанкование
CHUNK_TITLE_PREFIX = True
CHUNK_LOGIC_VERSION = 5  # инвалидирует кеш чанков

CHUNK_SEMANTIC_MAX_TOKENS = 360
CHUNK_SEMANTIC_MIN_TOKENS = 40
CHUNK_SEMANTIC_PERCENTILE = 40
CHUNK_SEMANTIC_EMBEDDER = "BAAI/bge-m3"
CHUNK_BOILERPLATE_MIN_PAGES = 5

DOC_CHUNK_TARGET = 300
DOC_CHUNK_OVERLAP = 40
DOC_CHUNK_EMBEDDER = "BAAI/bge-m3"

# Ретривал
RETRIEVAL_METHOD = "hybrid"
DENSE_MODEL = "BAAI/bge-m3"
RRF_K = 60
RETRIEVAL_CANDIDATE_N = 400

HYBRID_USE_BM25 = True
SPARSE_USE_RAW_QUERY = True
DENSE_USE_HYDE_ARM = True

SOURCE_WEIGHTING = True
SOURCE_HELPARTICLES_BOOST = 1.8
SOURCE_HELP_BOOST = 1.2
SOURCE_NAV_PENALTY = 0.7
SOURCE_PDF_PENALTY = 1.0

# Реранкер
USE_RERANKER = True
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_TOP_N = 60
RERANK_SCORE_GATE = True
RERANK_MIN_SCORE = 0.01

# Сборка контекста
CONTEXT_TOKEN_BUDGET = 2000
MAX_CHUNKS_PER_WEB_ID = 2
CONTEXT_NEAR_DUP_THRESHOLD = 0.92

USE_MMR = True
MMR_LAMBDA = 0.6

ADAPTIVE_CONTEXT = True
ADAPTIVE_STRONG_THRESHOLD = 0.35
ADAPTIVE_RELATIVE_CUTOFF = 0.12

# Нормализация запроса и HyDE
QUERY_TEMPLATE_VERSION = "v1"  # инвалидирует кеш .cache/queries/
QUERY_MAX_TOKENS = 300

# HuggingFace
HF_TOKEN = os.environ.get("HF_TOKEN") or None
LOCAL_FILES_ONLY = False
