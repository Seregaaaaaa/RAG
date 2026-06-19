# RAG-пайплайн — Альфа-Банк × МФТИ

RAG-система для ответов на вопросы клиентов по базе знаний alfabank.ru.

```
query → normalize + HyDE (один вызов LLM)
      → hybrid retrieval (bge-m3 dense + sparse + BM25, слияние RRF)
      → rerank (bge-reranker-v2-m3 cross-encoder)
      → context assembly (token budget + MMR + near-dup)
      → generation (Qwen 3.5 9B)
      → CSV: q_id, answer_new
```

## Быстрый старт

### 1. Зависимости

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Ключи

```bash
cp .env.example .env
# открыть .env и подставить TOGETHER_API_KEY (если будете запускать через Together AI)
```

`.env` уже в `.gitignore` — реальные ключи в репозиторий не уходят.

### 3. Дедупликация корпуса (один раз)

```bash
python src/preprocessing.py
```

Читает `data/websites.csv` (read-only), пишет `artifacts/websites_dedup.csv`.
Результат: 1937 → ~1719 страниц. Пайплайн подхватывает дедуп-корпус
автоматически, если файл существует.

### 4. Прогон

Есть **два варианта** запуска — переключаются переменной окружения `RAG_BACKEND`.

#### 4а. Локальный (MLX, последовательно) — для отладки

Нужно: Mac на Apple Silicon, скачанные веса Qwen3.5-9B-MLX-8bit
(путь в `config.MLX_MODEL`).

```bash
# короткий тест (10 вопросов, подробный лог)
RAG_BACKEND=mlx python src/run_pipeline.py --limit 10 --verbose --output test.csv

# полный прогон
RAG_BACKEND=mlx python src/run_pipeline.py --output my_run.csv

# докатить пропущенные q_id (после краша)
RAG_BACKEND=mlx python src/run_pipeline.py --resume --output my_run.csv
```

#### 4б. Облачный (Together AI, батчевый) — для боевых прогонов

Нужно: `TOGETHER_API_KEY` в `.env`.

```bash
RAG_BACKEND=together python src/run_pipeline.py --batch --output my_run.csv

# с регулировкой числа потоков
RAG_BACKEND=together python src/run_pipeline.py --batch \
    --norm-workers 25 --gen-workers 25 --output my_run.csv

# резюм после краша
RAG_BACKEND=together python src/run_pipeline.py --batch --resume --output my_run.csv
```

Батчевый режим разбит на 3 фазы:

* Phase 1 — normalize+HyDE для всех вопросов параллельно (25 потоков по умолч.).
* Phase 2 — retrieve+rerank на главном потоке (нужно для MPS).
* Phase 3 — генерация параллельно (25 потоков), естественно перекрывается с Phase 2.

## Структура

```
data/                  исходные CSV (read-only): websites, questions, sample_submission
src/                   пайплайн
  chunkers/            HTML semantic + document recursive
  preprocessing.py     дедупликация корпуса (запускается отдельно)
  preprocess.py        чанкование + кеш
  query.py             normalize + HyDE (один LLM-вызов)
  retrieve.py          DenseIndex / SparseIndex / HybridIndex
  rerank.py            bge-reranker-v2-m3
  generate.py          LLM-бэкенды (MLX или Together AI)
  run_pipeline.py      единый пайплайн (sequential или --batch)
eval/                  локальная валидация
  analyze.py           длина, списки, отказы относительно sample (псевдо-эталон)
  bert_recall.py       BERTScore recall + Recall-L proxy
config.py              все гиперпараметры
artifacts/             chunks.jsonl, websites_dedup.csv, отладочные JSONL
submissions/           готовые CSV (создаётся пайплайном, в .gitignore)
.cache/                чанки, эмбеддинги, кешированный normalize+HyDE (в .gitignore)
```

## Конфигурация

Все настройки — в `config.py`. Самые важные:

* `BACKEND` — `mlx` или `together` (читается из `RAG_BACKEND`).
* `RETRIEVAL_METHOD` — `hybrid` (по умолчанию) или `dense`.
* `RERANK_TOP_N` — сколько кандидатов в реранкер (60).
* `CONTEXT_TOKEN_BUDGET` — бюджет токенов на все чанки в промте (2000).
* `MMR_LAMBDA` — баланс relevance/diversity при сборке контекста (0.6).
* `RERANK_MIN_SCORE` — gate: ниже порога → «Нет ответа» (0.01).

## Модели

| Этап        | Модель                       | Откуда                    |
|-------------|------------------------------|---------------------------|
| Эмбеддинги  | `BAAI/bge-m3`                | HF (dense 1024-dim + sparse) |
| Реранкер    | `BAAI/bge-reranker-v2-m3`    | HF (cross-encoder)       |
| Генерация   | `Qwen/Qwen3.5-9B`            | Together AI или MLX-8bit |

bge-m3 и bge-reranker — open-source (MIT/Apache), Qwen3.5 — Apache-2.0.

## Локальная оценка

⚠️  `eval/analyze.py` и `eval/bert_recall.py` сравнивают наш CSV с
`sample_submission`, **предполагая что sample — эталонный ответ**. Это
лишь локальный прокси LB-метрики соревнования, не сама метрика.

```bash
python eval/analyze.py submissions/my_run.csv
python eval/bert_recall.py submissions/my_run.csv
```
