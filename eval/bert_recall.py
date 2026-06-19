"""
BERTScore recall + Recall-L proxy.

⚠️  ПРЕДПОЛОЖЕНИЕ: sample_submission используется как «эталонный ответ»
    (псевдо-gold). Реальная разметка — на стороне организаторов соревнования,
    мы её не видим. Все числа здесь — локальный прокси LB-метрики, а не она сама.
    Если sample систематически даёт неверный ответ — наш «низкий gap» будет
    означать «согласие с ошибкой sample», не «качество».

Метрики:
  R(ours→sample)   candidate=наш ответ, reference=sample
  R(sample→ours)   candidate=sample,    reference=наш ответ
  Recall-L         R(ours→sample) × L(la/lr) — точная формула конкурса
  R(chunks→sample) candidate=чанки, reference=sample  (--debug)

L(q) = 1                    la ≤ 1.5·lr
       -(2/3)·(la/lr) + 2   1.5·lr < la < 3·lr
       0                    la ≥ 3·lr

Recall-L = mean_{q ∈ Q}[ R_BERT(q) × L(q) ]  — один скаляр, прокси LB.

Usage:
  python eval/bert_recall.py submissions/my_run.csv
  python eval/bert_recall.py submissions/my_run.csv --mbert
  python eval/bert_recall.py submissions/my_run.csv --debug artifacts/debug_X.jsonl --device mps
  python eval/bert_recall.py submissions/my_run.csv --leaderboard eval/lb_log.csv
  python eval/bert_recall.py submissions/my_run.csv --mbert --leaderboard eval/lb_log.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
import warnings
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("filelock").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

try:
    from bert_score import score as bert_score_fn
except ImportError:
    sys.exit("bert-score not installed.\nRun: pip install bert-score")

ROOT = Path(__file__).parent.parent
DEFAULT_SAMPLE = ROOT / "data" / "sample_submission.csv"

REFUSAL_RE = re.compile(
    r"(нет\s+(ответа|информации)|в\s+предоставленной\s+баз)", re.IGNORECASE
)

_CUSTOM_LAYERS: dict[str, int] = {
    "BAAI/bge-m3": 17,
    "BAAI/bge-reranker-v2-m3": 17,
}

_MBERT_MODEL = "bert-base-multilingual-cased"

_CHUNK_TEXT_MAX = 1500  # chars; bge-m3 truncates at 512 tok anyway (~1 tok ≈ 3 chars)


# ── Helpers ───────────────────────────────────────────────────────────────────

def is_refusal(text: str) -> bool:
    t = text.strip().rstrip(".")
    if t in ("Нет ответа", "Нет ответа."):
        return True
    return bool(REFUSAL_RE.search(text))


def load_csv(path: Path) -> dict[int, str]:
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[int(row["q_id"])] = row["answer_new"].strip()
    return rows


def load_debug(path: Path) -> dict[int, str]:
    result = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            qid = int(d["q_id"])
            chunks = d.get("chunks", [])
            text = "\n\n".join(c.get("text", "") for c in chunks if c.get("text", ""))
            result[qid] = text[:_CHUNK_TEXT_MAX]
    return result


def bscore(
    candidates: list[str],
    references: list[str],
    model: str,
    batch_size: int,
    device: str | None,
    rescale: bool = False,
) -> list[float]:
    kwargs: dict = dict(
        model_type=model,
        batch_size=batch_size,
        verbose=False,
        rescale_with_baseline=rescale,
    )
    if model in _CUSTOM_LAYERS:
        kwargs["num_layers"] = _CUSTOM_LAYERS[model]
    if device:
        kwargs["device"] = device
    _, R, _ = bert_score_fn(candidates, references, **kwargs)
    return R.tolist()


# ── Recall-L formula (exact from competition PDF) ─────────────────────────────

_tok_cache: dict[str, object] = {}


def _get_tokenizer(model: str):
    if model not in _tok_cache:
        from transformers import AutoTokenizer
        _tok_cache[model] = AutoTokenizer.from_pretrained(model)
    return _tok_cache[model]


def _tok_len(text: str, tok) -> int:
    return len(tok.encode(text, add_special_tokens=False))


def length_coeff(l_a: int, l_r: int) -> float:
    """L(q) per PDF formula: no penalty up to 1.5×, linear decay to 3×, zero beyond."""
    if l_r == 0:
        return 1.0
    ratio = l_a / l_r
    if ratio <= 1.5:
        return 1.0
    elif ratio < 3.0:
        return -(2.0 / 3.0) * ratio + 2.0
    else:
        return 0.0


def compute_recall_l(
    qids: list[int],
    r_bert: list[float],        # aligned to qids (same order)
    ours: dict[int, str],
    sample: dict[int, str],
    model: str,
) -> tuple[float, list[float]]:
    """Return (mean_recall_l, per_q_list) for the given qids."""
    tok = _get_tokenizer(model)
    per_q: list[float] = []
    for i, q in enumerate(qids):
        l_a = _tok_len(ours[q], tok)
        l_r = _tok_len(sample[q], tok)
        L = length_coeff(l_a, l_r)
        per_q.append(r_bert[i] * L)
    mean = sum(per_q) / len(per_q) if per_q else 0.0
    return mean, per_q


# ── Formatting ────────────────────────────────────────────────────────────────

def fmt_row(label: str, vals: list[float], n_total: int) -> str:
    if not vals:
        return f"  {label:<42}  —"
    s = sorted(vals)
    n = len(s)
    mean = sum(s) / n
    median = s[n // 2]
    p25 = s[n // 4]
    p75 = s[3 * n // 4]
    lo = s[0]
    hi = s[-1]
    return (
        f"  {label:<42}  "
        f"mean={mean:.4f}  med={median:.4f}  "
        f"p25={p25:.4f}  p75={p75:.4f}  "
        f"min={lo:.4f}  max={hi:.4f}  n={n}"
    )


def hist(vals: list[float]) -> None:
    if not vals:
        return
    n = len(vals)
    buckets = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.95), (0.95, 1.01)]
    for lo, hi in buckets:
        cnt = sum(1 for v in vals if lo <= v < hi)
        bar = "█" * round(cnt * 30 / n) if n else ""
        print(f"    [{lo:.2f}–{hi:.2f})  {cnt:4d}  {100*cnt/n:5.1f}%  {bar}")


def worst_examples(
    ids: list[int],
    scores: list[float],
    cands: dict[int, str],
    refs: dict[int, str],
    questions: dict[int, str],
    n: int,
) -> None:
    pairs = sorted(zip(scores, ids))[:n]
    for sc, qid in pairs:
        q = questions.get(qid, "?")
        c = cands.get(qid, "")
        r = refs.get(qid, "")
        print(f"\n    q_id={qid}  score={sc:.4f}")
        print(f"    Вопрос: «{q[:100]}»")
        print(f"    [наш]  {c[:200]}")
        print(f"    [smp]  {r[:200]}")


# ── Recall-L section printer ──────────────────────────────────────────────────

def print_recall_l_section(
    model_label: str,
    qids: list[int],
    r_o2s: list[float],         # BERTScore recall(ours→sample), aligned to qids
    ours: dict[int, str],
    sample: dict[int, str],
    tok_model: str,
    tn: list[int],
    tp: list[int],
    fp: list[int],
    fn: list[int],
    W: int,
) -> float:
    """Compute + print Recall-L breakdown. Returns overall scalar."""
    r_by_qid = {q: r_o2s[i] for i, q in enumerate(qids)}

    def rl_for(ids: list[int]) -> tuple[float, list[float]]:
        if not ids:
            return 0.0, []
        r_sub = [r_by_qid[q] for q in ids]
        return compute_recall_l(ids, r_sub, ours, sample, tok_model)

    mean_all, _ = rl_for(qids)
    mean_tn, _ = rl_for(tn)
    mean_tp, _ = rl_for(tp)
    mean_fp, _ = rl_for(fp)
    mean_fn, _ = rl_for(fn)

    print(f"\n{'═'*W}")
    print(f"  Recall-L  [{model_label}]  (псевдо-LB прокси)")
    print(f"{'═'*W}")
    print(f"  {'ALL  (весь набор):':<46}  {mean_all:.6f}  ← главный скаляр")
    print(f"  {'TN   оба отвечают       (n={len(tn):4d}):':46}  {mean_tn:.6f}")
    print(f"  {'TP   оба отказывают     (n={len(tp):4d}):':46}  {mean_tp:.6f}")
    print(f"  {'FP   мы отказываем      (n={len(fp):4d}):':46}  {mean_fp:.6f}")
    print(f"  {'FN   мы даём, smp нет   (n={len(fn):4d}):':46}  {mean_fn:.6f}")

    # Length distribution stats
    tok = _get_tokenizer(tok_model)
    la_all = [_tok_len(ours[q], tok) for q in qids]
    lr_all = [_tok_len(sample[q], tok) for q in qids]
    ratios = [la_all[i] / max(1, lr_all[i]) for i in range(len(qids))]
    penalized = sum(1 for r in ratios if r > 1.5)
    zeroed    = sum(1 for r in ratios if r >= 3.0)
    print(f"\n  Длины (токены модели {tok_model}):")
    la_nz = [l for l in la_all if l > 0]
    lr_nz = [l for l in lr_all if l > 0]
    print(f"    наши:   mean={sum(la_nz)/max(1,len(la_nz)):.0f}  "
          f"p50={sorted(la_nz)[len(la_nz)//2]}  max={max(la_nz)}")
    print(f"    sample: mean={sum(lr_nz)/max(1,len(lr_nz)):.0f}  "
          f"p50={sorted(lr_nz)[len(lr_nz)//2]}  max={max(lr_nz)}")
    print(f"    ratio > 1.5 (штраф):  {penalized:4d}  ({100*penalized/len(qids):.1f}%)")
    print(f"    ratio ≥ 3.0 (нуль):   {zeroed:4d}  ({100*zeroed/len(qids):.1f}%)")

    return mean_all


# ── Leaderboard correlation ───────────────────────────────────────────────────

def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / n
    sx = (sum((x - mx) ** 2 for x in xs) / n) ** 0.5
    sy = (sum((y - my) ** 2 for y in ys) / n) ** 0.5
    return cov / (sx * sy) if sx > 0 and sy > 0 else float("nan")


def _spearman(xs: list[float], ys: list[float]) -> float:
    def rank(vals: list[float]) -> list[float]:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        for pos, orig in enumerate(order):
            r[orig] = float(pos + 1)
        return r
    return _pearson(rank(xs), rank(ys))


def leaderboard_update(
    lb_path: str,
    cur_name: str,
    proxy_bge: float,
    proxy_mbert: float | None,
    W: int,
) -> None:
    """Append current run to leaderboard CSV and print correlation if ≥2 points."""
    lb_file = Path(lb_path)
    fieldnames = ["name", "lb_score", "proxy_bge", "proxy_mbert"]

    # Load existing rows
    rows: list[dict] = []
    if lb_file.exists():
        with open(lb_file, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    # Append current run if not already present
    existing = {r["name"] for r in rows}
    if cur_name not in existing:
        rows.append({
            "name": cur_name,
            "lb_score": "",
            "proxy_bge": f"{proxy_bge:.6f}",
            "proxy_mbert": f"{proxy_mbert:.6f}" if proxy_mbert is not None else "",
        })
        lb_file.parent.mkdir(parents=True, exist_ok=True)
        with open(lb_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n  Запись добавлена → {lb_file}")
        print(f"  Заполните lb_score (реальный скор с платформы) вручную.")
    else:
        # Update proxy scores for current run
        for r in rows:
            if r["name"] == cur_name:
                r["proxy_bge"] = f"{proxy_bge:.6f}"
                if proxy_mbert is not None:
                    r["proxy_mbert"] = f"{proxy_mbert:.6f}"
        with open(lb_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    # Correlation: rows that have both lb_score and proxy_bge
    cal_bge = [
        (float(r["lb_score"]), float(r["proxy_bge"]))
        for r in rows
        if r.get("lb_score") and r.get("proxy_bge")
    ]
    cal_mb = [
        (float(r["lb_score"]), float(r["proxy_mbert"]))
        for r in rows
        if r.get("lb_score") and r.get("proxy_mbert")
    ]

    if len(cal_bge) < 2:
        print(f"  (нужно ≥2 строки с lb_score для корреляции)")
        return

    lb_v = [x[0] for x in cal_bge]
    bg_v = [x[1] for x in cal_bge]
    p_bge = _pearson(lb_v, bg_v)
    s_bge = _spearman(lb_v, bg_v)

    print(f"\n{'─'*W}")
    print(f"  Калибровка proxy vs лидерборд  (n={len(cal_bge)} точек)")
    print(f"{'─'*W}")
    print(f"  {'Файл':<40}  lb_score  proxy_bge  proxy_mbert")
    for r in rows:
        if r.get("lb_score") and r.get("proxy_bge"):
            mb_str = f"  {float(r['proxy_mbert']):.6f}" if r.get("proxy_mbert") else "  —"
            print(f"  {r['name']:<40}  {float(r['lb_score']):.6f}  {float(r['proxy_bge']):.6f}{mb_str}")
    print(f"{'─'*W}")
    print(f"  proxy_bge  Pearson r  = {p_bge:+.4f}  |  Spearman ρ = {s_bge:+.4f}")

    if len(cal_mb) >= 2:
        lb_v2 = [x[0] for x in cal_mb]
        mb_v  = [x[1] for x in cal_mb]
        p_mb  = _pearson(lb_v2, mb_v)
        s_mb  = _spearman(lb_v2, mb_v)
        print(f"  proxy_mbert Pearson r  = {p_mb:+.4f}  |  Spearman ρ = {s_mb:+.4f}")
        best = "bge-m3" if abs(s_bge) >= abs(s_mb) else "mbert"
        print(f"  → Лучший прокси для ранжирования: {best}")

    qual = {0.9: "✓ сильная", 0.7: "~ умеренная"}.get(
        next((t for t in (0.9, 0.7) if abs(s_bge) >= t), 0.0),
        "✗ слабая",
    )
    print(f"  Корреляция bge-м3 прокси: {qual}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("submission")
    parser.add_argument("--sample", default=str(DEFAULT_SAMPLE))
    parser.add_argument("--debug", default=None)
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--mbert", action="store_true",
                        help=f"Also compute Recall-L with {_MBERT_MODEL}")
    parser.add_argument("--rescale", action="store_true",
                        help="Use rescale_with_baseline=True (не формула конкурса)")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default=None, help="cpu / cuda / mps")
    parser.add_argument("--worst", type=int, default=3)
    parser.add_argument("--leaderboard", default=None,
                        help="CSV лог: name,lb_score,proxy_bge,proxy_mbert — для калибровки")
    args = parser.parse_args()

    def _resolve(p: str, hint: Path) -> Path:
        path = Path(p)
        if path.exists():
            return path
        alt = hint / path.name
        if alt.exists():
            return alt
        sys.exit(f"File not found: {p}")

    sub_path    = _resolve(args.submission, ROOT / "submissions")
    sample_path = _resolve(args.sample, ROOT / "submissions")

    ours   = load_csv(sub_path)
    sample = load_csv(sample_path)

    questions: dict[int, str] = {}
    q_csv = ROOT / "data" / "questions.csv"
    if q_csv.exists():
        with open(q_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                questions[int(row["q_id"])] = row["query"]

    qids = sorted(set(ours) & set(sample))

    W = 74
    print(f"\n{'═'*W}")
    print(f"  BERTScore + Recall-L  —  {sub_path.name}")
    print(f"  Модель: {args.model}   Вопросов: {len(qids)}   rescale={args.rescale}")
    print(f"{'═'*W}")

    # ── Категоризация ──────────────────────────────────────────────────────────
    tn = [q for q in qids if not is_refusal(ours[q]) and not is_refusal(sample[q])]
    tp = [q for q in qids if is_refusal(ours[q]) and is_refusal(sample[q])]
    fp = [q for q in qids if is_refusal(ours[q]) and not is_refusal(sample[q])]
    fn = [q for q in qids if not is_refusal(ours[q]) and is_refusal(sample[q])]

    n = len(qids)
    print(f"\n  Категории:")
    print(f"    TN оба отвечают:             {len(tn):4d}  ({100*len(tn)/n:.0f}%)")
    print(f"    TP оба отказывают:           {len(tp):4d}  ({100*len(tp)/n:.0f}%)")
    print(f"    FP мы отказываем, smp даёт: {len(fp):4d}  ({100*len(fp)/n:.0f}%)")
    print(f"    FN мы даём, smp отказывает:  {len(fn):4d}  ({100*len(fn)/n:.0f}%)")

    # ── BERTScore (основная модель) ────────────────────────────────────────────
    print(f"\n  Загружаю {args.model} и считаю BERTScore...", flush=True)

    all_cands_o = [ours[q]   for q in qids]
    all_cands_s = [sample[q] for q in qids]

    r_o2s = bscore(all_cands_o, all_cands_s, args.model, args.batch, args.device, args.rescale)
    print(f"    R(ours→sample): готово", flush=True)
    r_s2o = bscore(all_cands_s, all_cands_o, args.model, args.batch, args.device, args.rescale)
    print(f"    R(sample→ours): готово", flush=True)

    idx = {q: i for i, q in enumerate(qids)}

    def scores_for(ids: list[int], r: list[float]) -> list[float]:
        return [r[idx[q]] for q in ids]

    # ── Chunks (опционально) ───────────────────────────────────────────────────
    chunks_by_qid: dict[int, str] = {}
    c2s_by_qid:    dict[int, float] = {}

    if args.debug:
        debug_path = _resolve(args.debug, ROOT / "artifacts")
        chunks_by_qid = load_debug(debug_path)
        chunk_ids_all = [
            q for q in qids
            if not is_refusal(sample[q]) and chunks_by_qid.get(q, "").strip()
        ]
        if chunk_ids_all:
            print(f"    R(чанки→sample): считаю [{debug_path.name}]...", flush=True)
            chunk_batch = max(1, args.batch // 4)
            r_c2s_all = bscore(
                [chunks_by_qid[q] for q in chunk_ids_all],
                [sample[q]        for q in chunk_ids_all],
                args.model, chunk_batch, args.device, args.rescale,
            )
            print(f"    R(чанки→sample): готово", flush=True)
            c2s_by_qid = dict(zip(chunk_ids_all, r_c2s_all))

    def chunk_scores_for(ids: list[int]) -> list[float]:
        return [c2s_by_qid[q] for q in ids if q in c2s_by_qid]

    # ── Сводная таблица BERTScore ──────────────────────────────────────────────
    print(f"\n{'─'*W}")
    print(f"  {'Метрика':<42}  mean   med    p25    p75    min    max    n")
    print(f"{'─'*W}")

    rows_table = [
        ("TN  R(наш→smp)", tn,   r_o2s),
        ("TN  R(smp→наш)", tn,   r_s2o),
        ("FP  R(наш→smp)", fp,   r_o2s),
        ("FP  R(smp→наш)", fp,   r_s2o),
        ("FN  R(наш→smp)", fn,   r_o2s),
        ("FN  R(smp→наш)", fn,   r_s2o),
        ("ALL R(наш→smp)", qids, r_o2s),
        ("ALL R(smp→наш)", qids, r_s2o),
    ]
    for label, ids, r in rows_table:
        print(fmt_row(label, scores_for(ids, r), len(ids)))

    if args.debug and c2s_by_qid:
        print(f"{'─'*W}")
        r_c_tn = chunk_scores_for(tn)
        print(fmt_row("TN  R(чанки→smp)  потолок retrieval", r_c_tn, len(tn)))
        r_c_fp = chunk_scores_for(fp)
        if r_c_fp:
            print(fmt_row("FP  R(чанки→smp)  retrieval при отказе", r_c_fp, len(fp)))
        r_c_al = chunk_scores_for([q for q in qids if not is_refusal(sample[q])])
        print(fmt_row("ALL R(чанки→smp)  потолок retrieval", r_c_al,
                      sum(1 for q in qids if not is_refusal(sample[q]))))
    print(f"{'─'*W}")

    # ── Recall-L (основная модель) ─────────────────────────────────────────────
    proxy_bge = print_recall_l_section(
        args.model, qids, r_o2s, ours, sample, args.model,
        tn, tp, fp, fn, W,
    )

    # ── Recall-L (mbert, опционально) ─────────────────────────────────────────
    proxy_mbert: float | None = None
    if args.mbert:
        print(f"\n  Загружаю {_MBERT_MODEL} и считаю BERTScore...", flush=True)
        r_o2s_mb = bscore(
            all_cands_o, all_cands_s, _MBERT_MODEL,
            args.batch, args.device, args.rescale,
        )
        print(f"    готово", flush=True)
        proxy_mbert = print_recall_l_section(
            _MBERT_MODEL, qids, r_o2s_mb, ours, sample, _MBERT_MODEL,
            tn, tp, fp, fn, W,
        )

    # ── Итоговый скаляр ────────────────────────────────────────────────────────
    print(f"\n{'═'*W}")
    print(f"  ИТОГ  Recall-L proxy (sample = псевдо-голд)")
    print(f"{'═'*W}")
    print(f"  {args.model:<50}  {proxy_bge:.6f}")
    if proxy_mbert is not None:
        print(f"  {_MBERT_MODEL:<50}  {proxy_mbert:.6f}")
    if args.rescale:
        print(f"  (rescale_with_baseline=True — не совпадает с формулой конкурса)")

    # ── Калибровка / лидерборд ─────────────────────────────────────────────────
    if args.leaderboard:
        leaderboard_update(args.leaderboard, sub_path.name, proxy_bge, proxy_mbert, W)

    # ── Гистограммы TN ────────────────────────────────────────────────────────
    print(f"\n  Распределение TN R(наш→smp)  (оба отвечают, n={len(tn)}):")
    hist(scores_for(tn, r_o2s))
    print(f"\n  Распределение TN R(smp→наш):")
    hist(scores_for(tn, r_s2o))

    if args.debug and c2s_by_qid:
        r_c_tn2 = chunk_scores_for(tn)
        if r_c_tn2:
            print(f"\n  Распределение TN R(чанки→smp)  (потолок retrieval, n={len(r_c_tn2)}):")
            hist(r_c_tn2)

    # ── Gap analysis ──────────────────────────────────────────────────────────
    if args.debug and c2s_by_qid:
        tn_with_chunks = [q for q in tn if q in c2s_by_qid]
        if tn_with_chunks:
            print(f"\n{'─'*W}")
            print(f"  Gap  retrieval ceiling − наш ответ  (TN с чанками, n={len(tn_with_chunks)})")
            gaps = [c2s_by_qid[q] - r_o2s[idx[q]] for q in tn_with_chunks]
            mean_g  = sum(gaps) / len(gaps)
            pos     = sum(1 for g in gaps if g >  0.02)
            neg     = sum(1 for g in gaps if g < -0.02)
            neutral = len(gaps) - pos - neg
            print(f"    Средний gap (ceiling − генерация): {mean_g:+.4f}")
            print(f"    Retrieval лучше генерации (gap>0.02): {pos:4d}  ({100*pos/len(gaps):.0f}%)")
            print(f"    Генерация добавляет (gap<-0.02):      {neg:4d}  ({100*neg/len(gaps):.0f}%)")
            print(f"    Паритет (|gap|≤0.02):                 {neutral:4d}  ({100*neutral/len(gaps):.0f}%)")

        fp_with_chunks = [q for q in fp if q in c2s_by_qid]
        if fp_with_chunks:
            fp_ceiling = [c2s_by_qid[q] for q in fp_with_chunks]
            mean_fp_c = sum(fp_ceiling) / len(fp_ceiling)
            mean_tn_c = (
                sum(c2s_by_qid[q] for q in tn if q in c2s_by_qid)
                / max(1, sum(1 for q in tn if q in c2s_by_qid))
            )
            print(f"\n  FP с чанками  (мы отказали, smp ответил, n={len(fp_with_chunks)}):")
            print(f"    R(чанки→smp) у FP: mean={mean_fp_c:.4f}  (TN ceiling: {mean_tn_c:.4f})")
            print(f"    Если ceiling низкий — gate сработал верно; высокий — over-refusing")

    # ── Худшие примеры ────────────────────────────────────────────────────────
    if args.worst and tn:
        print(f"\n{'─'*W}")
        print(f"  Худшие {args.worst} по R(наш→smp) в TN:")
        worst_examples(tn, scores_for(tn, r_o2s), ours, sample, questions, args.worst)

    if args.worst and fp:
        print(f"\n{'─'*W}")
        print(f"  Худшие {args.worst} по R(наш→smp) в FP (мы отказываем):")
        worst_examples(fp, scores_for(fp, r_o2s), ours, sample, questions, args.worst)

    if args.worst and fn:
        print(f"\n{'─'*W}")
        print(f"  Худшие {args.worst} по R(smp→наш) в FN (smp отказывает):")
        worst_examples(fn, scores_for(fn, r_s2o), ours, sample, questions, args.worst)

    if args.debug and c2s_by_qid and args.worst:
        r_c_tn3 = chunk_scores_for(tn)
        if r_c_tn3:
            tn_wc = [q for q in tn if q in c2s_by_qid]
            print(f"\n{'─'*W}")
            print(f"  Худшие {args.worst} по R(чанки→smp) в TN:")
            worst_examples(tn_wc, r_c_tn3, chunks_by_qid, sample, questions, args.worst)

    print(f"\n{'═'*W}\n")


if __name__ == "__main__":
    main()
