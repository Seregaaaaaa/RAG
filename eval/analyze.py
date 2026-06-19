"""
Анализ submission CSV в сравнении с sample_submission.

⚠️  ПРЕДПОЛОЖЕНИЕ: sample_submission рассматривается как «эталонный ответ».
    Все метрики (длина, доля списков, отказы — FP/FN/TP/TN, Jaccard, Agreement)
    вычисляются относительно sample. Это локальный прокси LB-метрики
    соревнования, не сама метрика.

Использование:
    python eval/analyze.py submissions/my_run.csv
    python eval/analyze.py submissions/my_run.csv --sample data/sample_submission.csv
    python eval/analyze.py submissions/my_run.csv --examples 5
"""

import argparse
import csv
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).parent.parent
DEFAULT_SAMPLE = ROOT / "data" / "sample_submission.csv"
QUESTIONS_CSV = ROOT / "data" / "questions.csv"

REFUSAL_RE = re.compile(
    r"(нет\s+(ответа|информации)|в\s+предоставленной\s+баз)",
    re.IGNORECASE,
)
LIST_RE = re.compile(r"^\s*[-•*]\s+\S", re.MULTILINE)


def is_refusal(text: str) -> bool:
    t = text.strip().rstrip(".")
    if t in ("Нет ответа", "Нет ответа."):
        return True
    return bool(REFUSAL_RE.search(text))


def has_list(text: str) -> bool:
    return bool(LIST_RE.search(text))


def count_list_items(text: str) -> int:
    return len(LIST_RE.findall(text))


def load_csv(path: Path) -> dict[int, str]:
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[int(row["q_id"])] = row["answer_new"].strip()
    return rows


def load_questions(path: Path) -> dict[int, str]:
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[int(row["q_id"])] = row["query"].strip()
    return rows


def wrap(text: str, width: int = 100, indent: str = "    ") -> str:
    lines = text.splitlines()
    out = []
    for line in lines:
        if len(line) <= width:
            out.append(indent + line)
        else:
            out.append(
                textwrap.fill(
                    line, width=width, initial_indent=indent, subsequent_indent=indent
                )
            )
    return "\n".join(out)


def print_section(title: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


def show_examples(
    label: str, qids: list[int], ours: dict, sample: dict, questions: dict, n: int
) -> None:
    if not qids:
        print("  (нет примеров)")
        return
    for qid in sorted(qids)[:n]:
        q = questions.get(qid, "?")
        our_ans = ours.get(qid, "—")
        smp_ans = sample.get(qid, "—")
        print(f"\n  q_id={qid}  «{q}»")
        print(f"  [наш]  {wrap(our_ans[:300]).lstrip()}")
        print(f"  [smp]  {wrap(smp_ans[:300]).lstrip()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("submission", help="Path to submission CSV")
    parser.add_argument(
        "--sample", default=str(DEFAULT_SAMPLE), help="Path to sample submission CSV"
    )
    parser.add_argument(
        "--examples", type=int, default=5, help="Examples to show per category"
    )
    args = parser.parse_args()

    sub_path = Path(args.submission)
    if not sub_path.exists():
        sys.exit(f"File not found: {sub_path}")

    sample_path = Path(args.sample)
    if not sample_path.exists():
        sys.exit(f"Sample not found: {sample_path}")

    ours = load_csv(sub_path)
    sample = load_csv(sample_path)
    questions = load_questions(QUESTIONS_CSV) if QUESTIONS_CSV.exists() else {}

    # Restrict to q_ids present in our submission
    qids = sorted(ours.keys())
    n = len(qids)
    sample_sub = {q: sample[q] for q in qids if q in sample}

    print(f"\n{'═' * 60}")
    print(f"  Анализ: {sub_path.name}")
    print(f"  Вопросов: {n}  (q_id {min(qids)}–{max(qids)})")
    print(f"{'═' * 60}")

    # ── 1. Длина ответов ─────────────────────────────────────────
    print_section("1. Длина ответов (символы)")

    our_lens = [len(ours[q]) for q in qids]
    smp_lens = [len(sample_sub[q]) for q in qids if q in sample_sub]

    def length_stats(lens: list[int], label: str):
        if not lens:
            print(f"  {label}: нет данных")
            return
        lens_s = sorted(lens)
        print(f"  {label}:")
        print(
            f"    mean={sum(lens)/len(lens):.0f}  "
            f"median={lens_s[len(lens_s)//2]}  "
            f"min={min(lens)}  max={max(lens)}"
        )
        buckets = [(0, 50), (50, 150), (150, 300), (300, 500), (500, 700), (700, 9999)]
        for lo, hi in buckets:
            cnt = sum(1 for l in lens if lo <= l < hi)
            bar = "█" * (cnt * 30 // len(lens))
            label2 = f"{lo}–{hi-1}" if hi < 9999 else f"{lo}+"
            print(f"    {label2:>8}  {cnt:4d} ({100*cnt/len(lens):4.1f}%)  {bar}")

    length_stats(our_lens, "Наши")
    length_stats(smp_lens, "Sample")

    # ── 2. Списки ─────────────────────────────────────────────────
    print_section("2. Списки / маркированные пункты")

    our_list = [q for q in qids if has_list(ours[q])]
    smp_list = [q for q in qids if q in sample_sub and has_list(sample_sub[q])]
    our_items = [count_list_items(ours[q]) for q in qids if has_list(ours[q])]
    smp_items = [
        count_list_items(sample_sub[q])
        for q in qids
        if q in sample_sub and has_list(sample_sub[q])
    ]

    print(f"  Наши:   {len(our_list)}/{n} ({100*len(our_list)/n:.1f}%) содержат список")
    if our_items:
        print(
            f"          среднее пунктов в списке: {sum(our_items)/len(our_items):.1f}"
        )
    print(f"  Sample: {len(smp_list)}/{n} ({100*len(smp_list)/n:.1f}%) содержат список")
    if smp_items:
        print(
            f"          среднее пунктов в списке: {sum(smp_items)/len(smp_items):.1f}"
        )

    # ── 3. Отказы ─────────────────────────────────────────────────
    print_section("3. Отказы («Нет ответа» / «нет информации»)")

    our_ref = {q for q in qids if is_refusal(ours[q])}
    smp_ref = {q for q in qids if q in sample_sub and is_refusal(sample_sub[q])}

    tp = our_ref & smp_ref  # оба отказывают
    fp = our_ref - smp_ref  # мы отказываем, sample отвечает
    fn = smp_ref - our_ref  # мы отвечаем, sample отказывает
    tn = set(qids) - our_ref - smp_ref  # оба отвечают

    jaccard = len(tp) / (len(tp) + len(fp) + len(fn)) if (tp | fp | fn) else 0.0
    agreement = (len(tp) + len(tn)) / n if n else 0.0

    print(f"  Наши отказы:    {len(our_ref):4d} / {n} ({100*len(our_ref)/n:.1f}%)")
    print(f"  Sample отказы:  {len(smp_ref):4d} / {n} ({100*len(smp_ref)/n:.1f}%)")
    print()
    print(f"  TP (оба отказывают):          {len(tp):4d}")
    print(f"  FP (мы отказываем, smp даёт): {len(fp):4d}  ← лишние отказы")
    print(f"  FN (мы даём, smp отказывает): {len(fn):4d}  ← лишние ответы")
    print(f"  TN (оба отвечают):            {len(tn):4d}")
    print()
    print(f"  Jaccard отказов:  {jaccard:.3f}")
    print(f"  Agreement:        {agreement:.3f}")

    # ── 4. Примеры ────────────────────────────────────────────────
    if args.examples > 0:
        print_section(
            f"4. Примеры FP — мы отказываем, sample отвечает (топ {args.examples})"
        )
        show_examples("FP", sorted(fp), ours, sample_sub, questions, args.examples)

        print_section(
            f"5. Примеры FN — мы отвечаем, sample отказывает (топ {args.examples})"
        )
        show_examples("FN", sorted(fn), ours, sample_sub, questions, args.examples)

        print_section(f"6. Примеры TP — оба отказывают (топ {args.examples})")
        show_examples("TP", sorted(tp), ours, sample_sub, questions, args.examples)

    print(f"\n{'═' * 60}\n")


if __name__ == "__main__":
    main()
