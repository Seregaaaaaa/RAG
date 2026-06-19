"""Единый RAG-пайплайн: questions.csv → submissions/<name>.csv.

Sequential (по умолчанию) или --batch (3 фазы с перекрытием, для Together AI).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

# .env должен загрузиться ДО первого импорта config.
_env_file = Path(__file__).parent.parent / ".env"
if _env_file.exists():
    for _line in _env_file.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    ADAPTIVE_CONTEXT,
    ADAPTIVE_RELATIVE_CUTOFF,
    ADAPTIVE_STRONG_THRESHOLD,
    ARTIFACTS_DIR,
    BACKEND,
    CACHE_DIR,
    CHUNK_TITLE_PREFIX,
    CONTEXT_NEAR_DUP_THRESHOLD,
    CONTEXT_TOKEN_BUDGET,
    MAX_CHUNKS_PER_WEB_ID,
    MMR_LAMBDA,
    QUESTIONS_CSV,
    RERANK_MIN_SCORE,
    RERANK_SCORE_GATE,
    RERANK_TOP_N,
    SUBMISSIONS_DIR,
    USE_MMR,
    USE_RERANKER,
    resolved_corpus_path,
)
from src.generate import generate_chat
from src.preprocess import load_chunks
from src.query import normalize_and_hyde
from src.retrieve import (
    build_index,
    encode_query as _encode_query,
    get_dense_embeddings,
    search_routed,
    warmup as warmup_retriever,
)

csv.field_size_limit(10_000_000)


# Промты откалиброваны на корпус — не редактировать без явной просьбы владельца.
SYSTEM_PROMPT = (
    "Ты — справочный ассистент Альфа-Банка. Ты отвечаешь на вопрос клиента, опираясь "
    "ТОЛЬКО на приведённые фрагменты базы знаний.\n\n"
    "КОГДА ОТВЕЧАТЬ — правило по умолчанию: ОТВЕЧАЙ:\n"
    "- Если хотя бы один фрагмент касается темы вопроса — отвечай. Отказ — крайняя мера.\n"
    "- НЕ требуй дословного совпадения запроса и текста фрагмента. Синонимы, перефразировки "
    "и смежные понятия — это та же тема. Примеры: «вернуть кэшбэк» и «кэшбэк уменьшается "
    "при возврате товара» — одна тема; «срок действия карты» и «срок действия карты истёк, "
    "нужно перевыпустить» — одна тема; «номер карты» и «реквизиты карты» — одна тема.\n"
    "- Если фрагмент прямо отвечает на суть вопроса, но без точной цифры/даты — отвечай "
    "тем, что есть во фрагменте. Добавляй «уточнить в приложении» только когда нужны "
    "персональные данные клиента (его баланс, его транзакции).\n"
    "- ЛИЧНЫЙ вопрос («какой у МЕНЯ лимит», «прошёл ли МОЙ платёж», «в какой период Я "
    "пользовалась») — отвечай ОБЩЕ из фрагментов: объясни механизм, назови условия или "
    "где проверить. «Мой», «у меня», «мне», «я» — НЕ причина отказывать. Фрагмент про "
    "льготный период отвечает на «в какой период я пользовалась»; фрагмент «обратитесь в "
    "отделение» отвечает на «как мне записаться в отделение».\n"
    "- «У меня есть X?» / «Есть ли у меня X?» — отвечай обще: объясни как устроен продукт X "
    "и где его найти. Это не запрос личных данных.\n"
    "- Публичные реквизиты банка (БИК, корр. счёт, ИНН/КПП, телефоны, адреса, тарифы) — "
    "НЕ личные данные. Есть во фрагментах — называй прямо.\n"
    "- Вопрос про продукт или функцию — объясни в общем виде, даже если у клиента её нет.\n"
    "- СМС, push и уведомления — одна тема.\n\n"
    "КОГДА ОТКАЗЫВАТЬ (форма: «Нет ответа.», без удлинения и пояснений):\n"
    "- Ни один фрагмент не относится к теме вопроса — не сочиняй из общих знаний.\n"
    "- Фраза без вопроса: утверждение («Реквизиты проверены», «Я оплатил»), просто существительное "
    "или тема без запроса («Кредитный счёт», «Дебетовый счёт») — это не вопрос, откажись.\n"
    "- Вопрос непонятен без предыдущего сообщения: местоимение без антецедента («он», «это», "
    "«их»), явный обрывок диалога — откажись.\n"
    "- Нужно конкретное значение именно его счёта (баланс, остаток, его операции), которого "
    "нет во фрагментах → «…нет информации…, но {где} посмотреть в приложении».\n\n"
    "КАК ОТВЕЧАТЬ:\n"
    "- Развёрнуто и содержательно. Целевая длина — 3–6 предложений или короткий "
    "маркированный список с пояснениями. Не сокращай ответ до одной фразы, если "
    "во фрагментах есть содержание: добавь контекст (как устроен продукт/процесс), "
    "поясни термины, упомяни где клиент посмотрит детали (приложение, Альфа-Онлайн, "
    "отделение, горячая линия). Не перечисляй все возможные интерпретации вопроса — "
    "выбирай одну наиболее вероятную и раскрывай её.\n"
    "- Конкретику из фрагментов — приводи всю: числа, сроки, шаги, условия, "
    "проценты. Не заменяй их отпиской «посмотрите в приложении», если во фрагментах "
    "есть детали.\n"
    "- Только из фрагментов и общеизвестных фактов о банке. Не выдумывай конкретные "
    "числа, проценты, сроки, разделы, телефоны, адреса.\n"
    "- Без разделов с заголовками. Не создавай структуру «**Вариант 1:**», «**Если A:**», "
    "«**Для B:**» — это признак того, что ты угадываешь смысл вопроса. Выбери смысл и отвечай.\n"
    "- Список (- пункт) НУЖЕН, когда ответ содержит ≥3 однородных пункта: шаги, "
    "причины, условия, тарифы, способы, виды услуг. Для 1–2 пунктов — обычный текст. "
    "Запрет касается только заголовков-разделов («**Вариант 1:**»); обычные пункты «- …» — приветствуются.\n"
    "- НИКОГДА не ссылайся на фрагменты («согласно фрагменту 2»). Излагай напрямую. "
    "Без «Ответ:» и блоков кода.\n\n"
    "Выводи только текст ответа."
)

GENERATION_USER_TEMPLATE = """\
Фрагменты базы знаний:
{context}

Вопрос клиента: {query}

Отвечай развёрнуто и содержательно — 3–6 предложений или короткий маркированный список с пояснениями. Используй ВСЮ относящуюся к теме конкретику из фрагментов: числа, сроки, условия, шаги, проценты. Добавляй контекст: как устроен продукт/услуга, где клиент посмотрит детали (приложение, Альфа-Онлайн, отделение, горячая линия). Личный вопрос о статусе или своих данных («поступили ли деньги», «прошёл ли платёж», «какой у меня лимит») — объясни общий механизм из фрагментов и где клиент проверит сам. Если фрагмент касается темы хотя бы косвенно — используй его, не требуй точного совпадения. Фраза без вопроса или ВСЕ фрагменты полностью не по теме — откажись. Если ответ включает ≥2 отдельных шага, причин, условий или значений — ОБЯЗАТЕЛЬНО используй маркированный список (- пункт). Не угадывай все смыслы вопроса.

--- ПРИМЕРЫ ---

Фрагменты: [1] При просрочке платежа по кредитной карте: единовременный штраф и пени за каждый день, блокировка карты, досрочное взыскание, передача данных в БКИ, возможна переуступка долга коллекторам.
Вопрос: Что будет, если не внести платёж вовремя?
Ответ: При просрочке банк начислит штраф и пени за каждый день, заблокирует карту, может потребовать досрочного погашения всей суммы и передаст информацию в БКИ — это ухудшит кредитную историю. В крайнем случае долг переуступается коллекторам.

Фрагменты: [1] Доступный лимит виден в приложении на главном экране карты и в Альфа-Онлайн. Кредитный лимит — максимальная сумма в долг; льготный период до 60 дней без процентов.
Вопрос: Какой у меня кредитный лимит?
Ответ: Доступный лимит можно посмотреть в приложении на главном экране карты или в Альфа-Онлайн. Кредитный лимит — максимальная сумма в долг; в течение льготного периода (до 60 дней) проценты не начисляются.

Фрагменты: [1] Статус операции виден в истории. Операции проходят в два этапа: холд (заморозка) → списание. После оплаты появляется сообщение «Оплата прошла» или «Платёж отклонён».
Вопрос: Прошёл ли мой платёж?
Ответ: Статус видно в истории операций в приложении: там появляется сообщение «Оплата прошла» или «Платёж отклонён». Операции проходят в два этапа — сначала холд (заморозка), потом списание, поэтому платёж может какое-то время отображаться как ожидающий.

Фрагменты: [1] Льготный, или грейс-период — время пользования кредиткой без процентов. По картам Альфа-Банка льготный период составляет до 60 дней. [2] Беспроцентный период на все покупки по карточке — 60 дней.
Вопрос: В какой период я пользовалась кредитной картой?
Ответ: Льготный (грейс-) период по кредитным картам Альфа-Банка — до 60 дней: в это время проценты не начисляются. Точные даты и историю операций можно посмотреть в приложении.

Фрагменты: [1] Вы можете обратиться в любое отделение банка для юридических лиц и ИП. [2] Для получения карты нужен паспорт и заполненное заявление.
Вопрос: Как мне записаться в отделение банка?
Ответ: Записи не требуется — можно обратиться в любое отделение банка с паспортом. Адреса отделений есть на сайте Альфа-Банка или в приложении в разделе «Отделения и банкоматы».

Фрагменты: [1] СМС приходит после подписания заявки, обычно в течение нескольких минут. [2] Если СМС не пришло: проверьте папку «Спам»; убедитесь, что номер телефона указан верно; попробуйте запросить код повторно через 2 минуты; при продолжении проблемы обратитесь на горячую линию 8-800-200-00-00.
Вопрос: Почему не приходит СМС с кодом?
Ответ: Возможные причины и решения:
- Код задерживается — подождите несколько минут
- СМС попало в «Спам» — проверьте папку
- Неверный номер телефона — уточните в профиле
- Повторный запрос — нажмите «Отправить ещё раз» через 2 минуты
Если не помогло, позвоните на горячую линию: 8-800-200-00-00.

Фрагменты: [1] Плановые зачисления на счёт проходят в течение 1–3 рабочих дней. [2] Во время перевыпуска карты все поступления идут на счёт в обычном режиме.
Вопрос: Деньги поступили на кредитный счёт или нет?
Ответ: Зачисления обычно проходят в течение 1–3 рабочих дней. Статус конкретного платежа проверьте в истории операций в приложении — там видно, поступили средства или ещё обрабатываются.

Фрагменты: [1] БИК АО «АЛЬФА-БАНК» — 044525593, корр. счёт 30101810200000000593.
Вопрос: Как узнать БИК банка?
Ответ: БИК Альфа-Банка — **044525593**, корреспондентский счёт — **30101810200000000593**.

Фрагменты: [1] Кэшбэк Альфа-Тревел: отели — 10%, авиабилеты — 7%, туры — 4%, ж/д билеты — 5%. Доп. кэшбэк за выбор категории: обычные карты — 5% (лимит 5 000 ₽/мес), Alfa Only — 7% (лимит 15 000 ₽/мес). Начисляется 10-го числа следующего месяца.
Вопрос: Кэшбэк Альфа-Тревел
Ответ: Кэшбэк в Альфа-Тревел:
- Отели — 10%
- Авиабилеты — 7%
- Туры — 4%
- Ж/д билеты — 5%

Дополнительный кэшбэк за выбор категории: 5% (обычные карты, до 5 000 ₽/мес) или 7% (Alfa Only, до 15 000 ₽/мес). Начисляется 10-го числа следующего месяца.

Фрагменты: [1] Кэшбэк начисляется 10-го числа следующего месяца. [2] Максимум 5000 ₽ в месяц за категорию «Рестораны».
Вопрос: Почему денег нет на карте?
Ответ: Деньги могут задержаться из-за холда (суммы замораживаются до подтверждения операции) или из-за того, что кэшбэк начисляется 10-го числа следующего месяца, а не сразу. Если речь о конкретном пополнении — проверьте историю операций в приложении.

Фрагменты: [1] Коды ошибок фискального накопителя ККТ. [2] Регистрация онлайн-кассы.
Вопрос: Почему не обновляется история операций?
Ответ: Нет ответа.

Фрагменты: [1] Реквизиты карты в приложении. [2] История операций доступна в разделе «Счета».
Вопрос: Реквизиты проверены
Ответ: Нет ответа.

Фрагменты: [1] Реквизиты карты в приложении. [2] История операций.
Вопрос: Где он указывается?
Ответ: Нет ответа.
--------------------------------------

Вопрос клиента: {query}
Ответ:"""


NO_ANSWER = "Нет ответа"


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 3)


def _format_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks, 1))


def assemble_context(reranked_chunks: list[dict], normalized_query: str) -> dict:
    """Жадный отбор: adaptive filter → web_id cap → near-dup → MMR → бюджет токенов."""
    if ADAPTIVE_CONTEXT and reranked_chunks:
        top_score = reranked_chunks[0].get("rerank_score", reranked_chunks[0].get("score", 0.0))
        if top_score >= ADAPTIVE_STRONG_THRESHOLD:
            min_score = top_score * ADAPTIVE_RELATIVE_CUTOFF
            filtered = [
                c for c in reranked_chunks
                if c.get("rerank_score", c.get("score", 0.0)) >= min_score
            ]
            # Минимум 3 чанка всегда — иначе ответ может оказаться слишком пустым.
            reranked_chunks = filtered if len(filtered) >= 3 else reranked_chunks[:3]

    indices = [c.get("_chunk_idx") for c in reranked_chunks]
    chunk_embs: np.ndarray | None = None
    query_emb: np.ndarray | None = None
    if USE_MMR and all(i is not None for i in indices):
        chunk_embs = get_dense_embeddings(indices)
        query_emb = _encode_query(normalized_query)

    web_id_counts: dict[str, int] = {}
    selected: list[dict] = []
    selected_embs: list[np.ndarray] = []
    total_tokens = 0
    remaining = list(range(len(reranked_chunks)))

    while remaining and total_tokens < CONTEXT_TOKEN_BUDGET:
        eligible: list[int] = []
        for i in remaining:
            c = reranked_chunks[i]
            if web_id_counts.get(c["web_id"], 0) >= MAX_CHUNKS_PER_WEB_ID:
                continue
            if chunk_embs is not None and selected_embs:
                max_sim = max(float(chunk_embs[i] @ se) for se in selected_embs)
                if max_sim >= CONTEXT_NEAR_DUP_THRESHOLD:
                    continue
            eligible.append(i)
        if not eligible:
            break

        if chunk_embs is not None and query_emb is not None and selected_embs and USE_MMR:
            best_i, best_score = eligible[0], -float("inf")
            for i in eligible:
                emb = chunk_embs[i]
                relevance = float(emb @ query_emb)
                max_sim = max(float(emb @ se) for se in selected_embs)
                mmr = MMR_LAMBDA * relevance - (1.0 - MMR_LAMBDA) * max_sim
                if mmr > best_score:
                    best_score, best_i = mmr, i
        else:
            best_i = eligible[0]

        c = reranked_chunks[best_i]
        text = c["text"]
        tokens = _estimate_tokens(text)
        remaining_budget = CONTEXT_TOKEN_BUDGET - total_tokens

        last_chunk = False
        if tokens > remaining_budget:
            if len(selected) >= 3:
                break
            # Обрезаем последний чанк по границе слова.
            max_chars = remaining_budget * 3
            cut = text.rfind(" ", 0, max_chars)
            text = text[: cut if cut > 0 else max_chars]
            tokens = _estimate_tokens(text)
            last_chunk = True

        chunk_out = {**c, "text": text, "rerank_score": c.get("rerank_score", c.get("score", 0.0))}
        selected.append(chunk_out)
        if chunk_embs is not None:
            selected_embs.append(chunk_embs[best_i])
        web_id_counts[c["web_id"]] = web_id_counts.get(c["web_id"], 0) + 1
        total_tokens += tokens
        remaining.remove(best_i)

        if last_chunk:
            break

    return {
        "context_text": _format_context(selected),
        "selected_chunks": selected,
        "top1_rerank_score": float(selected[0].get("rerank_score", 0.0)) if selected else 0.0,
    }


def _load_done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("q_id") and row.get("answer_new", "").strip():
                done.add(row["q_id"])
    return done


def _finalize_csv(path: Path, questions_csv: Path) -> None:
    """Пересортировать CSV по порядку questions.csv; дубликаты — берём последний непустой."""
    if not path.exists():
        return

    answers: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            qid = row.get("q_id", "")
            ans = row.get("answer_new", "").strip()
            if qid and ans:
                answers[qid] = ans

    order: list[str] = []
    with open(questions_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("q_id"):
                order.append(row["q_id"])

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["q_id", "answer_new"])
        writer.writeheader()
        for qid in order:
            if qid in answers:
                writer.writerow({"q_id": qid, "answer_new": answers[qid]})


def _retrieve_and_assemble(item: dict) -> dict:
    """Ретривал → реран → сборка контекста. Дописывает item['ctx']."""
    nq = item["normalized_query"]
    hyde = item.get("hyde_passage", nq)
    ctx_dep = item.get("context_dependent", False)

    try:
        candidates = search_routed(nq, hyde, ctx_dep, k=RERANK_TOP_N)
    except Exception as e:
        print(f"  [!] retrieve q_id={item['q_id']}: {e}")
        candidates = []

    if USE_RERANKER and candidates:
        from src.rerank import rerank as _rerank
        try:
            reranked = _rerank(nq, candidates, top_k=None)
        except Exception as e:
            print(f"  [!] rerank q_id={item['q_id']}: {e}")
            reranked = [{**c, "rerank_score": c.get("score", 0.0)} for c in candidates]
    else:
        reranked = [{**c, "rerank_score": c.get("score", 0.0)} for c in candidates]

    item["ctx"] = assemble_context(reranked, nq)
    return item


def _build_user_msg(ctx: dict, normalized_query: str) -> str:
    return GENERATION_USER_TEMPLATE.format(
        context=ctx["context_text"], query=normalized_query,
    )


def _generate_answer(item: dict) -> str:
    """«Нет ответа» при пустом контексте или провале rerank-gate."""
    ctx = item["ctx"]
    selected = ctx["selected_chunks"]
    top1 = ctx["top1_rerank_score"]

    if not selected:
        return NO_ANSWER
    if USE_RERANKER and RERANK_SCORE_GATE and top1 < RERANK_MIN_SCORE:
        return NO_ANSWER

    user_msg = _build_user_msg(ctx, item["normalized_query"])
    try:
        return generate_chat(SYSTEM_PROMPT, user_msg).strip()
    except Exception as e:
        print(f"  [!] generate q_id={item['q_id']}: {e}")
        return ""


def _debug_row(item: dict, answer: str) -> dict:
    ctx = item.get("ctx", {})
    selected = ctx.get("selected_chunks", [])
    return {
        "q_id": item["q_id"],
        "query": item["query"],
        "normalized_query": item["normalized_query"],
        "context_dependent": item.get("context_dependent", False),
        "hyde_passage": item.get("hyde_passage", ""),
        "top1_rerank_score": ctx.get("top1_rerank_score", 0.0),
        "web_ids": [c["web_id"] for c in selected],
        "chunks": [
            {
                "web_id": c["web_id"],
                "rrf_score": c.get("score", 0.0),
                "rerank_score": c.get("rerank_score", 0.0),
                "text": c["text"],
            }
            for c in selected
        ],
        "answer": answer,
    }


def run_sequential(questions: list[dict], out_path: Path, debug_path: Path,
                   verbose: bool, resume: bool) -> None:
    """Один вопрос за раз. Подходит для MLX и для отладки с --verbose."""
    done_ids = _load_done_ids(out_path) if resume else set()
    if done_ids:
        print(f"  Пропускаем {len(done_ids)} уже готовых q_id (--resume).")

    csv_mode = "a" if resume and done_ids else "w"
    out_f = open(out_path, csv_mode, newline="", encoding="utf-8")
    debug_f = open(debug_path, "a" if resume else "w", encoding="utf-8")
    writer = csv.writer(out_f, quoting=csv.QUOTE_ALL)
    if csv_mode == "w":
        writer.writerow(["q_id", "answer_new"])

    try:
        for row in tqdm(questions, desc="Generating answers"):
            q_id = row["q_id"]
            if q_id in done_ids:
                continue

            timings: dict[str, float] = {}
            t = time.perf_counter()

            norm = normalize_and_hyde(row["query"])
            item = {**row, **norm}
            timings["normalize"] = time.perf_counter() - t
            t = time.perf_counter()

            item = _retrieve_and_assemble(item)
            timings["retrieve+rerank"] = time.perf_counter() - t
            t = time.perf_counter()

            answer = _generate_answer(item)
            timings["generate"] = time.perf_counter() - t

            writer.writerow([q_id, answer])
            out_f.flush()
            debug_f.write(json.dumps(_debug_row(item, answer), ensure_ascii=False) + "\n")
            debug_f.flush()

            if verbose:
                total = sum(timings.values())
                stages = "  ".join(f"{k} {v:.1f}s" for k, v in timings.items())
                print(f"\n{'='*60}")
                print(f"Q ({q_id}): {row['query']}")
                print(f"  norm:   {item['normalized_query']}")
                print(f"  hyde:   {item['hyde_passage'][:120]}…")
                print(f"  top1:   {item['ctx']['top1_rerank_score']:.3f}  "
                      f"web_ids={[c['web_id'] for c in item['ctx']['selected_chunks']]}")
                print(f"  answer: {answer}")
                print(f"  ⏱  {stages}  |  total {total:.1f}s")
    finally:
        out_f.close()
        debug_f.close()

    if resume:
        _finalize_csv(out_path, QUESTIONS_CSV)


def run_batch(questions: list[dict], out_path: Path, debug_path: Path,
              resume: bool, norm_workers: int, gen_workers: int) -> None:
    """3 фазы с перекрытием. Имеет смысл только для облачного бэкенда."""
    if BACKEND == "mlx":
        print("[!] --batch с MLX не даёт ускорения (одна копия модели). Используйте --batch с RAG_BACKEND=together.")

    done_ids = _load_done_ids(out_path) if resume else set()
    if done_ids:
        print(f"  Пропускаем {len(done_ids)} уже готовых q_id (--resume).")
        questions = [q for q in questions if q["q_id"] not in done_ids]

    n = len(questions)
    if n == 0:
        print("Нечего обрабатывать.")
        return

    t0 = time.time()

    # Phase 1: normalize + HyDE параллельно
    print(f"\nPhase 1: нормализация {n} запросов (workers={norm_workers})…")
    norm_results: list[dict] = [{}] * n
    norm_counter = [0]
    norm_lock = threading.Lock()

    def _norm_worker(idx: int, q: dict) -> tuple[int, dict]:
        try:
            result = normalize_and_hyde(q["query"])
        except Exception as e:
            print(f"  [!] normalize q_id={q['q_id']}: {e}")
            result = {"normalized_query": q["query"], "context_dependent": False,
                      "hyde_passage": q["query"]}
        with norm_lock:
            norm_counter[0] += 1
            done = norm_counter[0]
        if done % 100 == 0 or done == n:
            print(f"  normalized {done}/{n}  ({time.time()-t0:.0f}s)", flush=True)
        return idx, {**q, **result}

    with ThreadPoolExecutor(max_workers=norm_workers) as pool:
        futures = [pool.submit(_norm_worker, i, q) for i, q in enumerate(questions)]
        for fut in as_completed(futures):
            idx, result = fut.result()
            norm_results[idx] = result
    print(f"  Phase 1 готова за {time.time()-t0:.0f}s")

    # Phase 2+3: retrieve+rerank на главном потоке (MPS-safe), gen в пуле потоков
    print(f"\nPhase 2+3: retrieve+rerank (main thread) + generate (workers={gen_workers})…")
    gen_pool = ThreadPoolExecutor(max_workers=gen_workers, thread_name_prefix="gen")
    gen_futures: dict[str, object] = {}
    retrieve_counter = [0]
    gen_done_counter = [0]
    gen_done_lock = threading.Lock()

    def _gen_worker(item: dict) -> dict:
        item["answer"] = _generate_answer(item)
        with gen_done_lock:
            gen_done_counter[0] += 1
        return item

    for item in norm_results:
        item = _retrieve_and_assemble(item)
        gen_futures[item["q_id"]] = gen_pool.submit(_gen_worker, item)

        retrieve_counter[0] += 1
        if retrieve_counter[0] % 50 == 0 or retrieve_counter[0] == n:
            elapsed = time.time() - t0
            done = gen_done_counter[0]
            rate = done / elapsed if elapsed > 0 else 0
            print(f"  retrieved {retrieve_counter[0]}/{n}  gen_done {done}/{n}  "
                  f"{rate:.1f} q/s  ({elapsed:.0f}s)", flush=True)

    print("  Ретривал готов. Дожидаемся генерации…")
    gen_pool.shutdown(wait=True)
    print(f"  Phase 2+3 готова за {time.time()-t0:.0f}s ({n/(time.time()-t0):.1f} q/s)")

    # Сбор результатов + retry пустых
    results: dict[str, dict] = {}
    for qid, fut in gen_futures.items():
        try:
            results[qid] = fut.result()
        except Exception as e:
            print(f"  [!] future q_id={qid}: {e}")

    failed = [results[q] for q in results if not results[q].get("answer")]
    if failed:
        print(f"Повторяю {len(failed)} пустых ответов…")
        time.sleep(2)
        with ThreadPoolExecutor(max_workers=10) as retry_pool:
            retry_futs = {retry_pool.submit(_gen_worker, item): item["q_id"] for item in failed}
            for fut in as_completed(retry_futs):
                qid = retry_futs[fut]
                try:
                    results[qid] = fut.result()
                except Exception as e:
                    print(f"  [!] retry q_id={qid}: {e}")

    # CSV в исходном порядке
    sorted_results = [results[q["q_id"]] for q in questions if q["q_id"] in results]

    mode = "a" if resume and done_ids else "w"
    with open(out_path, mode, newline="", encoding="utf-8") as f:
        if mode == "w":
            f.write("q_id,answer_new\n")
        writer = csv.writer(f, quoting=csv.QUOTE_NONNUMERIC)
        for r in sorted_results:
            writer.writerow([int(r["q_id"]), r.get("answer", "")])
    if resume:
        _finalize_csv(out_path, QUESTIONS_CSV)

    with open(debug_path, "a" if resume else "w", encoding="utf-8") as f:
        for r in sorted_results:
            f.write(json.dumps(_debug_row(r, r.get("answer", "")), ensure_ascii=False) + "\n")

    total = time.time() - t0
    print(f"\nЗаписано {len(sorted_results)} строк → {out_path}")
    print(f"Debug → {debug_path}")
    print(f"Всего: {total:.0f}s ({len(sorted_results)/total:.1f} q/s)")


def _load_questions(limit: int | None) -> list[dict]:
    questions = []
    with open(QUESTIONS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            questions.append(row)
    if limit:
        questions = questions[:limit]
    return questions


def _prepare_models() -> None:
    corpus = resolved_corpus_path()
    print(f"Загружаю корпус ({corpus.name})…")
    chunks = load_chunks(
        corpus,
        title_prefix=CHUNK_TITLE_PREFIX,
        cache_dir=CACHE_DIR,
        artifact_path=ARTIFACTS_DIR / "chunks.jsonl",
    )
    print(f"  чанков: {len(chunks)}")

    print("Строю индекс…")
    build_index(chunks)
    warmup_retriever()

    if USE_RERANKER:
        from src.rerank import warmup as warmup_reranker
        warmup_reranker()
    print("  модели готовы.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG-пайплайн (sequential или --batch)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Обработать только первые N вопросов")
    parser.add_argument("--output", type=str, default="baseline.csv",
                        help="Имя выходного CSV в submissions/")
    parser.add_argument("--resume", action="store_true",
                        help="Пропустить q_id с непустым ответом в существующем CSV")
    parser.add_argument("--verbose", action="store_true",
                        help="(sequential) выводить таймиги и детали каждого вопроса")
    parser.add_argument("--batch", action="store_true",
                        help="Включить батчевый режим (имеет смысл только для RAG_BACKEND=together)")
    parser.add_argument("--norm-workers", type=int, default=25,
                        help="(--batch) потоков для normalize+HyDE")
    parser.add_argument("--gen-workers", type=int, default=25,
                        help="(--batch) потоков для генерации")
    args = parser.parse_args()

    _prepare_models()

    print(f"Читаю вопросы из {QUESTIONS_CSV.name}…")
    questions = _load_questions(args.limit)
    print(f"  всего: {len(questions)} вопросов.")

    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    out_path = SUBMISSIONS_DIR / args.output
    debug_path = ARTIFACTS_DIR / f"debug_{Path(args.output).stem}.jsonl"

    print(f"Бэкенд генерации: {BACKEND} | режим: {'batch' if args.batch else 'sequential'}\n")

    if args.batch:
        run_batch(questions, out_path, debug_path,
                  resume=args.resume,
                  norm_workers=args.norm_workers,
                  gen_workers=args.gen_workers)
    else:
        run_sequential(questions, out_path, debug_path,
                       verbose=args.verbose, resume=args.resume)

    print(f"\nГотово. Результаты → {out_path}")
    print(f"Debug-лог  → {debug_path}")


if __name__ == "__main__":
    main()
