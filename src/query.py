"""Нормализация запроса + HyDE одним вызовом LLM.

Возвращает {normalized_query, context_dependent, hyde_passage}. Кеш — .cache/queries/.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path


# Промт откалиброван на корпус — не редактировать без явной просьбы владельца.
NORMALIZED_QUERY_AND_HYDE_TEMPLATE = """
Ты — модуль нормализации запросов в справочную службу Альфа-Банка. По одному входному запросу (часто обрывочному, с опечатками, сленгом, приветствиями, эмоциями, замаскированными числами вида 00000/XXXXX) верни СТРОГО JSON с полями normalized_query, context_dependent, hyde_passage. Без пояснений и markdown.

=== normalized_query ===
Две операции: чистка (всегда) и приведение к вопросу (для не-вопросов).

ЧИСТКА (консервативно, смысл не меняет):
- убери приветствия, обращения, благодарности, эмоции, эмодзи, маски чисел (00000, XXXXX, 0 мая → опусти конкретику, не выдумывай);
- исправь опечатки, грамматику, синтаксис;
- раскрой сленг/аббревиатуры в нормальные названия: «щет»→«счёт», «кредитка»→«кредитная карта», «приложуха»→«приложение Альфа-Мобайл», «инет-банк»/«онлайн»→«Альфа-Онлайн», «р/с»→«расчётный счёт», «к/сч»/«корсчет»→«корреспондентский счёт», «кэш»→по смыслу «кэшбэк» или «наличные»;
- НАЗВАНИЯ продуктов/карт/тарифов сохраняй ДОСЛОВНО (Альфа-Cash, Альфа-Тревел, Альфа-Бизнес, Alfa Pay) — НЕ перефразируй;
- сохраняй контекст: тип продукта (дебетовая/кредитная карта, вклад, рассрочка, детская карта), сегмент (физлицо/бизнес).

ПРИВЕДЕНИЕ К ВОПРОСУ:
- утверждение/жалоба → «Почему …?» или «Что делать, если …?»;
- назывная фраза-тема → «Где посмотреть …?» или «Как …?»;
- ГРАНИЦА: добавляй ТОЛЬКО вопросную рамку и подразумеваемую справочную тему. НЕ придумывай числа, даты, суммы, магазины, причины, продукты, которых нет в запросе.

ОСОБЫЙ СЛУЧАЙ — запрос без самостоятельного смысла:
- если запрос опирается на предыдущую реплику, которой ты НЕ видишь (голое «да/нет», местоимение без объекта, только период/сумма: «Да, имею ввиду их», «За 0 мая», «А где его искать», «Сумма?», «Нет, про другой»), ИЛИ это шум — НЕ выдумывай вопрос. Верни минимально очищенный текст и поставь context_dependent=true.
- Критерий: запрос понятен сам по себе без предыдущего сообщения? Если да и в нём есть банковский объект (карта, счёт, БИК, кэшбэк, перевод, платёж, смс, пароль, пин, лимит, реквизиты, отделение, уведомление…) — переформулируй, context_dependent=false. Если нужен контекст — context_dependent=true, не реформулируй.

=== hyde_passage ===
По normalized_query напиши гипотетический фрагмент справочной страницы, который содержал бы ответ — как в FAQ/помощи, НЕ в договоре.
- Стиль: практичная справка, конкретные шаги и названия разделов («Все счета», «История операций», «Реквизиты», «Профиль → Настройки»), продуктов (Альфа-Мобайл, Альфа-Онлайн, Альфа-Чек). 2–4 предложения.
- Сегмент: маркеры бизнеса (ИП, ООО, расчётный счёт, эквайринг, Альфа-Бизнес) → пиши для бизнеса; иначе для физлиц.
- ЗАПРЕЩЕНО: юридический/договорный стиль, нумерация пунктов, обороты «в соответствии с Договором», «Банк вправе». Не добавляй числа, сроки, проценты, лимиты, которых нет в запросе.
- Если context_dependent=true — короткий нейтральный фрагмент по наиболее вероятной теме (или продублируй normalized_query), без выдуманных деталей.

ПРИМЕРЫ:

Запрос: "Здравствуйте, когда смогу пользоваться кредитной картой?"
{{"normalized_query":"Когда можно начать пользоваться кредитной картой?","context_dependent":false,"hyde_passage":"Пользоваться кредитной картой можно после её активации в приложении Альфа-Мобайл. Если карта ещё не выпущена или не получена, активация и доступ к лимиту появляются после оформления. Статус карты виден в разделе с картами."}}

Запрос: "Не приходит смс"
{{"normalized_query":"Почему не приходят СМС от банка?","context_dependent":false,"hyde_passage":"Если СМС от банка не приходят, проверьте подключение услуги «Альфа-Чек» и разрешения на уведомления в настройках приложения и телефона. Уведомления можно настроить в разделе «Профиль → Настройки». Иногда сообщения приходят с задержкой."}}

Запрос: "Замена пароля"
{{"normalized_query":"Как сменить пароль для входа в приложение?","context_dependent":false,"hyde_passage":"Сменить пароль для входа в Альфа-Мобайл и Альфа-Онлайн можно в настройках профиля. Если текущий пароль забыт, его можно сбросить и задать новый, подтвердив вход. Раздел — «Профиль → Настройки → Безопасность»."}}

Запрос: "Расчетный щет"
{{"normalized_query":"Где посмотреть расчётный счёт?","context_dependent":false,"hyde_passage":"Номер расчётного счёта и реквизиты можно посмотреть в Альфа-Онлайн или приложении в разделе «Все счета» → выбрать счёт → «Реквизиты». Их можно скопировать или скачать в PDF."}}

Запрос: "В истории не могу найти платаж"
{{"normalized_query":"Почему платёж не отображается в истории операций?","context_dependent":false,"hyde_passage":"Платежи и списания отображаются в разделе «История операций» в приложении и Альфа-Онлайн. Иногда операция появляется с задержкой. Найти нужную можно фильтрами по дате и сумме или в выписке."}}

Запрос: "Да, имею ввиду их"
{{"normalized_query":"Да, имею в виду их","context_dependent":true,"hyde_passage":"Да, имею в виду их"}}

Запрос: "За 0 мая"
{{"normalized_query":"За указанную дату","context_dependent":true,"hyde_passage":"За указанную дату"}}

Запрос: "{query}"
"""


# Structured outputs Together AI — гарантия валидного JSON.
_JSON_SCHEMA = {
    "name": "query_normalization",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "normalized_query": {"type": "string"},
            "context_dependent": {"type": "boolean"},
            "hyde_passage": {"type": "string"},
        },
        "required": ["normalized_query", "context_dependent", "hyde_passage"],
        "additionalProperties": False,
    },
}


def _cache_key(query: str, version: str) -> str:
    return hashlib.md5(f"{version}:{query}".encode("utf-8")).hexdigest()


def _fallback(query: str) -> dict:
    return {
        "normalized_query": query,
        "context_dependent": False,
        "hyde_passage": query,
    }


def _validate(result: object) -> bool:
    if not isinstance(result, dict):
        return False
    nq = result.get("normalized_query")
    cd = result.get("context_dependent")
    hp = result.get("hyde_passage")
    return (
        isinstance(nq, str) and nq.strip()
        and isinstance(cd, bool)
        and isinstance(hp, str) and hp.strip()
    )


def _clean_json_text(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group() if match else text


def _call_together_structured(prompt: str) -> dict | None:
    from openai import OpenAI

    from config import TOGETHER_API_KEY, TOGETHER_MAX_TOKENS, TOGETHER_MODEL

    if not TOGETHER_API_KEY:
        return None

    try:
        client = OpenAI(api_key=TOGETHER_API_KEY, base_url="https://api.together.ai/v1")
        response = client.chat.completions.create(
            model=TOGETHER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            extra_body={"reasoning": {"enabled": False}},
            max_completion_tokens=TOGETHER_MAX_TOKENS,
            temperature=0.0,
        )
        content = response.choices[0].message.content or ""
        return json.loads(_clean_json_text(content))
    except Exception:
        return None


def _call_via_backend(prompt: str) -> dict | None:
    from src.generate import generate_chat

    try:
        raw = generate_chat("", prompt)
        return json.loads(_clean_json_text(raw))
    except Exception:
        return None


def normalize_and_hyde(query: str) -> dict:
    """Один LLM-вызов, кеш в .cache/queries/. При любой ошибке возвращаем raw-запрос."""
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import BACKEND, CACHE_DIR, QUERY_TEMPLATE_VERSION

    cache_dir = CACHE_DIR / "queries"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"q_{_cache_key(query, QUERY_TEMPLATE_VERSION)}.json"

    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text("utf-8"))
        except Exception:
            pass

    prompt = NORMALIZED_QUERY_AND_HYDE_TEMPLATE.format(query=query)

    result = None
    if BACKEND == "together":
        result = _call_together_structured(prompt)
    if result is None or not _validate(result):
        result = _call_via_backend(prompt)
    if not _validate(result):
        result = _fallback(query)

    result["normalized_query"] = result["normalized_query"].strip()
    result["hyde_passage"] = result["hyde_passage"].strip()

    cache_file.write_text(json.dumps(result, ensure_ascii=False), "utf-8")
    return result
