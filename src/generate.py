"""Генерация ответа LLM. Бэкенды: mlx или together."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    BACKEND,
    MAX_ANSWER_CHARS,
    MLX_MAX_TOKENS,
    MLX_MODEL,
    TOGETHER_API_KEY,
    TOGETHER_MAX_TOKENS,
    TOGETHER_MODEL,
    TOGETHER_TEMPERATURE,
)


def _clean(text: str, max_chars: int) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    match = re.search(r"[.!?][^.!?]*$", truncated)
    if match:
        return truncated[: match.start() + 1]
    return truncated.rstrip()


class _TogetherBackend:
    def __init__(self) -> None:
        if not TOGETHER_API_KEY:
            raise RuntimeError(
                "TOGETHER_API_KEY не задан. Добавьте ключ в .env или переключитесь на RAG_BACKEND=mlx."
            )
        from openai import OpenAI

        self._client = OpenAI(
            api_key=TOGETHER_API_KEY,
            base_url="https://api.together.ai/v1",
        )

    def generate_chat(self, system: str, user: str) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        response = self._client.chat.completions.create(
            model=TOGETHER_MODEL,
            messages=messages,
            extra_body={"reasoning": {"enabled": False}},
            max_completion_tokens=TOGETHER_MAX_TOKENS,
            temperature=TOGETHER_TEMPERATURE,
        )
        content = response.choices[0].message.content or ""
        return _clean(content, MAX_ANSWER_CHARS)


class _MLXBackend:
    def __init__(self) -> None:
        print(f"[MLX] Загружаю модель {MLX_MODEL} …")
        from mlx_lm import generate as _gen
        from mlx_lm import load

        self._gen = _gen
        self.model, self.tokenizer = load(MLX_MODEL)
        print("[MLX] Модель загружена.")

    def generate_chat(self, system: str, user: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            # Qwen 3.5: enable_thinking=False обязателен, иначе модель льёт CoT
            # вместо ответа. На старых токенайзерах kwarg отсутствует.
            try:
                formatted = self.tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=False,
                    enable_thinking=False,
                )
            except TypeError:
                formatted = self.tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False,
                )
        else:
            formatted = f"{system}\n\n{user}"

        response = self._gen(
            self.model,
            self.tokenizer,
            prompt=formatted,
            max_tokens=MLX_MAX_TOKENS,
            verbose=False,
        )
        return _clean(response, MAX_ANSWER_CHARS)


_backend: _MLXBackend | _TogetherBackend | None = None


def _get_backend() -> _MLXBackend | _TogetherBackend:
    global _backend
    if _backend is None:
        if BACKEND == "mlx":
            _backend = _MLXBackend()
        elif BACKEND == "together":
            _backend = _TogetherBackend()
        else:
            raise ValueError(
                f"Неподдерживаемый BACKEND={BACKEND!r}. Допустимо: 'mlx' или 'together'."
            )
    return _backend


def generate_chat(system: str, user: str) -> str:
    return _get_backend().generate_chat(system, user)
