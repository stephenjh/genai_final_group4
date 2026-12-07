"""Thin wrapper over any OpenAI-compatible chat endpoint (Ollama, Groq, vLLM, ...)."""

from __future__ import annotations

from typing import Callable, Protocol

from mmrag import config

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}


class LLM(Protocol):
    def chat(self, messages: list[Message], max_tokens: int | None = None) -> str: ...


class OpenAICompatibleLLM:
    def __init__(
        self,
        base_url: str = config.LLM_BASE_URL,
        model: str = config.LLM_MODEL,
        api_key: str = config.LLM_API_KEY,
        temperature: float = config.LLM_TEMPERATURE,
        max_tokens: int = config.LLM_MAX_TOKENS,
    ):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens

    def chat(self, messages: list[Message], max_tokens: int | None = None) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=max_tokens or self.max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()


class DryRunLLM:
    """Records prompts instead of calling a model, so prompts can be inspected without a backend."""

    def __init__(self, reply: Callable[[list[Message]], str] | None = None):
        self.calls: list[list[Message]] = []
        self.reply = reply or (lambda messages: "[dry run: no LLM called]")

    def chat(self, messages: list[Message], max_tokens: int | None = None) -> str:
        self.calls.append(messages)
        return self.reply(messages)
