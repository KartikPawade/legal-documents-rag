"""Unified chat-model factory.

Call sites ask for a chat model *by role* (``planner``, ``worker``,
``verifier``, ``guardrail``); this module picks the provider (Anthropic or
OpenAI) from config and returns a LangChain ``BaseChatModel``. Switching
providers is a config edit — SPEC §9.

All returned models are configured with:
- temperature from ``LLMSettings.temperature`` (default 0.0, deterministic),
- per-role max_tokens,
- API key from the correct env var.

``with_structured_output`` works on both providers, so downstream code calls
``model.with_structured_output(MyPydanticModel).ainvoke(prompt)`` without
knowing which provider is behind it.
"""

from __future__ import annotations

import logging
from typing import Literal

from legal_rag.config import Settings, get_settings

log = logging.getLogger(__name__)

Role = Literal["planner", "worker", "verifier", "guardrail"]


def get_chat_model(role: Role, *, settings: Settings | None = None):
    """Return a LangChain chat model configured for the given role.

    Raises ``RuntimeError`` if the required API key is missing — callers that
    want offline-safe fallbacks should guard with ``has_llm_credentials()``.
    """
    s = settings or get_settings()
    provider = s.llm.provider.lower()
    model_name = _resolve_model_name(role, s)
    max_tokens = _resolve_max_tokens(role, s)

    if provider == "anthropic":
        if s.anthropic_api_key is None:
            raise RuntimeError("anthropic_api_key_missing")
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model_name,
            temperature=s.llm.temperature,
            max_tokens=max_tokens,
            api_key=s.anthropic_api_key.get_secret_value(),
        )

    if provider == "openai":
        if s.openai_api_key is None:
            raise RuntimeError("openai_api_key_missing")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            temperature=s.llm.temperature,
            max_tokens=max_tokens,
            api_key=s.openai_api_key.get_secret_value(),
            # OpenAI SDK returns JSON faithfully with this mode for structured output.
            model_kwargs={},
        )

    raise ValueError(f"Unknown LLM provider: {provider!r}")


def has_llm_credentials(settings: Settings | None = None) -> bool:
    s = settings or get_settings()
    provider = s.llm.provider.lower()
    if provider == "anthropic":
        return s.anthropic_api_key is not None
    if provider == "openai":
        return s.openai_api_key is not None
    return False


def _resolve_model_name(role: Role, s: Settings) -> str:
    if role == "planner":
        return s.llm.planner_model
    if role == "worker":
        return s.llm.worker_model
    if role == "verifier":
        return s.llm.verifier_model
    return s.llm.guardrail_model


def _resolve_max_tokens(role: Role, s: Settings) -> int:
    if role == "planner":
        return s.llm.planner_max_tokens
    if role == "verifier":
        return s.llm.verifier_max_tokens
    # workers + guardrail share worker_max_tokens
    return s.llm.worker_max_tokens
