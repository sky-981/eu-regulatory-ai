import os
from typing import Any

import litellm

from app.core.config import Settings, get_settings


class LLMConfigurationError(RuntimeError):
    pass


class LLMRequestError(RuntimeError):
    pass


def configure_langfuse(settings: Settings) -> None:
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        raise LLMConfigurationError("Langfuse keys are not configured")

    os.environ["LANGFUSE_PUBLIC_KEY"] = settings.langfuse_public_key
    os.environ["LANGFUSE_SECRET_KEY"] = settings.langfuse_secret_key
    os.environ["LANGFUSE_OTEL_HOST"] = settings.langfuse_host

    if "langfuse_otel" not in litellm.callbacks:
        litellm.callbacks.append("langfuse_otel")


def call_llm(prompt: str) -> str:
    if not prompt.strip():
        raise ValueError("Prompt must not be empty")

    settings = get_settings()
    if not settings.gemini_api_key:
        raise LLMConfigurationError("Gemini API key is not configured")

    configure_langfuse(settings)
    try:
        response: Any = litellm.completion(
            model=settings.llm_model,
            messages=[{"role": "user", "content": prompt}],
            api_key=settings.gemini_api_key,
            timeout=settings.llm_timeout_seconds,
        )
    except Exception:
        # Provider tracebacks can contain the API key in the request URL.
        raise LLMRequestError("Model request failed") from None
    content = response.choices[0].message.content
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("LLM returned an empty response")

    return content
