import os
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.generation import llm_client


def test_configure_langfuse_sets_callback_and_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        langfuse_public_key="public-key",
        langfuse_secret_key="secret-key",
        langfuse_host="https://cloud.langfuse.com",
    )
    monkeypatch.setattr(llm_client.litellm, "callbacks", [])
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_OTEL_HOST", raising=False)

    llm_client.configure_langfuse(settings)

    assert "langfuse_otel" in llm_client.litellm.callbacks
    assert "LANGFUSE_PUBLIC_KEY" in os.environ
    assert "LANGFUSE_SECRET_KEY" in os.environ
    assert os.environ["LANGFUSE_OTEL_HOST"] == "https://cloud.langfuse.com"


def test_call_llm_returns_text(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        gemini_api_key="gemini-key",
        langfuse_public_key="public-key",
        langfuse_secret_key="secret-key",
    )
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="tracing works"))]
    )
    monkeypatch.setattr(llm_client, "get_settings", lambda: settings)
    monkeypatch.setattr(llm_client.litellm, "callbacks", [])
    monkeypatch.setattr(llm_client.litellm, "completion", lambda **_: response)

    assert llm_client.call_llm("Reply with exactly: tracing works") == "tracing works"


def test_call_llm_rejects_empty_prompt() -> None:
    with pytest.raises(ValueError, match="Prompt must not be empty"):
        llm_client.call_llm("   ")


def test_call_llm_hides_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_client, "get_settings", lambda: Settings(gemini_api_key="test"))
    monkeypatch.setattr(llm_client, "configure_langfuse", lambda _: None)

    def fail(**_: object) -> None:
        raise RuntimeError("Request URL contains a credential")

    monkeypatch.setattr(llm_client.litellm, "completion", fail)
    with pytest.raises(llm_client.LLMRequestError, match="^Model request failed$") as error:
        llm_client.call_llm("Sample question")
    assert error.value.__suppress_context__
