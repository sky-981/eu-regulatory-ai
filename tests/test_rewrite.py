import json
from unittest.mock import Mock

import pytest

from app.generation.llm_client import LLMRequestError
from app.retrieval.rewrite import rewrite_question


def test_rewriter_skips_standalone_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Mock()
    monkeypatch.setattr("app.retrieval.rewrite.call_llm", model)
    question = "What does Article 17 require?"
    assert rewrite_question(question, ["What does Article 16 require?"]) == question
    assert rewrite_question("And penalties?", []) == "And penalties?"
    model.assert_not_called()


def test_rewriter_uses_latest_three_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Mock(return_value='{"question":"What are the penalties under Article 17?"}')
    monkeypatch.setattr("app.retrieval.rewrite.call_llm", model)
    history = ["Old question", "Another topic", "What is due?", "What does Article 17 require?"]
    assert rewrite_question("And penalties?", history) == "What are the penalties under Article 17?"
    assert (
        json.loads(model.call_args.args[0].split("\n", 1)[1])["previous_questions"] == history[1:]
    )


def test_rewriter_falls_back_on_invalid_output_or_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Mock(side_effect=["not json", LLMRequestError("Model request failed")])
    monkeypatch.setattr("app.retrieval.rewrite.call_llm", model)
    for _ in range(2):
        assert rewrite_question("When is it due?", ["Explain Article 17"]) == "When is it due?"
