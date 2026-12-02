import json
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.db.models import Chunk
from app.generation.answer import NO_ANSWER, InvalidAnswerError, generate_answer
from app.retrieval.dense import SearchHit


def sample_hit() -> SearchHit:
    chunk = Chunk(
        id=uuid4(),
        document_id=uuid4(),
        content="Submit the report by 30 June.",
        start_page=2,
        end_page=3,
        locator_type="page",
        locator_value="2-3",
    )
    return SearchHit(chunk, "reporting.pdf", 0.9)


def test_answer_keeps_verified_source_location(monkeypatch: pytest.MonkeyPatch) -> None:
    hit = sample_hit()
    response = {"claims": [{"text": "The deadline is 30 June.", "chunk_ids": [str(hit.chunk.id)]}]}
    model = Mock(return_value=json.dumps(response))
    monkeypatch.setattr("app.generation.answer.call_llm", model)

    answer = generate_answer("When is the report due?", [hit])

    assert answer.text == "The deadline is 30 June."
    assert not answer.abstained
    citation = answer.claims[0].citations[0]
    assert (citation.filename, citation.start_page, citation.end_page) == ("reporting.pdf", 2, 3)
    assert hit.chunk.content in model.call_args.args[0]


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        '{"claims":[{"text":"Unsupported","chunk_ids":[]}]}',
        json.dumps({"claims": [{"text": "Wrong source", "chunk_ids": [str(uuid4())]}]}),
    ],
)
def test_answer_rejects_invalid_output(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setattr("app.generation.answer.call_llm", Mock(return_value=raw))
    with pytest.raises(InvalidAnswerError):
        generate_answer("When is the report due?", [sample_hit()])


def test_answer_abstains_when_evidence_is_insufficient(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Mock(return_value='{"claims":[]}')
    monkeypatch.setattr("app.generation.answer.call_llm", model)
    assert generate_answer("Who signed it?", []).text == NO_ANSWER
    model.assert_not_called()
    assert generate_answer("Who signed it?", [sample_hit()]).abstained
