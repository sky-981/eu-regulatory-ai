from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.db.models import Chunk
from app.retrieval.hybrid import HybridHit
from app.retrieval.rerank import rerank


def sample_hits() -> list[HybridHit]:
    return [
        HybridHit(Chunk(id=uuid4(), content=text), "sample.pdf", score, None, None)
        for text, score in [("Registration fees", 0.02), ("Incident deadlines", 0.01)]
    ]


def test_reranker_reorders_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    predict = Mock(return_value=[-2.0, 3.0])
    monkeypatch.setattr(
        "app.retrieval.rerank.load_reranker", lambda: SimpleNamespace(predict=predict)
    )
    hits = sample_hits()
    assert rerank("When are incidents due?", hits) == [(hits[1], 3.0), (hits[0], -2.0)]
    assert predict.call_args.args[0][1] == ("When are incidents due?", "Incident deadlines")


@pytest.mark.parametrize("scores", [[float("nan"), 1.0], [1.0], None])
def test_reranker_falls_back_to_rrf(
    monkeypatch: pytest.MonkeyPatch, scores: list[float] | None
) -> None:
    loader = Mock(
        return_value=SimpleNamespace(predict=Mock(return_value=scores)),
        side_effect=OSError("missing model") if scores is None else None,
    )
    monkeypatch.setattr("app.retrieval.rerank.load_reranker", loader)
    hits = sample_hits()
    assert rerank("When are incidents due?", hits) == [(hit, None) for hit in hits]
