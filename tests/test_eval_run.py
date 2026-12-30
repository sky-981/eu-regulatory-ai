import json
import os
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Chunk, Conversation, Document, EvalResult, EvalRun, Query
from app.db.session import get_engine
from app.eval.run_eval import run_evaluation
from app.retrieval.hybrid import HybridHit, RankedHit


@pytest.mark.skipif(os.getenv("UPLOAD_DB_TEST") != "1", reason="requires isolated PostgreSQL")
@pytest.mark.parametrize("reranked", [True, False], ids=["reranked", "fallback"])
def test_full_eval_scores_the_effective_retrieval_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reranked: bool
) -> None:
    name = f"report-{uuid4()}.pdf"
    question = f"Which passage in {name} applies?"
    dataset = {
        "version": "test-v1",
        "corpus": {"file": "corpus.json", "version": "test-v1"},
        "questions": [
            {
                "id": "dev-1",
                "question": question,
                "split": "dev",
                "answerable": True,
                "expected_locators": [{"document": name, "kind": "page", "start": 6, "end": 6}],
            }
        ],
    }
    corpus = {
        "version": "test-v1",
        "documents": [
            {
                "document": name,
                "kind": "page",
                "excerpts": [{"number": page, "text": f"Passage {page}"} for page in range(1, 7)],
            }
        ],
    }
    (tmp_path / "golden_set.json").write_text(json.dumps(dataset), encoding="utf-8")
    (tmp_path / "corpus.json").write_text(json.dumps(corpus), encoding="utf-8")
    monkeypatch.setattr("app.eval.run_eval.GOLDEN", tmp_path)
    monkeypatch.setattr("app.eval.run_eval.index_document", lambda *_: None)

    def search(_: str) -> list[HybridHit]:
        with Session(get_engine()) as session:
            chunks = session.scalars(select(Chunk).order_by(Chunk.start_page)).all()
        return [
            HybridHit(chunk, name, 0.01, RankedHit(rank, 0.9), None)
            for rank, chunk in enumerate(chunks, start=1)
        ]

    def rerank(_: str, hits: list[HybridHit]) -> list[tuple[HybridHit, float | None]]:
        if reranked:
            return [(hits[-1], 1.0), *((hit, 0.0) for hit in hits[:-1])]
        return [(hit, None) for hit in hits]

    monkeypatch.setattr("app.api.query.hybrid_search", search)
    monkeypatch.setattr("app.api.query.rerank", rerank)
    monkeypatch.setattr("app.generation.answer.call_llm", lambda _: '{"claims":[]}')
    run_id = None
    try:
        run_id = run_evaluation("full", "dev", profile="rerank")
        with Session(get_engine()) as session:
            run = session.get_one(EvalRun, run_id)
            row = session.get_one(EvalResult, (run_id, "dev-1")).metrics
        assert run.summary["reranked_queries"] == int(reranked)
        assert run.summary["recall_at_5"] == float(reranked)
        assert row["retrieval"]["reciprocal_rank"] == float(reranked)
        assert [item["start"] for item in row["retrieved_locators"]] == (
            [6, 1, 2, 3, 4] if reranked else [1, 2, 3, 4, 5]
        )
    finally:
        with Session(get_engine()) as session, session.begin():
            if run_id is not None:
                session.delete(session.get_one(EvalRun, run_id))
            query = session.scalar(select(Query).where(Query.question == question))
            if query is not None:
                session.delete(session.get_one(Conversation, query.conversation_id))
            document = session.scalar(select(Document).where(Document.filename == name))
            if document is not None:
                session.delete(document)
