import os
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.db.session import get_engine
from app.retrieval import SearchHit
from app.retrieval.dense import dense_search
from app.retrieval.hybrid import fuse_results, hybrid_search


def test_rrf_promotes_shared_chunks_and_limits_results() -> None:
    first = SearchHit(Chunk(id=uuid4()), "first.pdf", 0.9)
    shared = SearchHit(Chunk(id=uuid4()), "shared.pdf", 0.4)
    keyword = SearchHit(Chunk(id=uuid4()), "keyword.pdf", 10.0)
    results = fuse_results([first, shared], [keyword, shared], limit=1)
    assert len(results) == 1
    assert results[0].chunk.id == shared.chunk.id
    assert (results[0].dense.rank, results[0].lexical.rank) == (2, 2)
    assert results[0].score == pytest.approx(2 / 62)


@pytest.mark.skipif(os.getenv("UPLOAD_DB_TEST") != "1", reason="requires isolated PostgreSQL")
def test_hybrid_keeps_exact_and_semantic_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    vector = [1.0, 0.0] + [0.0] * 766
    monkeypatch.setattr("app.retrieval.dense.embed_text", lambda *_, **__: vector)
    engine = get_engine()
    with Session(engine) as session, session.begin():
        semantic = Document(
            filename="filing.pdf", source_type="pdf", status="INDEXED", content_hash="hybrid-a"
        )
        exact = Document(
            filename="articles.pdf", source_type="pdf", status="CHUNKED", content_hash="hybrid-b"
        )
        session.add_all([semantic, exact])
        session.flush()
        ids = [semantic.id, exact.id]
        session.add_all(
            [
                Chunk(
                    document_id=semantic.id,
                    content="Annual filing deadline",
                    content_hash="filing",
                    embedding=vector,
                ),
                Chunk(document_id=exact.id, content="Article 17", content_hash="article"),
            ]
        )

    try:
        query = '"Article 17"'
        assert [hit.filename for hit in dense_search(query)] == ["filing.pdf"]
        hits = {hit.filename: hit for hit in hybrid_search(query)}
        assert hits["articles.pdf"].lexical is not None
        assert hits["articles.pdf"].dense is None
        assert hits["filing.pdf"].dense is not None
        assert hits["filing.pdf"].lexical is None
    finally:
        with Session(engine) as session, session.begin():
            for document_id in ids:
                session.delete(session.get_one(Document, document_id))
