import os
from unittest.mock import patch

import pytest
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.db.session import get_engine
from app.retrieval.dense import dense_search


@pytest.mark.skipif(os.getenv("UPLOAD_DB_TEST") != "1", reason="requires isolated PostgreSQL")
def test_dense_search_ranks_indexed_chunks_with_source_details() -> None:
    query_vector = [1.0, 0.0] + [0.0] * 766
    engine = get_engine()
    with Session(engine) as session, session.begin():
        indexed = Document(
            filename="reporting.pdf", source_type="pdf", status="INDEXED", content_hash="dense-a"
        )
        pending = Document(filename="pending.pdf", source_type="pdf", content_hash="dense-b")
        session.add_all([indexed, pending])
        session.flush()
        ids = (indexed.id, pending.id)
        for document, content, vector in [
            (indexed, "Reporting deadlines", query_vector),
            (indexed, "Definitions", [0.0, 1.0] + [0.0] * 766),
            (indexed, "Still missing a vector", None),
            (pending, "Pending reporting deadlines", query_vector),
        ]:
            session.add(
                Chunk(
                    document_id=document.id,
                    content=content,
                    content_hash=content,
                    embedding=vector,
                    start_page=3,
                    end_page=3,
                )
            )

    try:
        with patch("app.retrieval.dense.embed_text", return_value=query_vector) as embed:
            hits = dense_search("  When is the report due?  ")
            embed.assert_called_once_with("When is the report due?", query=True)
            assert len(dense_search("When is the report due?", k=1)) == 1
        assert [hit.chunk.content for hit in hits] == ["Reporting deadlines", "Definitions"]
        assert hits[0].score == pytest.approx(1.0)
        assert hits[1].score == pytest.approx(0.0)
        assert hits[0].filename == "reporting.pdf"
        assert hits[0].chunk.start_page == 3
    finally:
        with Session(engine) as session, session.begin():
            for document_id in ids:
                session.delete(session.get_one(Document, document_id))
