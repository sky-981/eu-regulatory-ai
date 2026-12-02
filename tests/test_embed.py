import os
from unittest.mock import patch

import pytest
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.db.session import get_engine
from app.ingestion.embed import index_document


@pytest.mark.skipif(os.getenv("UPLOAD_DB_TEST") != "1", reason="requires isolated PostgreSQL")
def test_index_retry_is_atomic() -> None:
    engine = get_engine()
    with Session(engine) as session, session.begin():
        doc = Document(filename="sample.pdf", source_type="pdf", status="CHUNKED", content_hash="a")
        session.add(doc)
        session.flush()
        doc_id = doc.id
        for content in ("first", "second"):
            session.add(Chunk(document_id=doc_id, content=content, content_hash=content))
    vector = [0.5] * 768
    with patch("app.ingestion.embed.embed_text", side_effect=[vector, TimeoutError()]):
        with pytest.raises(TimeoutError):
            index_document(engine, doc_id)
    with Session(engine) as session:
        doc = session.get_one(Document, doc_id)
        assert doc.status == "CHUNKED"
        assert all(chunk.embedding is None for chunk in doc.chunks)
    with patch("app.ingestion.embed.embed_text", return_value=vector) as embed:
        index_document(engine, doc_id)
        index_document(engine, doc_id)
        assert embed.call_count == 2
    with Session(engine) as session, session.begin():
        doc = session.get_one(Document, doc_id)
        assert doc.status == "INDEXED"
        assert all(len(chunk.embedding) == 768 for chunk in doc.chunks)
        session.delete(doc)
    assert "ix_chunks_embedding" in {i["name"] for i in inspect(engine).get_indexes("chunks")}
