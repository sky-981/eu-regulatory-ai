import os

import pytest
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.db.session import get_engine
from app.retrieval.lexical import lexical_search


@pytest.mark.skipif(os.getenv("UPLOAD_DB_TEST") != "1", reason="requires isolated PostgreSQL")
def test_lexical_search_distinguishes_article_numbers() -> None:
    engine = get_engine()
    with Session(engine) as session, session.begin():
        document = Document(
            filename="rules.pdf", source_type="pdf", content_hash="fts-fixture", status="CHUNKED"
        )
        session.add(document)
        session.flush()
        document_id = document.id
        chunk = Chunk(
            document_id=document_id,
            content="Article 17 defines reporting.",
            content_hash="fts-17",
            start_page=6,
            end_page=6,
        )
        session.add_all(
            [
                chunk,
                Chunk(document_id=document_id, content="Article 117", content_hash="fts-117"),
                Chunk(document_id=document_id, content="Article number 17", content_hash="fts-gap"),
            ]
        )
        session.flush()
        chunk_id = chunk.id
    try:
        hits = lexical_search('"Article 17"', k=1)
        assert len(hits) == 1
        assert hits[0].chunk.id == chunk_id
        assert (hits[0].filename, hits[0].chunk.start_page) == ("rules.pdf", 6)
        assert hits[0].score > 0
        with Session(engine) as session, session.begin():
            session.get_one(Chunk, chunk_id).content = "Article 18 defines reporting."
        assert lexical_search('"Article 17"') == []
        assert lexical_search('"Article 18"')[0].chunk.id == chunk_id
        indexes = {index["name"]: index for index in inspect(engine).get_indexes("chunks")}
        assert indexes["ix_chunks_content_tsv"]["dialect_options"]["postgresql_using"] == "gin"
    finally:
        with Session(engine) as session, session.begin():
            session.delete(session.get_one(Document, document_id))
