from app.db.base import Base
from app.db.models import Chunk, Document, IngestionJob


def test_ingestion_tables_are_registered() -> None:
    assert {"documents", "ingestion_jobs", "chunks"} <= set(Base.metadata.tables)
    assert Document.__table__.c.content_hash.unique is True


def test_chunk_keeps_source_locator_fields() -> None:
    column_names = set(Chunk.__table__.columns.keys())

    assert {"start_page", "end_page", "section", "locator_type", "locator_value"} <= column_names
    assert "metadata" in column_names
    assert Document.__tablename__ == "documents"
    assert IngestionJob.__tablename__ == "ingestion_jobs"
