import logging
from uuid import UUID

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.db.models import Document, IngestionJob
from app.ingestion.chunk import make_chunks
from app.ingestion.extract import extract_blocks


def process_document(engine: Engine, document_id: UUID, job_id: UUID) -> None:
    with Session(engine) as session, session.begin():
        document = session.get(Document, document_id, with_for_update=True)
        job = session.get(IngestionJob, job_id)
        if document is None or job is None or job.status != "PROCESSING":
            return
        try:
            with session.begin_nested():
                blocks = extract_blocks(document.source_bytes or b"", document.source_type)
                chunks = list(make_chunks(document_id, blocks))
                if not chunks:
                    raise ValueError("No readable text")
                session.add_all(chunks)
        except Exception:
            logging.getLogger(__name__).exception("Document ingestion failed for %s", document_id)
            job.error_message = "Could not extract and store readable text"
            job.status = document.status = "FAILED"
        else:
            job.status = document.status = "CHUNKED"
