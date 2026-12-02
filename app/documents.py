import hashlib
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import PurePosixPath
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, HTTPException, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.db.models import Document, IngestionJob
from app.db.session import get_engine
from app.ingestion.process import process_document
from app.validate_upload import MAX_BYTES

router = APIRouter(prefix="/api/documents")
engine = lru_cache(maxsize=1)(get_engine)
MIME = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


class UploadSizeLimit:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"].rstrip("/") != "/api/documents":
            await self.app(scope, receive, send)
            return
        size = 0

        async def limited_receive() -> Message:
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > MAX_BYTES + 64 * 1024:
                raise HTTPException(400, "Upload request too large")
            return message

        await self.app(scope, limited_receive, send)


@router.post("", status_code=201)
def upload(
    file: UploadFile, response: Response, background_tasks: BackgroundTasks
) -> dict[str, str]:
    name = PurePosixPath((file.filename or "").replace("\\", "/")).name
    name = re.sub(r"[^\w. -]", "_", name).strip(" .")
    kind = PurePosixPath(name).suffix.lower().lstrip(".")
    if kind not in MIME or file.content_type != MIME[kind] or len(name) > 255:
        raise HTTPException(400, "Unsupported filename or file type")

    data = file.file.read(MAX_BYTES + 1)
    if not 0 < len(data) <= MAX_BYTES:
        raise HTTPException(400, "File must be between 1 byte and 10 MiB")
    try:
        parsed = subprocess.run(
            [sys.executable, "-m", "app.validate_upload", kind],
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=True,
        )
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        raise HTTPException(400, "Invalid document or parser limit exceeded") from exc

    digest = hashlib.sha256(data).hexdigest()
    with Session(engine()) as session, session.begin():
        statement = (
            insert(Document)
            .values(
                filename=name,
                source_type=kind,
                source_bytes=data,
                page_count=int(parsed.stdout) or None,
                content_hash=digest,
            )
            .on_conflict_do_nothing(index_elements=["content_hash"])
            .returning(Document.id)
        )
        doc_id = session.scalar(statement)
        if doc_id is None:
            job = session.scalars(
                select(IngestionJob)
                .join(Document)
                .where(Document.content_hash == digest)
                .order_by(IngestionJob.created_at.desc())
            ).first()
            if job is None:
                raise HTTPException(409, "Document has no active ingestion record")
            response.status_code = 200
        else:
            job = IngestionJob(document_id=doc_id)
            session.add(job)
            session.flush()
        if job.status == "PROCESSING":
            background_tasks.add_task(process_document, engine(), job.document_id, job.id)
        return {"document_id": str(job.document_id), "job_id": str(job.id), "status": job.status}


@router.get("")
def list_documents() -> list[dict[str, str]]:
    with Session(engine()) as session:
        docs = session.scalars(select(Document).order_by(Document.created_at.desc()))
        return [{"id": str(d.id), "filename": d.filename, "status": d.status} for d in docs]


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: UUID) -> Response:
    with Session(engine()) as session, session.begin():
        document = session.get(Document, document_id, with_for_update=True)
        if document is None:
            raise HTTPException(404, "Document not found")
        session.delete(document)
    return Response(status_code=204)
