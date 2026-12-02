import io
import os
from uuid import UUID
from zipfile import ZipFile

import pymupdf
import pytest
from docx import Document as WordDocument
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Chunk
from app.documents import MIME, engine
from app.main import app
from app.validate_upload import inspect_upload

client = TestClient(app)


def test_invalid_uploads() -> None:
    for name, data, mime in [
        ("bad.pdf", b"invalid", MIME["pdf"]),
        ("bad.docx", b"PK\x03\x04", MIME["docx"]),
        ("bad.pdf", b"%PDF-", "text/plain"),
        ("large.pdf", b"x" * (11 * 1024 * 1024), MIME["pdf"]),
    ]:
        assert client.post("/api/documents", files={"file": (name, data, mime)}).status_code == 400


def test_docx_has_no_stable_page_count() -> None:
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<Types><Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.'
            'wordprocessingml.document.main+xml"/></Types>',
        )
        archive.writestr(
            "word/document.xml",
            '<document xmlns="http://schemas.openxmlformats.org/'
            'wordprocessingml/2006/main"><body/></document>',
        )
    assert inspect_upload(data.getvalue(), "docx") == 0


@pytest.mark.skipif(os.getenv("UPLOAD_DB_TEST") != "1", reason="requires isolated PostgreSQL")
@pytest.mark.parametrize("kind", ["pdf", "docx", "blank"])
def test_document_lifecycle(kind: str) -> None:
    data = io.BytesIO()
    extension = "docx" if kind == "docx" else "pdf"
    if kind == "blank":
        writer = PdfWriter()
        writer.add_blank_page(width=80, height=100)
        writer.write(data)
    elif kind == "pdf":
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 50), "Article one")
            pdf.new_page().insert_text((50, 50), "Article two")
            data.write(pdf.tobytes())
    else:
        doc = WordDocument()
        doc.add_heading("Scope", 1)
        doc.add_paragraph("Article one")
        doc.save(data)
    filename = f"example.{extension}"
    files = {"file": ("../" + filename, data.getvalue(), MIME[extension])}
    created = client.post("/api/documents", files=files)
    assert created.status_code == 201
    result = created.json()
    duplicate = client.post("/api/documents", files=files)
    assert duplicate.status_code == 200
    status = "FAILED" if kind == "blank" else "CHUNKED"
    assert duplicate.json() == {**result, "status": status}
    with Session(engine()) as session:
        chunks = session.scalars(
            select(Chunk).where(Chunk.document_id == UUID(result["document_id"]))
        ).all()
        if kind == "blank":
            assert not chunks
        else:
            assert len(chunks) == 1
            chunk = chunks[0]
            assert "Article one" in chunk.content
            assert chunk.locator_value == "1-2"
            if kind == "pdf":
                assert (chunk.start_page, chunk.end_page) == (1, 2)
            else:
                assert (chunk.locator_type, chunk.section) == ("paragraph", "Scope")
    assert client.get("/api/documents").json() == [
        {"id": result["document_id"], "filename": filename, "status": status}
    ]
    url = "/api/documents/" + result["document_id"]
    assert client.delete(url).status_code == 204
    assert client.delete(url).status_code == 404
    assert client.get("/api/documents").json() == []
