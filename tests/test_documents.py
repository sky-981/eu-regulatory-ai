import io
import os
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.documents import MIME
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
def test_document_lifecycle() -> None:
    data = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=80, height=100)
    writer.write(data)
    files = {"file": ("../example.pdf", data.getvalue(), MIME["pdf"])}
    created = client.post("/api/documents", files=files)
    assert created.status_code == 201
    result = created.json()
    duplicate = client.post("/api/documents", files=files)
    assert duplicate.status_code == 200
    assert duplicate.json() == result
    assert client.get("/api/documents").json() == [
        {"id": result["document_id"], "filename": "example.pdf", "status": "PROCESSING"}
    ]
    url = "/api/documents/" + result["document_id"]
    assert client.delete(url).status_code == 204
    assert client.delete(url).status_code == 404
    assert client.get("/api/documents").json() == []
