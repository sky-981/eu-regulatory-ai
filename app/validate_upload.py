import io
import sys
from zipfile import ZipFile

from defusedxml.ElementTree import fromstring  # type: ignore[import-untyped]
from pypdf import PdfReader

MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 500
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def inspect_upload(data: bytes, kind: str) -> int:
    if kind == "pdf" and data.startswith(b"%PDF-"):
        reader = PdfReader(io.BytesIO(data), strict=True)
        pages = len(reader.pages)
        if not reader.is_encrypted and 0 < pages <= MAX_PAGES:
            return pages
    if kind == "docx" and data.startswith(b"PK\x03\x04"):
        with ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > 2048 or sum(e.file_size for e in entries) > 40 * 1024 * 1024:
                raise ValueError("archive limit exceeded")
            if len(set(archive.namelist())) != len(entries) or archive.testzip():
                raise ValueError("invalid archive")
            types = fromstring(archive.read("[Content_Types].xml"))
            main_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            if not any(
                node.get("PartName") == "/word/document.xml"
                and node.get("ContentType") == main_type + ".main+xml"
                for node in types
            ):
                raise ValueError("invalid document type")
            root = fromstring(archive.read("word/document.xml"))
            if root.tag == WORD + "document" and root.find(WORD + "body") is not None:
                return 0  # DOCX pagination depends on the renderer.
    raise ValueError("invalid document")


if __name__ == "__main__":
    try:
        print(inspect_upload(sys.stdin.buffer.read(MAX_BYTES + 1), sys.argv[1]))
    except Exception:
        sys.exit(1)
