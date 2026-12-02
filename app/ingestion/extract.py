import re
from dataclasses import dataclass
from io import BytesIO

import pymupdf
from docx import Document

from app.ingestion.ocr import read_page


@dataclass(frozen=True)
class TextBlock:
    text: str
    locator_type: str
    locator_value: str
    section: str | None = None


def extract_blocks(source_bytes: bytes, source_type: str) -> list[TextBlock]:
    blocks: list[TextBlock] = []
    if source_type == "pdf":
        with pymupdf.open(stream=source_bytes, filetype="pdf") as pdf:  # type: ignore[no-untyped-call]
            for number, page in enumerate(pdf, start=1):
                text = " ".join(page.get_text("text", sort=True).split())
                if len(text) < 24 and any(
                    kind in {"fill-image", "fill-path", "stroke-path"}
                    for kind, _ in page.get_bboxlog()
                ):
                    recognized = read_page(page)
                    if len(recognized) > len(text):
                        text = recognized
                blocks.append(TextBlock(text, "page", str(number)))
        return blocks

    if source_type != "docx":
        raise ValueError("Unsupported source type")

    headings: dict[int, str] = {}
    for number, paragraph in enumerate(Document(BytesIO(source_bytes)).paragraphs, start=1):
        text = " ".join(paragraph.text.split())
        if not text:
            continue
        style = paragraph.style
        heading = re.fullmatch(r"Heading ([1-9])", style.name or "") if style else None
        if heading:
            level = int(heading[1])
            headings = {key: value for key, value in headings.items() if key < level}
            headings[level] = text
        section = " / ".join(headings.values()) or None
        blocks.append(TextBlock(text, "paragraph", str(number), section))
    return blocks
