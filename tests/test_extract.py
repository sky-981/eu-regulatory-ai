from io import BytesIO

import pymupdf
from docx import Document

from app.ingestion.extract import TextBlock, extract_blocks


def test_pdf_keeps_blank_page_for_ocr() -> None:
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.new_page().insert_text((72, 72), "Article   2")
        data = pdf.tobytes()
    assert extract_blocks(data, "pdf") == [
        TextBlock("", "page", "1"), TextBlock("Article 2", "page", "2")
    ]


def test_docx_tracks_nested_sections_and_original_paragraph_numbers() -> None:
    doc = Document()
    doc.add_heading("Scope", level=1)
    doc.add_paragraph("")
    doc.add_heading("Exceptions", level=2)
    doc.add_paragraph("Rule   A")
    doc.add_heading("Definitions", level=1)
    stream = BytesIO()
    doc.save(stream)
    blocks = extract_blocks(stream.getvalue(), "docx")
    assert blocks[-2:] == [
        TextBlock("Rule A", "paragraph", "4", "Scope / Exceptions"),
        TextBlock("Definitions", "paragraph", "5", "Definitions"),
    ]
