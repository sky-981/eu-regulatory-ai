import shutil

import pymupdf
import pytest

from app.ingestion.extract import extract_blocks


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="requires Tesseract")
def test_mixed_pdf_preserves_native_and_scanned_pages() -> None:
    with pymupdf.open() as original:
        page = original.new_page(width=400, height=150)
        page.insert_text((20, 70), "Article 12 reporting duty", fontsize=20)
        image = page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")
    with pymupdf.open() as mixed:
        mixed.new_page().insert_text((60, 72), "Article 11 applies to all operators.")
        scan = mixed.new_page(width=400, height=150)
        scan.insert_image(scan.rect, stream=image)
        assert not scan.get_text().strip()
        blocks = extract_blocks(mixed.tobytes(), "pdf")
    assert blocks[0].text == "Article 11 applies to all operators."
    assert "Article 12 reporting duty" in blocks[1].text
    assert blocks[1].locator_value == "2"
