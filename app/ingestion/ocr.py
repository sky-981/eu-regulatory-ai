import pymupdf
import pytesseract  # type: ignore[import-untyped]
from PIL import Image


def read_page(page: pymupdf.Page) -> str:
    longest_side = max(page.rect.width, page.rect.height)
    scale = min(300 / 72, 3500 / max(1, longest_side))
    matrix = pymupdf.Matrix(scale, scale)  # type: ignore[no-untyped-call]
    pixels = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csGRAY)
    with Image.frombytes("L", (pixels.width, pixels.height), pixels.samples) as image:
        text = pytesseract.image_to_string(image, lang="eng", timeout=20)
    return " ".join(text.split())
