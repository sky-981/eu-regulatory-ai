from uuid import uuid4

from app.ingestion.chunk import make_chunks
from app.ingestion.extract import TextBlock


def test_overlap_keeps_its_source_page() -> None:
    blocks = [
        TextBlock(" ".join(str(n) for n in range(480)), "page", "1"),
        TextBlock("next page", "page", "2"),
    ]
    first, second = make_chunks(uuid4(), blocks)
    assert second.content.split()[:75] == first.content.split()[-75:]
    assert second.content.endswith("next page")
    assert (second.start_page, second.end_page) == (1, 2)
