import hashlib
from collections.abc import Iterator
from itertools import groupby
from uuid import UUID

from app.db.models import Chunk
from app.ingestion.extract import TextBlock

# English prose averages about 1.3 tokens per word.
WORDS_PER_CHUNK = 480
OVERLAP_WORDS = 75


def make_chunks(document_id: UUID, blocks: list[TextBlock]) -> Iterator[Chunk]:
    position = 0
    for (kind, section), group in groupby(blocks, key=lambda b: (b.locator_type, b.section)):
        words = [(word, int(b.locator_value)) for b in group for word in b.text.split()]
        for offset in range(0, len(words), WORDS_PER_CHUNK - OVERLAP_WORDS):
            window = words[offset : offset + WORDS_PER_CHUNK]
            first, last = window[0][1], window[-1][1]
            content = " ".join(word for word, _ in window)
            yield Chunk(
                document_id=document_id,
                content=content,
                section=section,
                start_page=first if kind == "page" else None,
                end_page=last if kind == "page" else None,
                locator_type=kind,
                locator_value=str(first) if first == last else f"{first}-{last}",
                content_hash=hashlib.sha256(content.encode()).hexdigest(),
                metadata_={"position": position},
            )
            position += 1
            if offset + len(window) == len(words):
                break
