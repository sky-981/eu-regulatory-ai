"""Search over indexed document chunks."""

from dataclasses import dataclass

from app.db.models import Chunk


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    filename: str
    score: float
