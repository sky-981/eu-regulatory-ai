from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.db.session import get_engine
from app.ingestion.embed import embed_text
from app.retrieval import SearchHit as SearchHit


def dense_search(query: str, k: int = 5) -> list[SearchHit]:
    query = query.strip()
    if not query:
        raise ValueError("Query cannot be blank")
    if k < 1:
        raise ValueError("k must be positive")

    return dense_search_vector(embed_text(query, query=True), k)


def dense_search_vector(vector: list[float], k: int) -> list[SearchHit]:
    distance = Chunk.embedding.cosine_distance(vector).label("distance")
    statement = (
        select(Chunk, Document.filename, distance)
        .join(Document)
        .where(Document.status == "INDEXED", Chunk.embedding.is_not(None))
        .order_by(distance)
        .limit(k)
    )
    with Session(get_engine()) as session:
        return [
            SearchHit(chunk, filename, 1.0 - float(value))
            for chunk, filename, value in session.execute(statement)
        ]
