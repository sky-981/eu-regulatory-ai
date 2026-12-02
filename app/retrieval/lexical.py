from sqlalchemy import func, literal_column, select
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.db.session import get_engine
from app.retrieval import SearchHit


def lexical_search(query: str, k: int = 5) -> list[SearchHit]:
    query = query.strip()
    if not query:
        raise ValueError("Query cannot be blank")
    if k < 1:
        raise ValueError("k must be positive")

    terms = func.websearch_to_tsquery(literal_column("'simple'::regconfig"), query)
    score = func.ts_rank(Chunk.content_tsv, terms).label("score")
    statement = (
        select(Chunk, Document.filename, score)
        .join(Document)
        .where(
            Document.status.in_(("CHUNKED", "INDEXED")),
            Chunk.content_tsv.bool_op("@@")(terms),
        )
        .order_by(score.desc(), Chunk.id)
        .limit(k)
    )
    with Session(get_engine()) as session:
        return [
            SearchHit(chunk, filename, float(rank))
            for chunk, filename, rank in session.execute(statement)
        ]
