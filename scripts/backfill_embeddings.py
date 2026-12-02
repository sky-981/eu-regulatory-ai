from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Document
from app.db.session import get_engine
from app.ingestion.embed import index_document


def main() -> None:
    engine = get_engine()
    with Session(engine) as session:
        ids = session.scalars(select(Document.id).where(Document.status == "CHUNKED")).all()
    for document_id in ids:
        index_document(engine, document_id)
    print(f"Processed {len(ids)} documents")


if __name__ == "__main__":
    main()
