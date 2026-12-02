import json
from pathlib import Path
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.query import QueryRequest, ask
from app.db.models import Chunk, Document, Query
from app.db.session import get_engine
from app.ingestion.embed import index_document


def main() -> None:
    path = Path(__file__).resolve().parents[1] / "data" / "golden" / "seed_set.json"
    seed = json.loads(path.read_text(encoding="utf-8"))
    engine = get_engine()
    docs: dict[str, Document] = {}
    sources: dict[str, list[str]] = {}
    with Session(engine) as session, session.begin():
        if session.scalar(select(Document.id).limit(1)) is not None:
            raise SystemExit("Use a dedicated empty database for the seed set")
        for source in seed["sources"]:
            filename = source["filename"]
            if filename not in docs:
                docs[filename] = Document(
                    filename=filename,
                    source_type=filename.rsplit(".", 1)[-1],
                    status="CHUNKED",
                    content_hash=uuid4().hex,
                )
                session.add(docs[filename])
            locator = source["locator"]
            is_pdf = filename.endswith(".pdf")
            chunk = Chunk(
                document=docs[filename],
                content=source["text"],
                content_hash=uuid4().hex,
                locator_type="page" if is_pdf else "paragraph",
                locator_value=locator,
                start_page=int(locator) if is_pdf else None,
                end_page=int(locator) if is_pdf else None,
            )
            session.add(chunk)
            session.flush()
            sources[str(chunk.id)] = [filename, locator]
        ids = [doc.id for doc in docs.values()]

    for document_id in ids:
        index_document(engine, document_id)

    answerable = dense_found = hybrid_found = cited = unanswerable = abstained = 0
    with Session(engine) as session:
        for item in seed["questions"]:
            result = ask(QueryRequest(question=item["question"]))
            expected = item["source"]
            if expected is None:
                unanswerable += 1
                abstained += int(result.abstained)
                continue
            answerable += 1
            query = session.get_one(Query, result.query_id)
            dense_found += int(
                any(
                    hit["dense_rank"] is not None
                    and hit["dense_rank"] <= 5
                    and sources[hit["chunk_id"]] == expected
                    for hit in query.evidence_signals
                )
            )
            hybrid_found += int(
                any(
                    hit["rank"] <= 5 and sources[hit["chunk_id"]] == expected
                    for hit in query.evidence_signals
                )
            )
            cited += int(
                any(
                    sources[str(citation.chunk_id)] == expected
                    for claim in result.claims
                    for citation in claim.citations
                )
            )
    print(f"Expected source in dense top 5: {dense_found}/{answerable}")
    print(f"Expected source in hybrid top 5: {hybrid_found}/{answerable}")
    print(f"Expected source cited: {cited}/{answerable}")
    print(f"No-answer questions abstained: {abstained}/{unanswerable}")


if __name__ == "__main__":
    main()
