import json
import math
from urllib.request import Request, urlopen
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Chunk, Document

MODEL = "models/gemini-embedding-2"


def embed_text(text: str, *, query: bool = False, title: str = "none") -> list[float]:
    settings = get_settings()
    if not settings.gemini_api_key:
        raise ValueError("Gemini key is missing")
    prompt = (
        f"task: question answering | query: {text}" if query else f"title: {title} | text: {text}"
    )
    payload = {
        "model": MODEL,
        "content": {"parts": [{"text": prompt}]},
        "outputDimensionality": 768,
    }
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/{MODEL}:embedContent",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": settings.gemini_api_key},
    )
    with urlopen(request, timeout=settings.llm_timeout_seconds) as response:
        values = json.load(response)["embedding"]["values"]
    if len(values) != 768 or not all(math.isfinite(v) for v in values) or not any(values):
        raise ValueError("Invalid embedding")
    return [float(v) for v in values]


def index_document(engine: Engine, document_id: UUID) -> None:
    with Session(engine) as session, session.begin():
        document = session.get(Document, document_id, with_for_update=True)
        if document is None or document.status != "CHUNKED":
            return
        chunks = session.scalars(select(Chunk).where(Chunk.document_id == document_id)).all()
        if not chunks:
            raise ValueError("Document has no chunks")
        for chunk in chunks:
            if chunk.embedding is None:
                chunk.embedding = embed_text(chunk.content, title=document.filename)
        document.status = "INDEXED"
