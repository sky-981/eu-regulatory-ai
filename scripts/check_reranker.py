from importlib import import_module
from uuid import uuid4

from app.db.models import Chunk
from app.retrieval.hybrid import HybridHit
from app.retrieval.rerank import MODEL, rerank


def main() -> None:
    hub = import_module("huggingface_hub")
    hub.snapshot_download(
        MODEL,
        allow_patterns=["*.json", "*.safetensors", "*.model"],
    )
    question = "When must operators report a significant incident?"
    irrelevant = Chunk(id=uuid4(), content="The annual registration fee is due in March.")
    relevant = Chunk(
        id=uuid4(), content="Notify the regulator within 24 hours of a significant incident."
    )
    hits = [
        HybridHit(irrelevant, "fees.pdf", 0.02, None, None),
        HybridHit(relevant, "incidents.pdf", 0.01, None, None),
    ]
    ranked = rerank(question, hits)
    if ranked[0][0].chunk.id != relevant.id or ranked[0][1] is None:
        raise SystemExit("Reranker did not promote the incident reporting passage")
    print("Reranker promoted the incident reporting passage")


if __name__ == "__main__":
    main()
