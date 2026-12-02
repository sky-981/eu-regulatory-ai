import logging
import math
from functools import lru_cache
from importlib import import_module
from threading import Lock
from typing import Any

from app.retrieval.hybrid import HybridHit

MODEL = "BAAI/bge-reranker-v2-m3"
MODEL_LOCK = Lock()


@lru_cache(maxsize=1)
def load_reranker() -> Any:
    cross_encoder = import_module("sentence_transformers").CrossEncoder
    return cross_encoder(
        MODEL, device="cpu", max_length=1024, local_files_only=True, trust_remote_code=False
    )


def rerank(question: str, hits: list[HybridHit]) -> list[tuple[HybridHit, float | None]]:
    if not hits:
        return []

    pairs = [(question, hit.chunk.content) for hit in hits]
    try:
        with MODEL_LOCK:
            raw_scores = load_reranker().predict(pairs, batch_size=4, show_progress_bar=False)
        scores = [float(score) for score in raw_scores]
        if len(scores) != len(hits) or not all(math.isfinite(score) for score in scores):
            raise ValueError("Invalid reranker scores")
    except Exception as error:
        logging.getLogger(__name__).warning("Reranker unavailable (%s)", type(error).__name__)
        return [(hit, None) for hit in hits]

    ordered = sorted(zip(hits, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    return [(hit, score) for hit, score in ordered]
