import argparse
import hashlib
import json
import os
import subprocess
from collections.abc import Sequence
from dataclasses import asdict
from statistics import mean
from time import perf_counter
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Document, EvalResult, EvalRun
from app.db.session import get_engine
from app.eval.custom_metrics import Locator, retrieval_metrics
from app.eval.run_eval import GOLDEN, TOP_K, fixture_locator, seed_corpus
from app.ingestion.embed import MODEL, embed_text, index_document
from app.retrieval import SearchHit
from app.retrieval.dense import dense_search_vector
from app.retrieval.hybrid import HYBRID_LIMIT, RRF_K, fuse_results
from app.retrieval.lexical import lexical_search
from app.retrieval.rerank import MODEL as RERANK_MODEL
from app.retrieval.rerank import rerank


def compare(limit: int, include_rerank: bool) -> None:
    engine = get_engine()
    if not (engine.url.database or "").startswith("eval_"):
        raise ValueError("Use a dedicated eval_* database")
    dataset_bytes = (GOLDEN / "golden_set.json").read_bytes()
    dataset = json.loads(dataset_bytes)
    corpus_bytes = (GOLDEN / dataset["corpus"]["file"]).read_bytes()
    corpus = json.loads(corpus_bytes)
    if dataset["corpus"]["version"] != corpus["version"]:
        raise ValueError("Benchmark corpus version mismatch")
    questions = [q for q in dataset["questions"] if q["split"] == "dev"][:limit]
    seed_corpus(corpus)
    with Session(engine) as session:
        ids = session.scalars(select(Document.id)).all()
    for document_id in ids:
        index_document(engine, document_id)

    profiles = ["dense", "hybrid"] + (["rerank"] if include_rerank else [])
    rows: dict[str, list[tuple[str, dict[str, Any]]]] = {profile: [] for profile in profiles}
    for question in questions:
        text = question["question"]
        expected = [Locator(**ref) for ref in question["expected_locators"]]
        started = perf_counter()
        vector = embed_text(text, query=True)
        dense = dense_search_vector(vector, HYBRID_LIMIT)
        dense_ms = (perf_counter() - started) * 1000
        hybrid = fuse_results(dense, lexical_search(text, HYBRID_LIMIT))
        hybrid_ms = (perf_counter() - started) * 1000
        ranks: dict[str, tuple[Sequence[SearchHit], float]] = {
            "dense": (dense, dense_ms),
            "hybrid": (hybrid, hybrid_ms),
        }
        if include_rerank:
            reranked = rerank(text, hybrid)
            if hybrid and not any(score is not None for _, score in reranked):
                raise RuntimeError("Reranker unavailable; rerank variant was not measured")
            ranks["rerank"] = ([hit for hit, _ in reranked], (perf_counter() - started) * 1000)
        for profile in profiles:
            hits, latency = ranks[profile]
            locators = [fixture_locator(hit.chunk, hit.filename) for hit in hits[:TOP_K]]
            metric = retrieval_metrics(locators, expected, TOP_K)
            rows[profile].append(
                (
                    question["id"],
                    {
                        "retrieval": asdict(metric) if metric else None,
                        "retrieved_locators": [asdict(locator) for locator in locators],
                        "latency_ms": latency,
                    },
                )
            )

    config = {
        "dataset": dataset["version"],
        "corpus": corpus["version"],
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
        "split": "dev",
        "mode": "retrieval-only",
        "limit": limit,
        "top_k": TOP_K,
        "candidate_limit": HYBRID_LIMIT,
        "rrf_k": RRF_K,
        "embedding_model": MODEL,
        "embedding_dimensions": 768,
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "code_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True)),
    }
    output = []
    with Session(engine) as session, session.begin():
        for profile, results in rows.items():
            scored = [row["retrieval"] for _, row in results if row["retrieval"] is not None]
            summary = {
                "questions": len(results),
                "answerable": len(scored),
                "recall_at_5": mean(row["recall"] for row in scored) if scored else None,
                "mrr_at_5": mean(row["reciprocal_rank"] for row in scored) if scored else None,
            }
            run = EvalRun(
                config={
                    **config,
                    "profile": profile,
                    "rerank_model": RERANK_MODEL if profile == "rerank" else None,
                },
                summary=summary,
            )
            session.add(run)
            session.flush()
            session.add_all(
                EvalResult(run_id=run.id, question_id=qid, metrics=row) for qid, row in results
            )
            output.append({"run_id": str(run.id), "profile": profile, **summary})
    print(json.dumps(output))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()
    url = os.environ.get("EVAL_DATABASE_URL", "")
    if not url or not (make_url(url).database or "").startswith("eval_"):
        parser.error("EVAL_DATABASE_URL must point to a dedicated eval_* database")
    if not 1 <= args.limit <= 50:
        parser.error("--limit must be between 1 and 50")
    os.environ["DATABASE_URL"] = url
    get_settings.cache_clear()
    get_engine.cache_clear()
    try:
        compare(args.limit, args.rerank)
    except Exception as error:
        raise SystemExit(f"Retrieval comparison failed ({type(error).__name__})") from None


if __name__ == "__main__":
    main()
