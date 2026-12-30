import argparse
import hashlib
import json
import os
import subprocess
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Chunk, Document, EvalResult, EvalRun, Query
from app.db.session import get_engine
from app.eval.custom_metrics import (
    Locator,
    abstention_metrics,
    citation_metrics,
    retrieval_metrics,
    summarize_run,
)
from app.eval.ragas_metrics import JudgeSample, evaluate_answers
from app.ingestion.embed import MODEL, index_document
from app.retrieval.hybrid import HYBRID_LIMIT, RRF_K
from app.retrieval.lexical import lexical_search
from app.retrieval.rerank import MODEL as RERANK_MODEL

GOLDEN = Path(__file__).resolve().parents[2] / "data" / "golden"
TOP_K = 5


def seed_corpus(corpus: dict[str, Any]) -> None:
    with Session(get_engine()) as session, session.begin():
        if session.scalar(select(Document.id).limit(1)) is not None:
            raise ValueError("Use an empty evaluation database")
        for item in corpus["documents"]:
            kind = item["kind"]
            document = Document(
                filename=item["document"],
                source_type="pdf" if kind == "page" else "docx",
                status="CHUNKED",
                content_hash=hashlib.sha256(item["document"].encode()).hexdigest(),
            )
            session.add(document)
            for excerpt in item["excerpts"]:
                number = excerpt["number"]
                session.add(
                    Chunk(
                        document=document,
                        content=excerpt["text"],
                        locator_type=kind,
                        locator_value=str(number),
                        section=excerpt.get("section"),
                        start_page=number if kind == "page" else None,
                        end_page=number if kind == "page" else None,
                        content_hash=hashlib.sha256(excerpt["text"].encode()).hexdigest(),
                    )
                )


def fixture_locator(chunk: Chunk, filename: str) -> Locator:
    number = int(chunk.locator_value or "")
    return Locator(filename, chunk.locator_type or "", number, number, chunk.section)


def run_evaluation(
    mode: str,
    split: str,
    limit: int | None = None,
    *,
    judge: Any = None,
    judge_embeddings: Any = None,
    judge_model: str | None = None,
    profile: str = "production",
) -> UUID:
    if mode not in {"lexical", "full"} or split not in {"dev", "test"}:
        raise ValueError("Invalid evaluation mode or split")
    if profile not in {"production", "dense", "hybrid", "rerank", "gate"}:
        raise ValueError("Invalid evaluation profile")
    if profile != "production" and (mode != "full" or split != "dev"):
        raise ValueError("Ablation profiles are for full development runs")
    if limit is not None and (limit < 1 or split == "test"):
        raise ValueError("Use a positive limit on development runs only")
    name = get_engine().url.database
    if not name or not name.startswith("eval_"):
        raise ValueError("Use a dedicated eval_* database")
    dataset_bytes = (GOLDEN / "golden_set.json").read_bytes()
    dataset = json.loads(dataset_bytes)
    corpus_bytes = (GOLDEN / dataset["corpus"]["file"]).read_bytes()
    corpus = json.loads(corpus_bytes)
    if corpus["version"] != dataset["corpus"]["version"]:
        raise ValueError("Benchmark corpus version mismatch")
    questions = [question for question in dataset["questions"] if question["split"] == split]
    if (judge is None) != (judge_embeddings is None):
        raise ValueError("Pass both judge and judge embeddings")
    if judge is not None and (mode != "full" or not judge_model):
        raise ValueError("Judge scoring requires full mode and a judge model label")
    settings = get_settings()
    config = {
        "dataset": dataset["version"],
        "corpus": corpus["version"],
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
        "split": split,
        "mode": mode,
        "profile": profile,
        "limit": limit,
        "top_k": TOP_K,
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "code_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True)),
        "chunker": "fixed-fixture-passages-v1",
        "embedding_model": MODEL if mode == "full" else None,
        "embedding_dimensions": 768 if mode == "full" else None,
        "generation_model": settings.llm_model if mode == "full" else None,
        "prompt_version": None,
        "hybrid_limit": HYBRID_LIMIT if mode == "full" else None,
        "rrf_k": RRF_K if mode == "full" else None,
        "rerank_model": RERANK_MODEL
        if mode == "full"
        and (profile in {"rerank", "gate"} or profile == "production" and settings.rerank_enabled)
        else None,
        "dense_min_similarity": settings.dense_min_similarity if mode == "full" else None,
        "evidence_min_strength": settings.evidence_min_strength if mode == "full" else None,
        "judge_model": judge_model,
    }
    seed_corpus(corpus)
    if mode == "full":
        from app.api.query import QueryRequest, answer_query
        from app.generation.answer import PROMPT_VERSION

        config["prompt_version"] = PROMPT_VERSION
        with Session(get_engine()) as session:
            ids = session.scalars(select(Document.id)).all()
        for document_id in ids:
            index_document(get_engine(), document_id)

    rows: list[tuple[str, dict[str, Any]]] = []
    samples: list[JudgeSample] = []
    judged_rows: list[dict[str, Any]] = []
    labels, decisions, latencies = [], [], []
    for question in questions[:limit]:
        expected = [Locator(**locator) for locator in question["expected_locators"]]
        row: dict[str, Any] = {"answerable": question["answerable"], "cost_usd": None}
        started = perf_counter()
        try:
            if mode == "lexical":
                hits = lexical_search(question["question"], TOP_K)
                retrieved = [fixture_locator(hit.chunk, hit.filename) for hit in hits]
            else:
                response = answer_query(
                    QueryRequest(question=question["question"]), profile=profile
                )
                with Session(get_engine()) as session:
                    query = session.get_one(Query, response.query_id)
                    config.setdefault("pipeline", query.pipeline_config)
                    row["rerank_applied"] = query.pipeline_config["rerank_applied"]
                    signals = sorted(
                        query.evidence_signals, key=lambda hit: hit["rerank_rank"] or hit["rank"]
                    )
                    chunks = {
                        str(chunk.id): (fixture_locator(chunk, filename), chunk.content)
                        for chunk, filename in session.execute(
                            select(Chunk, Document.filename)
                            .join(Document)
                            .where(Chunk.id.in_([UUID(hit["chunk_id"]) for hit in signals]))
                        )
                    }
                retrieved = [chunks[hit["chunk_id"]][0] for hit in signals]
                cited = [
                    chunks[str(citation.chunk_id)][0]
                    for claim in response.claims
                    for citation in claim.citations
                ]
                row["citations"] = asdict(citation_metrics(cited, expected))
                row["cited_locators"] = [asdict(locator) for locator in cited]
                row["query_id"] = str(response.query_id)
                row["abstained"] = response.abstained
                labels.append(question["answerable"])
                decisions.append(response.abstained)
                if judge is not None and question["answerable"] and not response.abstained:
                    selected = [hit for hit in signals if hit["used_for_answer"]]
                    samples.append(
                        JudgeSample(
                            question["question"],
                            response.answer,
                            [chunks[hit["chunk_id"]][1] for hit in selected],
                            question["expected_answer"],
                        )
                    )
                    judged_rows.append(row)
            scores = retrieval_metrics(retrieved, expected, TOP_K)
            row["retrieval"] = asdict(scores) if scores is not None else None
            row["retrieved_locators"] = [asdict(locator) for locator in retrieved[:TOP_K]]
            latencies.append((perf_counter() - started) * 1000)
            row["latency_ms"] = latencies[-1]
        except HTTPException as error:
            row["error_status"] = error.status_code
        rows.append((question["id"], row))

    if samples:
        try:
            scores_by_question = evaluate_answers(samples, judge=judge, embeddings=judge_embeddings)
            if len(scores_by_question) != len(judged_rows):
                raise ValueError("Judge result count mismatch")
            for row, judge_scores in zip(judged_rows, scores_by_question, strict=True):
                row["judge"] = judge_scores
        except Exception as error:
            for row in judged_rows:
                row["judge_error"] = type(error).__name__
    recalls = [row["retrieval"]["recall"] for _, row in rows if row.get("retrieval") is not None]
    judge_values: dict[str, list[float]] = {}
    for _, row in rows:
        for name, score in row.get("judge", {}).items():
            if score is not None:
                judge_values.setdefault(name, []).append(score)
    summary = {
        **asdict(summarize_run(latencies, [None] * len(latencies))),
        "questions": len(rows),
        "successful": len(latencies),
        "failed": len(rows) - len(latencies),
        "reranked_queries": sum(row.get("rerank_applied", False) for _, row in rows),
        "judge_requested": len(samples),
        "judge_scored": sum(
            any(value is not None for value in row.get("judge", {}).values()) for _, row in rows
        ),
        "recall_at_5": mean(recalls) if recalls else None,
        "judge_metrics": {
            name: {"mean": mean(values), "count": len(values)}
            for name, values in judge_values.items()
        },
        "abstention": asdict(abstention_metrics(labels, decisions)) if mode == "full" else None,
    }
    with Session(get_engine()) as session, session.begin():
        run = EvalRun(config=config, summary=summary)
        session.add(run)
        session.flush()
        run_id = run.id
        session.add_all(
            EvalResult(run_id=run_id, question_id=question_id, metrics=row)
            for question_id, row in rows
        )
    print(json.dumps({"run_id": str(run_id), **summary}))
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["lexical", "full"], default="lexical")
    parser.add_argument(
        "--profile",
        choices=["production", "dense", "hybrid", "rerank", "gate"],
        default="production",
    )
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--judge-factory", help="Local module:function returning judge and embeddings"
    )
    parser.add_argument("--judge-model", help="Model label saved in evaluation metadata")
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or args.final_test):
        parser.error("Use a positive limit on development runs only")
    if args.judge_factory and (args.mode != "full" or not args.judge_model):
        parser.error("--judge-factory requires --mode full and --judge-model")
    url = os.environ.get("EVAL_DATABASE_URL", "")
    name = make_url(url).database if url else None
    if not name or not name.startswith("eval_"):
        parser.error("EVAL_DATABASE_URL must point to a dedicated eval_* database")
    os.environ["DATABASE_URL"] = url
    get_settings.cache_clear()
    get_engine.cache_clear()
    judge = embeddings = None
    if args.judge_factory:
        module, separator, factory = args.judge_factory.partition(":")
        if not separator or not module or not factory:
            parser.error("--judge-factory must use module:function")
        judge, embeddings = getattr(import_module(module), factory)()
        if judge is None or embeddings is None:
            parser.error("Judge factory must return both clients")
    run_evaluation(
        args.mode,
        "test" if args.final_test else "dev",
        args.limit,
        judge=judge,
        judge_embeddings=embeddings,
        judge_model=args.judge_model,
        profile=args.profile,
    )


if __name__ == "__main__":
    main()
