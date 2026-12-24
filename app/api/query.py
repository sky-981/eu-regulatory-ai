from urllib.error import URLError
from uuid import UUID

from fastapi import APIRouter, HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.escalation import REVIEW_MESSAGE, should_escalate
from app.db.models import Answer, Conversation, Query
from app.db.session import get_engine
from app.generation.answer import (
    PROMPT_VERSION,
    AnswerClaim,
    GroundedAnswer,
    InvalidAnswerError,
    generate_answer,
)
from app.generation.evidence import EVIDENCE_VERSION, assess_evidence
from app.generation.llm_client import LLMConfigurationError, LLMRequestError
from app.ingestion.embed import MODEL
from app.retrieval.dense import dense_search
from app.retrieval.hybrid import HYBRID_LIMIT, RRF_K, HybridHit, RankedHit, hybrid_search
from app.retrieval.rerank import MODEL as RERANK_MODEL
from app.retrieval.rerank import rerank
from app.retrieval.rewrite import HISTORY_LIMIT, REWRITE_VERSION, needs_rewrite, rewrite_question

router = APIRouter()
TOP_K = 5


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: UUID | None = None

    @field_validator("question", mode="before")
    @classmethod
    def trim_question(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class QueryResponse(BaseModel):
    query_id: UUID
    conversation_id: UUID
    answer: str
    abstained: bool
    escalated: bool
    claims: list[AnswerClaim]


@router.post("/api/query")
def ask(request: QueryRequest) -> QueryResponse:
    return answer_query(request)


def answer_query(request: QueryRequest, *, profile: str = "production") -> QueryResponse:
    engine = get_engine()
    history: list[str] = []
    if request.conversation_id is not None:
        with Session(engine) as session:
            if session.get(Conversation, request.conversation_id) is None:
                raise HTTPException(404, "Conversation not found")
            if needs_rewrite(request.question):
                recent = session.scalars(
                    select(Query.question)
                    .where(Query.conversation_id == request.conversation_id)
                    .order_by(Query.created_at.desc(), Query.id)
                    .limit(HISTORY_LIMIT)
                ).all()
                history = list(reversed(recent))

    question = rewrite_question(request.question, history)
    settings = get_settings()
    threshold = settings.dense_min_similarity
    rerank_enabled = (
        settings.rerank_enabled if profile == "production" else profile in {"rerank", "gate"}
    )
    gate_enabled = profile in {"production", "gate"}
    try:
        if profile == "dense":
            hits = [
                HybridHit(hit.chunk, hit.filename, 0.0, RankedHit(rank, hit.score), None)
                for rank, hit in enumerate(dense_search(question, HYBRID_LIMIT), start=1)
            ]
        else:
            hits = hybrid_search(question)
        ranked = rerank(question, hits) if rerank_enabled else [(hit, None) for hit in hits]
        rerank_scores = {hit.chunk.id: score for hit, score in ranked if score is not None}
        rerank_ranks = (
            {hit.chunk.id: rank for rank, (hit, _) in enumerate(ranked, start=1)}
            if rerank_scores
            else {}
        )
        evidence = [
            hit
            for hit, _ in ranked
            if (hit.dense is not None and hit.dense.score >= threshold)
            or (hit.lexical is not None and hit.lexical.score > 0)
        ][:TOP_K]
        result = generate_answer(question, evidence) if evidence else GroundedAnswer([])
    except InvalidAnswerError:
        raise HTTPException(502, "Model returned invalid citations or answer format") from None
    except (LLMConfigurationError, LLMRequestError, URLError, TimeoutError, ValueError):
        raise HTTPException(503, "Answer service temporarily unavailable") from None

    assessment = assess_evidence(ranked, evidence, result)
    escalated = gate_enabled and should_escalate(
        assessment.strength, settings.evidence_min_strength
    )
    claims = [] if escalated else result.claims
    answer_text = REVIEW_MESSAGE if escalated else result.text
    abstained = escalated or result.abstained
    with Session(engine) as session, session.begin():
        conversation_id = request.conversation_id
        if conversation_id is None:
            conversation = Conversation()
            session.add(conversation)
            session.flush()
            conversation_id = conversation.id
        query = Query(
            conversation_id=conversation_id,
            question=request.question,
            rewritten_question=question if question != request.question else None,
            prompt_version=PROMPT_VERSION,
            evidence_strength=assessment.strength,
            citation_support=assessment.citation_support,
            escalated=escalated,
            pipeline_config={
                "version": "hybrid-v4",
                "evidence_version": EVIDENCE_VERSION,
                "rewrite_version": REWRITE_VERSION,
                "generation_model": settings.llm_model,
                "embedding_model": MODEL,
                "top_k": TOP_K,
                "hybrid_limit": HYBRID_LIMIT,
                "rrf_k": RRF_K,
                "min_similarity": threshold,
                "min_evidence_strength": settings.evidence_min_strength,
                "rerank_model": RERANK_MODEL if rerank_enabled else None,
                "rerank_applied": bool(rerank_scores),
                "profile": profile,
                "evidence_gate_enabled": gate_enabled,
            },
            evidence_signals=[
                {
                    "chunk_id": str(hit.chunk.id),
                    "rank": rank,
                    "rrf_score": hit.score,
                    "dense_rank": hit.dense.rank if hit.dense else None,
                    "cosine_similarity": hit.dense.score if hit.dense else None,
                    "lexical_rank": hit.lexical.rank if hit.lexical else None,
                    "lexical_score": hit.lexical.score if hit.lexical else None,
                    "rerank_score": rerank_scores.get(hit.chunk.id),
                    "rerank_rank": rerank_ranks.get(hit.chunk.id),
                    "used_for_answer": hit in evidence,
                }
                for rank, hit in enumerate(hits, start=1)
            ],
        )
        session.add(query)
        session.flush()
        session.add(
            Answer(
                query_id=query.id,
                text=answer_text,
                abstained=abstained,
                claims=jsonable_encoder(claims),
            )
        )
        return QueryResponse(
            query_id=query.id,
            conversation_id=conversation_id,
            answer=answer_text,
            abstained=abstained,
            escalated=escalated,
            claims=claims,
        )
