from collections.abc import Sequence
from dataclasses import dataclass

from app.generation.answer import GroundedAnswer
from app.retrieval.hybrid import HybridHit

EVIDENCE_VERSION = "cited-ranks-v1"


@dataclass(frozen=True)
class EvidenceAssessment:
    strength: float
    citation_support: bool


def assess_evidence(
    ranked: Sequence[tuple[HybridHit, float | None]],
    evidence: list[HybridHit],
    answer: GroundedAnswer,
) -> EvidenceAssessment:
    eligible_ids = {hit.chunk.id for hit in evidence}
    passages = {
        hit.chunk.id: (hit, rank if score is not None else None)
        for rank, (hit, score) in enumerate(ranked, start=1)
        if hit.chunk.id in eligible_ids
    }
    claim_strengths = []
    for claim in answer.claims:
        scores = []
        for citation in claim.citations:
            passage = passages.get(citation.chunk_id)
            if passage is None:
                return EvidenceAssessment(0.0, False)
            hit, rerank_rank = passage
            dense = max(0.0, min(1.0, hit.dense.score)) if hit.dense else 0.0
            lexical = 1.0 / hit.lexical.rank if hit.lexical else 0.0
            signals = [dense, lexical]
            if rerank_rank is not None:
                signals.append(1.0 / rerank_rank)
            scores.append(sum(signals) / len(signals))
        if not scores:
            return EvidenceAssessment(0.0, False)
        claim_strengths.append(max(scores))

    # The weakest claim limits the strength of the full answer.
    return EvidenceAssessment(min(claim_strengths, default=0.0), bool(claim_strengths))
