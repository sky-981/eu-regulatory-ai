from uuid import uuid4

import pytest

from app.db.models import Chunk
from app.generation.answer import AnswerClaim, Citation, GroundedAnswer
from app.generation.evidence import assess_evidence
from app.retrieval.hybrid import HybridHit, RankedHit


def test_evidence_strength_uses_the_weakest_cited_claim() -> None:
    document_id = uuid4()
    strong = HybridHit(Chunk(id=uuid4()), "rules.pdf", 0.03, RankedHit(1, 0.9), RankedHit(1, 2.0))
    weak = HybridHit(Chunk(id=uuid4()), "rules.pdf", 0.01, RankedHit(2, 0.3), None)
    claims = [
        AnswerClaim(
            "Claim",
            [Citation(hit.chunk.id, document_id, hit.filename, 1, 1, None, "page", "1")],
        )
        for hit in (strong, weak)
    ]
    ranked = [(strong, 8.0), (weak, -2.0)]
    answer = GroundedAnswer(claims)
    assessment = assess_evidence(ranked, [strong, weak], answer)
    assert assessment.citation_support
    assert assessment.strength == pytest.approx((0.3 + 0.5) / 3)
    assert assess_evidence(ranked, [strong, weak], GroundedAnswer([])).strength == 0.0
    unsupported = assess_evidence(ranked, [strong], answer)
    assert not unsupported.citation_support
    assert unsupported.strength == 0.0
