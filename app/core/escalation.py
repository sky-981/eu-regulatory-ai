REVIEW_MESSAGE = "Not enough evidence. Flagged for human review."


def should_escalate(evidence_strength: float, threshold: float) -> bool:
    return evidence_strength <= 0.0 or evidence_strength < threshold
