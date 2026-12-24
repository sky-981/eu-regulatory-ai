from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, log2
from statistics import mean, quantiles


@dataclass(frozen=True)
class Locator:
    document: str
    kind: str
    start: int
    end: int
    section: str | None = None

    def overlaps(self, expected: "Locator") -> bool:
        return (
            self.document == expected.document
            and self.kind == expected.kind
            and (expected.section is None or self.section == expected.section)
            and self.start <= expected.end
            and expected.start <= self.end
        )


@dataclass(frozen=True)
class RetrievalMetrics:
    recall: float
    reciprocal_rank: float
    source_ndcg: float


def retrieval_metrics(
    retrieved: Sequence[Locator], expected: Sequence[Locator], k: int
) -> RetrievalMetrics | None:
    if k < 1:
        raise ValueError("k must be positive")
    targets = set(expected)
    if not targets:
        return None

    found: set[Locator] = set()
    discounted_gain = 0.0
    reciprocal_rank = 0.0
    for rank, locator in enumerate(retrieved[:k], start=1):
        matches = {target for target in targets - found if locator.overlaps(target)}
        if matches:
            if not found:
                reciprocal_rank = 1 / rank
            # Repeated chunks must not receive credit for the same source twice.
            discounted_gain += len(matches) / log2(rank + 1)
            found.update(matches)

    # Each expected source may be covered by the same chunk.
    return RetrievalMetrics(
        recall=len(found) / len(targets),
        reciprocal_rank=reciprocal_rank,
        source_ndcg=discounted_gain / len(targets),
    )


@dataclass(frozen=True)
class CitationMetrics:
    precision: float
    recall: float | None


def citation_metrics(cited: Sequence[Locator], expected: Sequence[Locator]) -> CitationMetrics:
    citations = set(cited)
    targets = set(expected)
    matched = sum(any(citation.overlaps(target) for target in targets) for citation in citations)
    covered = sum(any(citation.overlaps(target) for citation in citations) for target in targets)
    return CitationMetrics(
        precision=matched / len(citations) if citations else 0.0,
        recall=covered / len(targets) if targets else None,
    )


@dataclass(frozen=True)
class AbstentionMetrics:
    precision: float | None
    recall: float | None
    coverage: float | None


def abstention_metrics(answerable: Sequence[bool], abstained: Sequence[bool]) -> AbstentionMetrics:
    pairs = list(zip(answerable, abstained, strict=True))
    correct = sum(not can_answer and refused for can_answer, refused in pairs)
    refused = sum(abstained)
    unanswerable = len(pairs) - sum(answerable)
    return AbstentionMetrics(
        precision=correct / refused if refused else None,
        recall=correct / unanswerable if unanswerable else None,
        coverage=(len(pairs) - refused) / len(pairs) if pairs else None,
    )


@dataclass(frozen=True)
class RunMetrics:
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    mean_cost_usd: float | None
    priced_queries: int


def summarize_run(latency_ms: Sequence[float], costs_usd: Sequence[float | None]) -> RunMetrics:
    if len(latency_ms) != len(costs_usd):
        raise ValueError("Expected one cost entry per query")
    priced = [cost for cost in costs_usd if cost is not None]
    if any(not isfinite(value) or value < 0 for value in [*latency_ms, *priced]):
        raise ValueError("Latency and cost must be finite and nonnegative")
    p50: float | None
    p95: float | None
    if len(latency_ms) > 1:
        percentiles = quantiles(latency_ms, n=100, method="inclusive")
        p50, p95 = percentiles[49], percentiles[94]
    else:
        p50 = p95 = latency_ms[0] if latency_ms else None
    return RunMetrics(p50, p95, mean(priced) if priced else None, len(priced))
