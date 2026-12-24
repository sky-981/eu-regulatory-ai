import pytest

from app.eval.custom_metrics import (
    Locator,
    abstention_metrics,
    citation_metrics,
    retrieval_metrics,
    summarize_run,
)


def test_metrics_for_a_two_source_question() -> None:
    first = Locator("report.pdf", "page", 2, 2)
    second = Locator("policy.docx", "paragraph", 4, 4, "Reporting")
    matching_chunk = Locator("report.pdf", "page", 1, 3)
    wrong_section = Locator("policy.docx", "paragraph", 4, 4, "Exceptions")
    hits = [wrong_section, matching_chunk, first, second]
    expected = [first, second]

    scores = retrieval_metrics(hits, expected, k=3)
    assert scores is not None
    assert scores.recall == 0.5
    assert scores.reciprocal_rank == 0.5
    assert scores.source_ndcg == pytest.approx(1 / (2 * 1.5849625))
    assert retrieval_metrics(hits, [], k=3) is None

    citations = citation_metrics([matching_chunk, wrong_section, matching_chunk], expected)
    assert citations.precision == 0.5
    assert citations.recall == 0.5


def test_abstention_treats_no_answer_as_positive_class() -> None:
    scores = abstention_metrics([True, False, False, True], [False, True, False, True])
    assert (scores.precision, scores.recall, scores.coverage) == (0.5, 0.5, 0.5)


def test_run_summary_counts_only_known_costs() -> None:
    summary = summarize_run([100, 200, 300], [0.01, None, 0.0])
    assert summary.latency_p50_ms == 200
    assert summary.latency_p95_ms == 290
    assert summary.mean_cost_usd == 0.005
    assert summary.priced_queries == 2
    assert summarize_run([50], [None]).mean_cost_usd is None
    with pytest.raises(ValueError):
        summarize_run([50], [])
