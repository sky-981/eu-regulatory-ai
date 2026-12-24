import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from importlib import import_module
from typing import Any


@dataclass(frozen=True)
class JudgeSample:
    user_input: str
    response: str
    retrieved_contexts: list[str]
    reference: str


def evaluate_answers(
    samples: Sequence[JudgeSample],
    *,
    judge: Any,
    embeddings: Any,
    batch_size: int = 5,
) -> list[dict[str, float | None]]:
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if judge is None or embeddings is None:
        raise ValueError("Pass an explicit RAGAS judge and embedding client")
    if not samples:
        return []

    ragas = import_module("ragas")
    metrics = import_module("ragas.metrics")
    run_config = import_module("ragas.run_config").RunConfig(
        max_workers=2,
        timeout=60,
        max_retries=3,
        max_wait=15,
    )
    scorers = [
        metrics.Faithfulness(),
        metrics.ResponseRelevancy(),
        metrics.LLMContextPrecisionWithReference(),
        metrics.LLMContextRecall(),
    ]
    scores: list[dict[str, float | None]] = []
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        dataset = ragas.EvaluationDataset.from_list([asdict(sample) for sample in batch])
        result = ragas.evaluate(
            dataset,
            metrics=scorers,
            llm=judge,
            embeddings=embeddings,
            run_config=run_config,
            raise_exceptions=False,
            show_progress=False,
        )
        for row in result.scores:
            scores.append(
                {
                    name: float(value) if value is not None and math.isfinite(value) else None
                    for name, value in row.items()
                }
            )
    return scores
