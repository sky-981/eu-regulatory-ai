from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.eval.ragas_metrics import JudgeSample, evaluate_answers


def test_judge_batches_and_preserves_missing_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    evaluate = Mock(
        side_effect=[
            SimpleNamespace(scores=[{"faithfulness": 1.0}, {"faithfulness": float("nan")}]),
            SimpleNamespace(scores=[{"faithfulness": 0.5}]),
        ]
    )
    metric = Mock()
    modules = {
        "ragas": SimpleNamespace(
            evaluate=evaluate, EvaluationDataset=SimpleNamespace(from_list=list)
        ),
        "ragas.metrics": SimpleNamespace(
            Faithfulness=metric,
            ResponseRelevancy=metric,
            LLMContextPrecisionWithReference=metric,
            LLMContextRecall=metric,
        ),
        "ragas.run_config": SimpleNamespace(RunConfig=dict),
    }
    monkeypatch.setattr("app.eval.ragas_metrics.import_module", modules.__getitem__)
    sample = JudgeSample("When is it due?", "June", ["Due in June"], "June")
    judge, embeddings = object(), object()
    result = evaluate_answers([sample] * 3, judge=judge, embeddings=embeddings, batch_size=2)

    assert result == [{"faithfulness": 1.0}, {"faithfulness": None}, {"faithfulness": 0.5}]
    assert [len(call.args[0]) for call in evaluate.call_args_list] == [2, 1]
    assert evaluate.call_args.kwargs["llm"] is judge
    assert evaluate.call_args.kwargs["embeddings"] is embeddings
    assert evaluate.call_args.kwargs["run_config"]["max_retries"] == 3
