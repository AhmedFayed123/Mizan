import pytest
from mizan.metrics import evaluate_retrieval


def test_evaluate_retrieval_averages_metrics():
    results = {
        "q1": ["doc1", "doc2"],
        "q2": ["doc3", "doc4"],
    }

    qrels = {
        "q1": {"doc2"},
        "q2": {"doc5"},
    }

    evaluation = evaluate_retrieval(results, qrels, k=2)

    assert evaluation["num_queries"] == 2
    assert evaluation["recall@2"] == pytest.approx(0.5)
    assert evaluation["mrr@2"] == pytest.approx(0.25)
    assert evaluation["ndcg@2"] == pytest.approx(
        1 / (2 * __import__("math").log2(3))
    )


def test_evaluate_retrieval_handles_missing_results():
    qrels = {
        "q1": {"doc1"},
        "q2": {"doc2"},
    }

    evaluation = evaluate_retrieval(
        retrieval_results={"q1": ["doc1"]},
        qrels=qrels,
        k=5,
    )

    assert evaluation["recall@5"] == pytest.approx(0.5)
    assert evaluation["mrr@5"] == pytest.approx(0.5)


def test_evaluate_retrieval_rejects_empty_qrels():
    with pytest.raises(ValueError):
        evaluate_retrieval(
            retrieval_results={},
            qrels={},
            k=5,
        )
