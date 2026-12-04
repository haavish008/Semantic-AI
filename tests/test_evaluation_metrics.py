
import pytest

from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    mean_reciprocal_rank,
    ndcg_at_k,
    evaluate_retrieval,
)


def test_precision_at_k():
    retrieved = ["A", "B", "C", "D", "E"]
    relevant = {"A", "C", "F"}

    assert precision_at_k(retrieved, relevant, 5) == 0.4


def test_recall_at_k():
    retrieved = ["A", "B", "C"]
    relevant = {"A", "C", "F"}

    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)


def test_reciprocal_rank():
    retrieved = ["A", "B", "C"]
    relevant = {"C"}

    assert reciprocal_rank(retrieved, relevant) == pytest.approx(1 / 3)


def test_mean_reciprocal_rank():
    rankings = [
        ["A", "B", "C"],
        ["D", "E", "F"],
    ]

    relevance_sets = [
        {"A"},
        {"F"},
    ]

    assert mean_reciprocal_rank(
        rankings,
        relevance_sets,
    ) == pytest.approx((1 + 1 / 3) / 2)


def test_ndcg_perfect_ranking():
    retrieved = ["A", "B", "C"]
    relevant = {"A", "B"}

    assert ndcg_at_k(retrieved, relevant, 3) == pytest.approx(1.0)


def test_empty_retrieval():
    assert precision_at_k([], {"A"}, 5) == 0.0
    assert recall_at_k([], {"A"}, 5) == 0.0
    assert reciprocal_rank([], {"A"}) == 0.0


def test_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k(["A"], {"A"}, 0)


def test_combined_metrics():
    result = evaluate_retrieval(
        ["A", "B", "C"],
        {"A", "C"},
        3,
    )

    assert result["precision_at_k"] == pytest.approx(2 / 3)
    assert result["recall_at_k"] == 1.0
    assert result["mrr"] == 1.0
    assert result["ndcg_at_k"] > 0.0
