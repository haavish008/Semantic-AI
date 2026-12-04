
from math import log2
from typing import Sequence


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int = 5,
) -> float:
    """Calculate Precision@K."""

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not relevant_ids:
        return 0.0

    retrieved = list(retrieved_ids[:k])

    if not retrieved:
        return 0.0

    relevant_count = sum(
        1 for chunk_id in retrieved
        if chunk_id in relevant_ids
    )

    return relevant_count / k


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int = 5,
) -> float:
    """Calculate Recall@K."""

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not relevant_ids:
        return 0.0

    retrieved = retrieved_ids[:k]

    relevant_count = sum(
        1 for chunk_id in retrieved
        if chunk_id in relevant_ids
    )

    return relevant_count / len(relevant_ids)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
) -> float:
    """Calculate Reciprocal Rank for one query."""

    if not relevant_ids:
        return 0.0

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(
    rankings: Sequence[Sequence[str]],
    relevance_sets: Sequence[set[str]],
) -> float:
    """Calculate Mean Reciprocal Rank across queries."""

    if len(rankings) != len(relevance_sets):
        raise ValueError(
            "Rankings and relevance sets must have equal lengths."
        )

    if not rankings:
        return 0.0

    scores = [
        reciprocal_rank(ranking, relevant)
        for ranking, relevant in zip(rankings, relevance_sets)
    ]

    return sum(scores) / len(scores)


def dcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int = 5,
) -> float:
    """Calculate Discounted Cumulative Gain."""

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    score = 0.0

    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        relevance = 1 if chunk_id in relevant_ids else 0

        score += relevance / log2(rank + 1)

    return score


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int = 5,
) -> float:
    """Calculate Normalized Discounted Cumulative Gain."""

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not relevant_ids:
        return 0.0

    actual_dcg = dcg_at_k(
        retrieved_ids,
        relevant_ids,
        k,
    )

    ideal_retrieval = list(relevant_ids)[:k]

    ideal_dcg = sum(
        1 / log2(rank + 1)
        for rank in range(1, len(ideal_retrieval) + 1)
    )

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


def evaluate_retrieval(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int = 5,
) -> dict[str, float]:
    """Calculate all retrieval metrics for one query."""

    return {
        "precision_at_k": precision_at_k(
            retrieved_ids, relevant_ids, k
        ),
        "recall_at_k": recall_at_k(
            retrieved_ids, relevant_ids, k
        ),
        "mrr": reciprocal_rank(
            retrieved_ids, relevant_ids
        ),
        "ndcg_at_k": ndcg_at_k(
            retrieved_ids, relevant_ids, k
        ),
    }


def evaluate_multiple_queries(
    rankings: Sequence[Sequence[str]],
    relevance_sets: Sequence[set[str]],
    k: int = 5,
) -> dict[str, float]:
    """Calculate mean retrieval metrics across queries."""

    if len(rankings) != len(relevance_sets):
        raise ValueError(
            "Rankings and relevance sets must have equal lengths."
        )

    if not rankings:
        return {
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "mrr": 0.0,
            "ndcg_at_k": 0.0,
        }

    query_results = [
        evaluate_retrieval(ranking, relevant, k)
        for ranking, relevant in zip(rankings, relevance_sets)
    ]

    return {
        metric: sum(
            result[metric] for result in query_results
        ) / len(query_results)
        for metric in query_results[0]
    }
