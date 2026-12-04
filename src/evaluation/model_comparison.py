
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from backend.app.services.semanticai_engine import SemanticAIEngine
from src.evaluation.metrics import evaluate_retrieval


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "evaluation_dataset.json"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "evaluation"
OUTPUT_PATH = OUTPUT_DIR / "model_comparison.json"

TOP_K = 5
CANDIDATE_K = 10
RRF_K = 60


def load_dataset():
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    queries = dataset.get("queries", [])

    if not queries:
        raise ValueError("No evaluation queries found.")

    return dataset


def calculate_average(results):
    metric_names = [
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "ndcg_at_k",
    ]

    return {
        metric: round(
            mean(item["metrics"][metric] for item in results),
            4,
        )
        for metric in metric_names
    }


def fuse_query_results(query_results):
    """Merge results from multiple queries using RRF."""

    fused_scores = {}
    details = {}

    for results in query_results:
        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0)
                + 1.0 / (RRF_K + rank)
            )

            if chunk_id not in details:
                details[chunk_id] = result.copy()

    ranked_ids = sorted(
        fused_scores,
        key=lambda chunk_id: fused_scores[chunk_id],
        reverse=True,
    )

    candidates = []

    for chunk_id in ranked_ids:
        item = details[chunk_id].copy()
        item["multi_query_score"] = fused_scores[chunk_id]
        candidates.append(item)

    return candidates


def evaluate_system(engine, queries):
    baseline_results = []
    advanced_results = []

    baseline_latencies = []
    advanced_rewrite_latencies = []
    advanced_retrieval_latencies = []
    advanced_reranking_latencies = []
    advanced_total_latencies = []

    for index, item in enumerate(queries, start=1):
        query_id = item["query_id"]
        query = item["query"]
        relevant_ids = set(item["relevant_chunk_ids"])

        print("\n" + "=" * 65)
        print(f"Query {index}/{len(queries)}: {query_id}")
        print(query)

        # -----------------------------------------
        # SYSTEM A: HYBRID + RERANKING
        # -----------------------------------------

        baseline_start = time.perf_counter()

        candidates = engine.hybrid.search(
            query=query,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
        )

        baseline_retrieval_end = time.perf_counter()

        baseline_ranked = engine.reranker.rerank(
            query=query,
            candidates=candidates,
            top_k=TOP_K,
        )

        baseline_end = time.perf_counter()

        baseline_retrieval_ms = (
            baseline_retrieval_end - baseline_start
        ) * 1000

        baseline_reranking_ms = (
            baseline_end - baseline_retrieval_end
        ) * 1000

        baseline_total_ms = (
            baseline_end - baseline_start
        ) * 1000

        baseline_ids = [
            result["chunk_id"]
            for result in baseline_ranked
        ]

        baseline_metrics = evaluate_retrieval(
            retrieved_ids=baseline_ids,
            relevant_ids=relevant_ids,
            k=TOP_K,
        )

        baseline_latencies.append(baseline_total_ms)

        baseline_results.append({
            "query_id": query_id,
            "query": query,
            "retrieved_chunk_ids": baseline_ids,
            "metrics": baseline_metrics,
            "retrieval_latency_ms": round(
                baseline_retrieval_ms, 3
            ),
            "reranking_latency_ms": round(
                baseline_reranking_ms, 3
            ),
            "total_latency_ms": round(
                baseline_total_ms, 3
            ),
        })

        # -----------------------------------------
        # SYSTEM B: MULTI-QUERY + RERANKING
        # -----------------------------------------

        advanced_start = time.perf_counter()

        rewrite_start = time.perf_counter()

        rewritten_queries = engine.query_rewriter.rewrite(
            query
        )

        rewrite_end = time.perf_counter()

        rewrite_ms = (
            rewrite_end - rewrite_start
        ) * 1000

        retrieval_start = time.perf_counter()

        query_result_sets = []

        for rewritten_query in rewritten_queries:
            results = engine.hybrid.search(
                query=rewritten_query,
                top_k=CANDIDATE_K,
                candidate_k=CANDIDATE_K,
            )

            query_result_sets.append(results)

        advanced_candidates = fuse_query_results(
            query_result_sets
        )

        retrieval_end = time.perf_counter()

        retrieval_ms = (
            retrieval_end - retrieval_start
        ) * 1000

        reranking_start = time.perf_counter()

        advanced_ranked = engine.reranker.rerank(
            query=query,
            candidates=advanced_candidates,
            top_k=TOP_K,
        )

        advanced_end = time.perf_counter()

        reranking_ms = (
            advanced_end - reranking_start
        ) * 1000

        total_ms = (
            advanced_end - advanced_start
        ) * 1000

        advanced_ids = [
            result["chunk_id"]
            for result in advanced_ranked
        ]

        advanced_metrics = evaluate_retrieval(
            retrieved_ids=advanced_ids,
            relevant_ids=relevant_ids,
            k=TOP_K,
        )

        advanced_rewrite_latencies.append(rewrite_ms)
        advanced_retrieval_latencies.append(retrieval_ms)
        advanced_reranking_latencies.append(reranking_ms)
        advanced_total_latencies.append(total_ms)

        advanced_results.append({
            "query_id": query_id,
            "query": query,
            "rewritten_queries": rewritten_queries,
            "retrieved_chunk_ids": advanced_ids,
            "metrics": advanced_metrics,
            "rewrite_latency_ms": round(rewrite_ms, 3),
            "retrieval_latency_ms": round(retrieval_ms, 3),
            "reranking_latency_ms": round(reranking_ms, 3),
            "total_latency_ms": round(total_ms, 3),
        })

        print("\nBaseline metrics:", baseline_metrics)
        print(f"Baseline latency: {baseline_total_ms:.2f} ms")

        print("\nAdvanced metrics:", advanced_metrics)
        print("Rewritten queries:", len(rewritten_queries))
        print(f"Rewrite latency: {rewrite_ms:.2f} ms")
        print(f"Retrieval latency: {retrieval_ms:.2f} ms")
        print(f"Reranking latency: {reranking_ms:.2f} ms")
        print(f"Total latency: {total_ms:.2f} ms")

    return {
        "hybrid_reranked": {
            "query_results": baseline_results,
            "average_metrics": calculate_average(
                baseline_results
            ),
            "average_total_latency_ms": round(
                mean(baseline_latencies), 3
            ),
        },
        "multi_query_reranked": {
            "query_results": advanced_results,
            "average_metrics": calculate_average(
                advanced_results
            ),
            "average_rewrite_latency_ms": round(
                mean(advanced_rewrite_latencies), 3
            ),
            "average_retrieval_latency_ms": round(
                mean(advanced_retrieval_latencies), 3
            ),
            "average_reranking_latency_ms": round(
                mean(advanced_reranking_latencies), 3
            ),
            "average_total_latency_ms": round(
                mean(advanced_total_latencies), 3
            ),
        },
    }


def run_comparison():
    print("\n" + "=" * 65)
    print("SEMANTICAI: BASELINE VS MULTI-QUERY EVALUATION")
    print("=" * 65)

    dataset = load_dataset()
    queries = dataset["queries"]

    print(f"Dataset: {dataset.get('dataset_name')}")
    print(f"Total queries: {len(queries)}")
    print(f"Candidate K: {CANDIDATE_K}")
    print(f"Evaluation K: {TOP_K}")

    print("\nInitializing SemanticAI engine...")
    engine = SemanticAIEngine()

    comparison = evaluate_system(engine, queries)

    report = {
        "project": "SemanticAI",
        "evaluation_type": (
            "Hybrid Reranking vs Multi-Query Hybrid Reranking"
        ),
        "dataset": dataset.get("dataset_name"),
        "evaluation_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_queries": len(queries),
        "candidate_k": CANDIDATE_K,
        "top_k": TOP_K,
        "systems": comparison,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    baseline = comparison["hybrid_reranked"]
    advanced = comparison["multi_query_reranked"]

    print("\n" + "=" * 85)
    print("FINAL COMPARISON")
    print("=" * 85)

    print(
        f"{'Metric':<28}"
        f"{'Baseline':>18}"
        f"{'Multi-Query':>20}"
    )

    print("-" * 70)

    for metric in [
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "ndcg_at_k",
    ]:
        print(
            f"{metric:<28}"
            f"{baseline['average_metrics'][metric]:>18.4f}"
            f"{advanced['average_metrics'][metric]:>20.4f}"
        )

    print("-" * 70)

    print(
        f"{'Total latency (ms)':<28}"
        f"{baseline['average_total_latency_ms']:>18.3f}"
        f"{advanced['average_total_latency_ms']:>20.3f}"
    )

    print("\nAdvanced pipeline latency breakdown:")
    print(
        "Query rewriting:",
        advanced["average_rewrite_latency_ms"],
        "ms",
    )
    print(
        "Retrieval:",
        advanced["average_retrieval_latency_ms"],
        "ms",
    )
    print(
        "Reranking:",
        advanced["average_reranking_latency_ms"],
        "ms",
    )

    print("\nReport saved to:")
    print(OUTPUT_PATH)

    return report


if __name__ == "__main__":
    run_comparison()
