
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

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

OUTPUT_PATH = OUTPUT_DIR / "evaluation_results.json"

TOP_K = 5


def load_evaluation_dataset():
    """Load evaluation queries and relevance labels."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not dataset.get("queries"):
        raise ValueError("Evaluation dataset contains no queries.")

    return dataset


def run_evaluation():
    """Evaluate the SemanticAI retrieval pipeline."""

    print("\n" + "=" * 60)
    print("SEMANTICAI RETRIEVAL EVALUATION")
    print("=" * 60)

    dataset = load_evaluation_dataset()
    queries = dataset["queries"]

    print(f"\nEvaluation queries: {len(queries)}")
    print(f"Retrieval cutoff: {TOP_K}")

    print("\nInitializing SemanticAI engine...")
    engine = SemanticAIEngine()

    print("SemanticAI engine initialized.")

    query_results = []
    all_rankings = []
    all_relevance_sets = []
    latencies = []

    for index, item in enumerate(queries, start=1):
        query_id = item["query_id"]
        query = item["query"]

        relevant_ids = set(item["relevant_chunk_ids"])

        print("\n" + "-" * 60)
        print(f"Query {index}/{len(queries)}: {query_id}")
        print("Question:", query)

        start_time = time.perf_counter()

        results = engine.search(
            query=query,
            top_k=TOP_K,
        )

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        retrieved_ids = [
            result["chunk_id"]
            for result in results
        ]

        metrics = evaluate_retrieval(
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_ids,
            k=TOP_K,
        )

        latencies.append(elapsed_ms)
        all_rankings.append(retrieved_ids)
        all_relevance_sets.append(relevant_ids)

        result_item = {
            "query_id": query_id,
            "query": query,
            "retrieved_chunk_ids": retrieved_ids,
            "relevant_chunk_ids": sorted(relevant_ids),
            "retrieved_count": len(retrieved_ids),
            "latency_ms": round(elapsed_ms, 3),
            "metrics": {
                key: round(value, 4)
                for key, value in metrics.items()
            },
        }

        query_results.append(result_item)

        print("Retrieved chunks:", len(retrieved_ids))
        print(f"Latency: {elapsed_ms:.2f} ms")
        print(f"Precision@{TOP_K}: {metrics['precision_at_k']:.4f}")
        print(f"Recall@{TOP_K}: {metrics['recall_at_k']:.4f}")
        print(f"MRR: {metrics['mrr']:.4f}")
        print(f"NDCG@{TOP_K}: {metrics['ndcg_at_k']:.4f}")

    metric_names = [
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "ndcg_at_k",
    ]

    average_metrics = {
        metric: round(
            mean(
                item["metrics"][metric]
                for item in query_results
            ),
            4,
        )
        for metric in metric_names
    }

    average_latency = round(mean(latencies), 3)

    report = {
        "project": "SemanticAI",
        "evaluation_type": "Final hybrid retrieval and reranking pipeline",
        "dataset": dataset.get("dataset_name"),
        "evaluation_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_queries": len(queries),
        "top_k": TOP_K,
        "average_metrics": average_metrics,
        "performance": {
            "average_latency_ms": average_latency,
            "minimum_latency_ms": round(min(latencies), 3),
            "maximum_latency_ms": round(max(latencies), 3),
        },
        "query_results": query_results,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 60)

    for metric, value in average_metrics.items():
        print(f"{metric}: {value:.4f}")

    print(f"\nAverage latency: {average_latency:.3f} ms")
    print(f"Minimum latency: {min(latencies):.3f} ms")
    print(f"Maximum latency: {max(latencies):.3f} ms")

    print("\nEvaluation report saved:")
    print(OUTPUT_PATH)

    print("\nEvaluation completed successfully.")

    return report


if __name__ == "__main__":
    run_evaluation()
