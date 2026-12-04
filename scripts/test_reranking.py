
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings.embedding_service import EmbeddingService
from src.vector_store.faiss_store import FAISSVectorStore
from src.retrieval.hybrid_search import HybridSearch
from src.reranking.reranker import DocumentReranker


MODEL_DIR = PROJECT_ROOT / "storage/embeddings/bge"
INDEX_DIR = PROJECT_ROOT / "storage/faiss/bge"


def main():
    metadata_file = MODEL_DIR / "metadata.json"

    chunks = json.loads(
        metadata_file.read_text(encoding="utf-8")
    )["chunks"]

    print("Loading FAISS index...")
    vector_store = FAISSVectorStore.load(INDEX_DIR)

    print("Loading embedding model...")
    embedding_service = EmbeddingService(
        model_name="bge",
        batch_size=1,
    )

    print("Loading hybrid retrieval...")
    hybrid = HybridSearch(
        chunks=chunks,
        vector_store=vector_store,
        embedding_service=embedding_service,
    )

    print("Loading cross-encoder reranker...")
    reranker = DocumentReranker(batch_size=8)

    print("\nSEMANTICAI — RERANKING TEST")
    print("=" * 55)

    while True:
        query = input(
            "\nEnter query (or type 'exit' to quit): "
        ).strip()

        if query.lower() == "exit":
            print("Reranking session ended.")
            break

        if not query:
            print("Please enter a query.")
            continue

        # Retrieve more candidates before reranking.
        candidates = hybrid.search(
            query=query,
            top_k=10,
            candidate_k=10,
        )

        print("\nHYBRID RESULTS")
        for rank, result in enumerate(candidates, start=1):
            print(
                f"{rank}. {result['metadata']['chunk_id']} "
                f"(RRF: {result['rrf_score']:.5f})"
            )

        # Rerank the candidates using query-passage relevance.
        reranked = reranker.rerank(
            query=query,
            candidates=candidates,
            top_k=3,
        )

        print("\nCROSS-ENCODER RERANKED RESULTS")
        print("=" * 55)

        for rank, result in enumerate(reranked, start=1):
            chunk = result["metadata"]

            print(f"\nRank: {rank}")
            print(
                f"Reranker score: "
                f"{result['reranker_score']:.4f}"
            )
            print(f"RRF score: {result['rrf_score']:.5f}")
            print(f"Document: {chunk['filename']}")
            print(f"Chunk ID: {chunk['chunk_id']}")
            print(f"Text: {chunk['text']}")
            print("-" * 55)


if __name__ == "__main__":
    main()
