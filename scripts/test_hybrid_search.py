
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings.embedding_service import EmbeddingService
from src.vector_store.faiss_store import FAISSVectorStore
from src.retrieval.hybrid_search import HybridSearch


MODEL_DIR = PROJECT_ROOT / "storage/embeddings/bge"
INDEX_DIR = PROJECT_ROOT / "storage/faiss/bge"


def main():
    metadata_file = MODEL_DIR / "metadata.json"

    chunks = json.loads(
        metadata_file.read_text(encoding="utf-8")
    )["chunks"]

    print("Loading FAISS index...")
    vector_store = FAISSVectorStore.load(INDEX_DIR)

    print("Loading BGE model...")
    embedding_service = EmbeddingService(
        model_name="bge",
        batch_size=1,
    )

    hybrid = HybridSearch(
        chunks=chunks,
        vector_store=vector_store,
        embedding_service=embedding_service,
    )

    print("\nHYBRID DOCUMENT SEARCH")
    print("=" * 55)

    while True:
        query = input(
            "\nEnter query (or type 'exit' to quit): "
        ).strip()

        if query.lower() == "exit":
            print("Search session ended.")
            break

        if not query:
            print("Please enter a search query.")
            continue

        results = hybrid.search(
            query=query,
            top_k=3,
            candidate_k=10,
        )

        print("\nHYBRID SEARCH RESULTS")
        print("=" * 55)

        if not results:
            print("No relevant documents found.")
            continue

        for rank, result in enumerate(results, start=1):
            chunk = result["metadata"]

            print(f"\nRank: {rank}")
            print(f"RRF Score: {result['rrf_score']:.5f}")
            print(f"BM25 Score: {result['bm25_score']}")
            print(f"Semantic Score: {result['semantic_score']}")
            print(f"Document: {chunk['filename']}")
            print(f"Chunk ID: {chunk['chunk_id']}")
            print(f"Text: {chunk['text']}")
            print("-" * 55)


if __name__ == "__main__":
    main()
