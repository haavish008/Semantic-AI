
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings.embedding_service import EmbeddingService
from src.vector_store.faiss_store import FAISSVectorStore


INDEX_DIR = PROJECT_ROOT / "storage/faiss/bge"


def main():
    store = FAISSVectorStore.load(INDEX_DIR)

    # Load BGE model to encode the search query.
    service = EmbeddingService(model_name="bge", batch_size=1)

    print("\nSEMANTIC DOCUMENT SEARCH")
    print("=" * 45)

    query = input("\nEnter your search query: ").strip()

    if not query:
        print("Please enter a non-empty query.")
        return

    # BGE retrieval instruction for queries.
    formatted_query = (
        "Represent this sentence for searching relevant passages: "
        + query
    )

    query_vector = service.generate_embeddings([formatted_query])

    results = store.search(query_vector, top_k=3)

    print("\nSEARCH RESULTS")
    print("=" * 45)

    for rank, result in enumerate(results, start=1):
        chunk = result["metadata"]

        print(f"\nRank: {rank}")
        print(f"Similarity: {result['score']:.4f}")
        print(f"Document: {chunk['filename']}")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Page: {chunk['page_number']}")
        print(f"Text: {chunk['text']}")
        print("-" * 45)


if __name__ == "__main__":
    main()
