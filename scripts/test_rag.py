
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings.embedding_service import EmbeddingService
from src.vector_store.faiss_store import FAISSVectorStore
from src.retrieval.hybrid_search import HybridSearch
from src.reranking.reranker import DocumentReranker
from src.rag.rag_service import RAGService


MODEL_DIR = PROJECT_ROOT / "storage/embeddings/bge"
INDEX_DIR = PROJECT_ROOT / "storage/faiss/bge"


def main():
    metadata_file = MODEL_DIR / "metadata.json"

    chunks = json.loads(
        metadata_file.read_text(encoding="utf-8")
    )["chunks"]

    print("Loading FAISS index...")
    vector_store = FAISSVectorStore.load(INDEX_DIR)

    print("Loading BGE embedding model...")
    embedding_service = EmbeddingService(
        model_name="bge",
        batch_size=1,
    )

    print("Initializing hybrid retrieval...")
    hybrid = HybridSearch(
        chunks=chunks,
        vector_store=vector_store,
        embedding_service=embedding_service,
    )

    print("Loading cross-encoder reranker...")
    reranker = DocumentReranker(batch_size=8)

    print("Initializing Qwen3 RAG service...")
    rag = RAGService(model_name="qwen3:4b")

    print("\nSEMANTICAI — DOCUMENT INTELLIGENCE")
    print("=" * 60)

    while True:
        query = input(
            "\nAsk a question (or type 'exit' to quit): "
        ).strip()

        if query.lower() == "exit":
            print("RAG session ended.")
            break

        if not query:
            print("Please enter a question.")
            continue

        try:
            print("\nRetrieving relevant passages...")

            candidates = hybrid.search(
                query=query,
                top_k=10,
                candidate_k=10,
            )

            print("Reranking passages...")

            ranked_sources = reranker.rerank(
                query=query,
                candidates=candidates,
                top_k=3,
            )

            print("Generating answer using Qwen3...\n")

            response = rag.generate_answer(
                query=query,
                sources=ranked_sources,
            )

            print("=" * 60)
            print("SEMANTICAI ANSWER")
            print("=" * 60)

            print(response["answer"])

            print("\nSOURCE REFERENCES")
            print("-" * 60)

            for citation in response["citations"]:
                print(f"\n[{citation['source_id']}]")
                print("Document:", citation["filename"])
                print("Page:", citation["page_number"])
                print("Chunk ID:", citation["chunk_id"])
                print("Evidence:", citation["text"])

            print("\nModel:", response["model"])
            print("=" * 60)

        except Exception as exc:
            print(f"\nError: {exc}")


if __name__ == "__main__":
    main()
