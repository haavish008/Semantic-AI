
import re
from typing import Any

from rank_bm25 import BM25Okapi

from src.embeddings.embedding_service import EmbeddingService
from src.vector_store.faiss_store import FAISSVectorStore


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


class HybridSearch:
    """Combine BM25 keyword search and FAISS semantic search using RRF."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        vector_store: FAISSVectorStore,
        embedding_service: EmbeddingService,
        rrf_k: int = 60,
    ):
        if not chunks:
            raise ValueError("No document chunks provided.")

        self.chunks = chunks
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.rrf_k = rrf_k

        tokenized_chunks = [
            tokenize(chunk["text"]) for chunk in chunks
        ]

        self.bm25 = BM25Okapi(tokenized_chunks)

        # Map chunk IDs to metadata for consistent result matching.
        self.chunk_lookup = {
            chunk["chunk_id"]: chunk for chunk in chunks
        }

    def keyword_search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        ranked_indices = scores.argsort()[::-1][:top_k]

        results = []

        for idx in ranked_indices:
            score = float(scores[idx])

            if score <= 0:
                continue

            chunk = self.chunks[int(idx)]

            results.append({
                "chunk_id": chunk["chunk_id"],
                "bm25_score": score,
                "metadata": chunk,
            })

        return results

    def semantic_search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        formatted_query = (
            "Represent this sentence for searching relevant passages: "
            + query
        )

        query_embedding = (
            self.embedding_service.generate_embeddings(
                [formatted_query]
            )
        )

        results = self.vector_store.search(
            query_embedding,
            top_k=top_k,
        )

        return [
            {
                "chunk_id": result["metadata"]["chunk_id"],
                "semantic_score": result["score"],
                "metadata": result["metadata"],
            }
            for result in results
        ]

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 10,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("Search limits must be positive.")

        keyword_results = self.keyword_search(
            query, candidate_k
        )

        semantic_results = self.semantic_search(
            query, candidate_k
        )

        fused_scores: dict[str, float] = {}
        details: dict[str, dict[str, Any]] = {}

        # Add BM25 ranking contributions.
        for rank, result in enumerate(keyword_results, start=1):
            chunk_id = result["chunk_id"]

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0)
                + 1.0 / (self.rrf_k + rank)
            )

            details.setdefault(chunk_id, {}).update({
                "bm25_score": result["bm25_score"],
                "metadata": result["metadata"],
            })

        # Add semantic ranking contributions.
        for rank, result in enumerate(semantic_results, start=1):
            chunk_id = result["chunk_id"]

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0)
                + 1.0 / (self.rrf_k + rank)
            )

            details.setdefault(chunk_id, {}).update({
                "semantic_score": result["semantic_score"],
                "metadata": result["metadata"],
            })

        ranked_ids = sorted(
            fused_scores,
            key=lambda chunk_id: fused_scores[chunk_id],
            reverse=True,
        )

        final_results = []

        for chunk_id in ranked_ids[:top_k]:
            item = details[chunk_id]

            final_results.append({
                "chunk_id": chunk_id,
                "rrf_score": fused_scores[chunk_id],
                "bm25_score": item.get("bm25_score"),
                "semantic_score": item.get("semantic_score"),
                "metadata": item["metadata"],
            })

        return final_results
