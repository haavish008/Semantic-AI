
from typing import Any

import torch
from sentence_transformers import CrossEncoder


class DocumentReranker:
    """Rerank retrieved passages using a BGE cross-encoder."""

    MODEL_NAME = "BAAI/bge-reranker-base"

    def __init__(self, batch_size: int = 8):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        self.batch_size = batch_size

        print(f"Loading reranker: {self.MODEL_NAME}")
        print(f"Selected device: {self.device}")

        self.model = CrossEncoder(
            self.MODEL_NAME,
            device=self.device,
        )

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Score and reorder candidate passages for a query."""

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not candidates:
            return []

        pairs = [
            [query, candidate["metadata"]["text"]]
            for candidate in candidates
        ]

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=True,
        )

        ranked = []

        for candidate, score in zip(candidates, scores):
            result = candidate.copy()
            result["reranker_score"] = float(score)
            ranked.append(result)

        ranked.sort(
            key=lambda item: item["reranker_score"],
            reverse=True,
        )

        return ranked[:top_k]
