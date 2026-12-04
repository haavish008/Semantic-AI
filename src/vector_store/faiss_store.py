
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np


class FAISSVectorStore:
    """
    Store and retrieve L2-normalized document embeddings.

    Uses IndexFlatIP for cosine similarity when vectors are normalized.
    Supports building, incremental additions, searching, saving and loading.
    """

    def __init__(self, dimension: int):
        if dimension <= 0:
            raise ValueError("Embedding dimension must be positive.")

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.metadata: list[dict[str, Any]] = []

    def _validate_embeddings(
        self,
        embeddings: np.ndarray,
        metadata: list[dict[str, Any]],
    ) -> np.ndarray:
        """Validate embedding vectors and their metadata."""

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch.")

        if len(embeddings) != len(metadata):
            raise ValueError(
                "Embedding and metadata counts do not match."
            )

        if len(embeddings) == 0:
            raise ValueError("Cannot process an empty embedding batch.")

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid values.")

        if not all(
            isinstance(item, dict) and item.get("chunk_id")
            for item in metadata
        ):
            raise ValueError(
                "Every metadata entry must contain a chunk_id."
            )

        norms = np.linalg.norm(embeddings, axis=1)

        if not np.allclose(norms, 1.0, atol=1e-3):
            raise ValueError(
                "Embeddings must be L2-normalized."
            )

        return np.ascontiguousarray(embeddings)

    def build(
        self,
        embeddings: np.ndarray,
        metadata: list[dict[str, Any]],
    ) -> None:
        """
        Build a new index.

        This replaces any previously stored vectors.
        """

        embeddings = self._validate_embeddings(
            embeddings,
            metadata,
        )

        chunk_ids = [
            item["chunk_id"] for item in metadata
        ]

        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Duplicate chunk IDs detected.")

        new_index = faiss.IndexFlatIP(self.dimension)
        new_index.add(embeddings)

        self.index = new_index
        self.metadata = list(metadata)

    def add(
        self,
        embeddings: np.ndarray,
        metadata: list[dict[str, Any]],
    ) -> None:
        """
        Append new vectors without replacing existing vectors.
        """

        embeddings = self._validate_embeddings(
            embeddings,
            metadata,
        )

        existing_ids = {
            item["chunk_id"] for item in self.metadata
        }

        incoming_ids = [
            item["chunk_id"] for item in metadata
        ]

        if len(set(incoming_ids)) != len(incoming_ids):
            raise ValueError(
                "Duplicate chunk IDs in incoming metadata."
            )

        if existing_ids.intersection(incoming_ids):
            raise ValueError(
                "Some chunk IDs already exist in FAISS."
            )

        self.index.add(embeddings)
        self.metadata.extend(metadata)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search for the most similar document chunks."""

        if self.index.ntotal == 0:
            raise RuntimeError("FAISS index is empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        query = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        if query.ndim == 1:
            query = query.reshape(1, -1)

        if query.shape != (1, self.dimension):
            raise ValueError(
                "Query embedding dimension mismatch."
            )

        if not np.isfinite(query).all():
            raise ValueError(
                "Query embedding contains invalid values."
            )

        query_norm = np.linalg.norm(query)

        if not np.isclose(query_norm, 1.0, atol=1e-3):
            raise ValueError(
                "Query embedding must be L2-normalized."
            )

        query = np.ascontiguousarray(query)

        k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(query, k)

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue

            results.append({
                "score": float(score),
                "metadata": self.metadata[int(idx)],
            })

        return results

    def save(
        self,
        directory: str | Path,
    ) -> tuple[Path, Path]:
        """Persist FAISS index and associated metadata."""

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        index_path = directory / "bge.index"
        metadata_path = directory / "index_metadata.json"

        temporary_index = directory / "bge.index.tmp"
        temporary_metadata = directory / "index_metadata.tmp"

        faiss.write_index(
            self.index,
            str(temporary_index),
        )

        temporary_metadata.write_text(
            json.dumps(
                self.metadata,
                indent=4,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        temporary_index.replace(index_path)
        temporary_metadata.replace(metadata_path)

        return index_path, metadata_path

    @classmethod
    def load(
        cls,
        directory: str | Path,
    ) -> "FAISSVectorStore":
        """Load a previously saved FAISS index and metadata."""

        directory = Path(directory)

        index_path = directory / "bge.index"
        metadata_path = directory / "index_metadata.json"

        if not index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found: {index_path}"
            )

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"FAISS metadata not found: {metadata_path}"
            )

        index = faiss.read_index(str(index_path))

        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        if index.ntotal != len(metadata):
            raise ValueError(
                "FAISS index and metadata counts do not match."
            )

        if not isinstance(metadata, list):
            raise ValueError(
                "FAISS metadata must be a list."
            )

        store = cls(dimension=index.d)

        store.index = index
        store.metadata = metadata

        return store

    @property
    def total_vectors(self) -> int:
        """Return the number of indexed vectors."""

        return self.index.ntotal
