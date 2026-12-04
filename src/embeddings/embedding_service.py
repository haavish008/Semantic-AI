
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge": "BAAI/bge-base-en-v1.5",
}


def get_device() -> str:
    """Select the best available device."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class EmbeddingService:
    """Generate dense semantic embeddings for document chunks."""

    def __init__(
        self,
        model_name: str = "minilm",
        batch_size: int = 16,
    ):
        if model_name not in MODELS:
            raise ValueError(
                f"Unknown model '{model_name}'. Choose from {list(MODELS)}."
            )

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        self.model_key = model_name
        self.model_id = MODELS[model_name]
        self.batch_size = batch_size
        self.device = get_device()

        print(f"Loading embedding model: {self.model_id}")
        print(f"Selected device: {self.device}")

        self.model = SentenceTransformer(
            self.model_id,
            device=self.device,
        )

        self.dimension = self.model.get_embedding_dimension()
        print(f"Embedding dimension: {self.dimension}")

    def generate_embeddings(
        self,
        texts: list[str],
    ) -> np.ndarray:
        """Convert text into L2-normalized dense vectors."""

        if not texts:
            raise ValueError("No text provided for embedding generation.")

        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("Every input must be a non-empty string.")

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.shape != (len(texts), self.dimension):
            raise RuntimeError(
                f"Unexpected embedding shape: {embeddings.shape}"
            )

        return embeddings

    def save_embeddings(
        self,
        embeddings: np.ndarray,
        chunks: list[dict[str, Any]],
        output_dir: str | Path,
    ) -> tuple[Path, Path]:
        """Save vectors and their associated chunk metadata."""

        if len(embeddings) != len(chunks):
            raise ValueError("Embedding count and chunk count do not match.")

        output_path = Path(output_dir) / self.model_key
        output_path.mkdir(parents=True, exist_ok=True)

        vector_file = output_path / "embeddings.npy"
        metadata_file = output_path / "metadata.json"

        np.save(vector_file, embeddings)

        import json

        metadata = {
            "model_key": self.model_key,
            "model_id": self.model_id,
            "dimension": self.dimension,
            "device": self.device,
            "chunks": chunks,
        }

        metadata_file.write_text(
            json.dumps(metadata, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )

        return vector_file, metadata_file

