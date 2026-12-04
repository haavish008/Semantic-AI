
import argparse
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

import sys
sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings.embedding_service import EmbeddingService


CHUNKS_FILE = PROJECT_ROOT / "data/processed/sample_chunks.json"
OUTPUT_DIR = PROJECT_ROOT / "storage/embeddings"


def main():
    parser = argparse.ArgumentParser(
        description="Generate semantic embeddings for document chunks."
    )
    parser.add_argument(
        "--model",
        choices=["minilm", "bge"],
        default="minilm",
        help="Embedding model to use.",
    )
    args = parser.parse_args()

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Chunk file not found: {CHUNKS_FILE}. "
            "Run scripts/test_pipeline.py first."
        )

    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))

    if not chunks:
        raise ValueError("The chunk file contains no chunks.")

    texts = [chunk["text"] for chunk in chunks]

    print("\nDOCUMENT EMBEDDING PIPELINE")
    print("=" * 45)
    print("Total chunks:", len(chunks))
    print("Selected model:", args.model)

    service = EmbeddingService(
        model_name=args.model,
        batch_size=16,
    )

    embeddings = service.generate_embeddings(texts)

    vector_file, metadata_file = service.save_embeddings(
        embeddings=embeddings,
        chunks=chunks,
        output_dir=OUTPUT_DIR,
    )

    print("\nEMBEDDING GENERATION COMPLETED")
    print("=" * 45)
    print("Embedding shape:", embeddings.shape)
    print("Vector data type:", embeddings.dtype)
    print("All values finite:", bool(np.isfinite(embeddings).all()))
    print(
        "Vector norms:",
        np.round(np.linalg.norm(embeddings, axis=1), 4).tolist(),
    )
    print("Saved vectors:", vector_file)
    print("Saved metadata:", metadata_file)


if __name__ == "__main__":
    main()
