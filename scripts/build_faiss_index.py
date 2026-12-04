
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.vector_store.faiss_store import FAISSVectorStore


MODEL_DIR = PROJECT_ROOT / "storage/embeddings/bge"
INDEX_DIR = PROJECT_ROOT / "storage/faiss/bge"


def main():
    embeddings_path = MODEL_DIR / "embeddings.npy"
    metadata_path = MODEL_DIR / "metadata.json"

    if not embeddings_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "BGE embeddings are missing. Generate them first."
        )

    embeddings = np.load(embeddings_path)
    saved_data = json.loads(metadata_path.read_text(encoding="utf-8"))
    chunks = saved_data["chunks"]

    print("\nFAISS INDEX BUILDING")
    print("=" * 40)
    print("Embedding shape:", embeddings.shape)
    print("Number of chunks:", len(chunks))

    store = FAISSVectorStore(dimension=embeddings.shape[1])
    store.build(embeddings, chunks)

    index_path, metadata_output = store.save(INDEX_DIR)

    print("\nFAISS INDEX CREATED SUCCESSFULLY")
    print("Vectors indexed:", store.index.ntotal)
    print("Vector dimension:", store.dimension)
    print("Index file:", index_path)
    print("Metadata file:", metadata_output)


if __name__ == "__main__":
    main()
