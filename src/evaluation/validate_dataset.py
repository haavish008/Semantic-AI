
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_PATH = (
    PROJECT_ROOT
    / "storage"
    / "embeddings"
    / "bge"
    / "metadata.json"
)

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "evaluation_dataset.json"
)


def main():
    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    chunks = metadata["chunks"]

    available_ids = {
        chunk["chunk_id"] for chunk in chunks
    }

    queries = dataset["queries"]

    total_labels = 0
    missing_ids = []

    for item in queries:
        relevant_ids = item["relevant_chunk_ids"]
        total_labels += len(relevant_ids)

        for chunk_id in relevant_ids:
            if chunk_id not in available_ids:
                missing_ids.append({
                    "query_id": item["query_id"],
                    "chunk_id": chunk_id,
                })

    print("\nSEMANTICAI EVALUATION DATASET VALIDATION")
    print("=" * 48)

    print("Total indexed chunks:", len(chunks))
    print("Total evaluation queries:", len(queries))
    print("Total relevance labels:", total_labels)
    print("Valid chunk IDs:", total_labels - len(missing_ids))
    print("Missing chunk IDs:", len(missing_ids))

    if missing_ids:
        print("\nMissing references:")
        for item in missing_ids:
            print(item)

        raise SystemExit("Dataset validation failed.")

    print("\nSUCCESS: All evaluation references exist.")
    print("Evaluation dataset is ready.")


if __name__ == "__main__":
    main()
