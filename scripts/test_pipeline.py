
import json
import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.document_loader import load_document
from src.chunking.text_chunker import chunk_document


FILE_PATH = PROJECT_ROOT / "data/raw/sample_research.txt"
OUTPUT_PATH = PROJECT_ROOT / "data/processed/sample_chunks.json"


def main():
    # Step 1: Load document
    document = load_document(FILE_PATH)

    print("\nDOCUMENT LOADED SUCCESSFULLY")
    print("Filename:", document["filename"])
    print("Document ID:", document["document_id"])

    # Step 2: Generate chunks
    chunks = chunk_document(
        document,
        chunk_size=30,
        overlap=5,
    )

    print("\nCHUNKING COMPLETED")
    print("Total chunks:", len(chunks))

    # Step 3: Display results
    for chunk in chunks:
        print("\nChunk ID:", chunk["chunk_id"])
        print("Word count:", chunk["word_count"])
        print("Text:", chunk["text"])

    # Step 4: Save processed output
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    print("\nProcessed chunks saved successfully.")
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
