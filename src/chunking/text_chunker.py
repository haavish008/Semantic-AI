
from typing import Any

from src.preprocessing.text_cleaner import clean_text


def chunk_document(
    document: dict[str, Any],
    chunk_size: int = 300,
    overlap: int = 50,
) -> list[dict[str, Any]]:
    """
    Divide document text into overlapping word-based chunks.

    Metadata is preserved for retrieval and citations.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size."
        )

    if "document_id" not in document or "pages" not in document:
        raise ValueError("Invalid document structure.")

    chunks = []
    step = chunk_size - overlap
    chunk_index = 0

    for page in document["pages"]:
        cleaned = clean_text(page["text"])
        words = cleaned.split()

        for start in range(0, len(words), step):
            end = min(start + chunk_size, len(words))

            chunk_words = words[start:end]

            if not chunk_words:
                continue

            chunks.append({
                "chunk_id": f"{document['document_id']}_{chunk_index}",
                "document_id": document["document_id"],
                "filename": document["filename"],
                "file_type": document["file_type"],
                "page_number": page["page_number"],
                "chunk_index": chunk_index,
                "start_word": start,
                "end_word": end,
                "text": " ".join(chunk_words),
                "word_count": len(chunk_words),
            })

            chunk_index += 1

            if end == len(words):
                break

    return chunks
