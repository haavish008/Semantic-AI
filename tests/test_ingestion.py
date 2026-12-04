
from pathlib import Path

import pytest

from src.ingestion.document_loader import (
    load_document,
    extract_txt,
    DocumentProcessingError,
)
from src.preprocessing.text_cleaner import clean_text
from src.chunking.text_chunker import chunk_document


def test_txt_extraction(tmp_path: Path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text(
        "Artificial Intelligence is transforming technology.",
        encoding="utf-8",
    )

    result = load_document(file_path)

    assert result["file_type"] == "txt"
    assert result["filename"] == "sample.txt"
    assert len(result["pages"]) == 1
    assert "Artificial Intelligence" in result["pages"][0]["text"]


def test_empty_txt_rejected(tmp_path: Path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(DocumentProcessingError):
        extract_txt(file_path)


def test_unsupported_file_rejected(tmp_path: Path):
    file_path = tmp_path / "sample.csv"
    file_path.write_text("a,b", encoding="utf-8")

    with pytest.raises(DocumentProcessingError):
        load_document(file_path)


def test_text_cleaning():
    result = clean_text("  Hello   World  \n\n\nPython  ")

    assert result == "Hello World\n\nPython"


def test_chunking():
    words = [f"word{i}" for i in range(650)]

    document = {
        "document_id": "test123",
        "filename": "sample.txt",
        "file_type": "txt",
        "pages": [
            {
                "page_number": None,
                "text": " ".join(words),
            }
        ],
    }

    chunks = chunk_document(
        document,
        chunk_size=300,
        overlap=50,
    )

    assert len(chunks) == 3
    assert chunks[0]["word_count"] == 300
    assert chunks[1]["start_word"] == 250
    assert chunks[1]["word_count"] == 300
    assert chunks[2]["start_word"] == 500
    assert chunks[2]["word_count"] == 150


def test_invalid_chunk_settings():
    document = {
        "document_id": "test123",
        "filename": "sample.txt",
        "file_type": "txt",
        "pages": [],
    }

    with pytest.raises(ValueError):
        chunk_document(document, chunk_size=100, overlap=100)
