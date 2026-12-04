
from pathlib import Path
from typing import Any
from uuid import uuid4

import pymupdf
from docx import Document as DocxDocument


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


class DocumentProcessingError(Exception):
    """Raised when a document cannot be processed."""


def extract_pdf(file_path: str | Path) -> list[dict[str, Any]]:
    """Extract text page by page from a PDF."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    pages = []

    try:
        with pymupdf.open(path) as pdf:
            if pdf.needs_pass:
                raise DocumentProcessingError(
                    "Password-protected PDFs are not supported."
                )

            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text")

                if text and text.strip():
                    pages.append({
                        "page_number": page_number,
                        "text": text,
                    })

    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentProcessingError(
            f"Unable to read PDF: {exc}"
        ) from exc

    if not pages:
        raise DocumentProcessingError(
            "No extractable text found in PDF. "
            "Scanned PDFs require OCR."
        )

    return pages


def extract_docx(file_path: str | Path) -> list[dict[str, Any]]:
    """Extract paragraphs from a DOCX document."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    try:
        document = DocxDocument(path)

        paragraphs = [
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        text = "\n".join(paragraphs)

        if not text:
            raise DocumentProcessingError(
                "No extractable text found in DOCX."
            )

        return [{"page_number": None, "text": text}]

    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentProcessingError(
            f"Unable to read DOCX: {exc}"
        ) from exc


def extract_txt(file_path: str | Path) -> list[dict[str, Any]]:
    """Extract text from a UTF-8 text file."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    try:
        text = path.read_text(encoding="utf-8-sig")

        if not text.strip():
            raise DocumentProcessingError("TXT file is empty.")

        return [{"page_number": None, "text": text}]

    except DocumentProcessingError:
        raise
    except UnicodeDecodeError as exc:
        raise DocumentProcessingError(
            "TXT file must be UTF-8 encoded."
        ) from exc


def load_document(file_path: str | Path) -> dict[str, Any]:
    """
    Load a document and return extracted text with metadata.
    """
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentProcessingError(
            f"Unsupported file format: {extension}"
        )

    extractors = {
        ".pdf": extract_pdf,
        ".docx": extract_docx,
        ".txt": extract_txt,
    }

    pages = extractors[extension](path)

    return {
        "document_id": str(uuid4()),
        "filename": path.name,
        "file_type": extension.lstrip("."),
        "file_path": str(path.resolve()),
        "total_pages": len(pages) if extension == ".pdf" else None,
        "pages": pages,
    }
