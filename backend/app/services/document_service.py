
import hashlib
import threading
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.ingestion.document_loader import (
    load_document,
    DocumentProcessingError,
)

from src.chunking.text_chunker import chunk_document

from backend.app.database.database import (
    create_document,
    get_document,
    get_document_by_sha256,
    delete_document_record,
)

from backend.app.services.semanticai_engine import SemanticAIEngine


PROJECT_ROOT = Path(__file__).resolve().parents[3]
UPLOAD_DIR = PROJECT_ROOT / "storage" / "uploads"

MAX_FILE_SIZE = 20 * 1024 * 1024

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

# Prevent simultaneous duplicate uploads within this process.
_UPLOAD_LOCK = threading.Lock()


class DocumentService:
    """Coordinate document upload, processing, indexing and deletion."""

    def __init__(self, engine: SemanticAIEngine):
        self.engine = engine
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # DOCUMENT UPLOAD
    # --------------------------------------------------

    def process_upload(
        self,
        filename: str,
        content: bytes,
    ) -> dict[str, Any]:

        if not filename or not content:
            raise ValueError(
                "Filename and file content are required."
            )

        if len(content) > MAX_FILE_SIZE:
            raise ValueError(
                "File exceeds the 20 MB upload limit."
            )

        safe_name = Path(filename).name
        extension = Path(safe_name).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            raise ValueError(
                "Only PDF, DOCX and TXT files are supported."
            )

        file_hash = hashlib.sha256(content).hexdigest()

        with _UPLOAD_LOCK:

            # 1. Check for duplicate content.
            existing_document = get_document_by_sha256(file_hash)

            if existing_document:
                raise ValueError(
                    "Duplicate document detected. "
                    f"Already uploaded as "
                    f"'{existing_document['filename']}'. "
                    f"Document ID: "
                    f"{existing_document['document_id']}"
                )

            document_id = str(uuid4())

            file_path = UPLOAD_DIR / (
                f"{document_id}{extension}"
            )

            file_path.write_bytes(content)

            try:

                # 2. Extract document content.
                document = load_document(file_path)

                document["document_id"] = document_id

                # 3. Generate chunks.
                chunks = chunk_document(
                    document,
                    chunk_size=300,
                    overlap=50,
                )

                if not chunks:
                    raise DocumentProcessingError(
                        "Document did not produce any text chunks."
                    )

                # 4. Generate BGE embeddings.
                texts = [
                    chunk["text"]
                    for chunk in chunks
                ]

                embeddings = (
                    self.engine.embedding_service.generate_embeddings(
                        texts
                    )
                )

                # 5. Prepare SQLite insertion callback.
                def create_database_record():

                    create_document({
                        "document_id": document_id,
                        "filename": safe_name,
                        "file_type": extension.lstrip("."),
                        "file_path": str(file_path),
                        "size_bytes": len(content),
                        "total_pages": document.get("total_pages"),
                        "chunk_count": len(chunks),
                        "status": "indexed",
                        "error_message": None,
                        "sha256": file_hash,
                    })

                # 6. Add chunks and persist SQLite record
                # through the engine's transaction callback.
                indexed_count = self.engine.add_documents(
                    chunks=chunks,
                    embeddings=embeddings,
                    before_commit=create_database_record,
                )

                print(
                    f"Document uploaded successfully: {safe_name}"
                )

                return {
                    "document_id": document_id,
                    "filename": safe_name,
                    "file_type": extension.lstrip("."),
                    "size_bytes": len(content),
                    "total_pages": document.get("total_pages"),
                    "chunk_count": indexed_count,
                    "status": "indexed",
                    "sha256": file_hash,
                }

            except Exception:

                # Clean up the uploaded source file if processing
                # or indexing fails.
                file_path.unlink(missing_ok=True)

                raise

    # --------------------------------------------------
    # DOCUMENT DELETION
    # --------------------------------------------------

    def delete_document(
        self,
        document_id: str,
    ) -> dict[str, Any]:

        """Delete a document from SQLite, FAISS and BM25."""

        if not document_id:
            raise ValueError("Document ID is required.")

        document = get_document(document_id)

        if document is None:
            raise ValueError("Document not found.")

        file_path = Path(document["file_path"])

        # Database deletion callback.
        def delete_database_record_callback():

            deleted = delete_document_record(document_id)

            if not deleted:
                raise RuntimeError(
                    "Document database record could not be deleted."
                )

        # Rebuild and persist the candidate FAISS index.
        # SQLite deletion is performed during persistence.
        result = self.engine.delete_document(
            document_id=document_id,
            before_commit=delete_database_record_callback,
        )

        # Remove the source file after successful index
        # and database deletion.
        file_removed = True

        try:
            file_path.unlink(missing_ok=True)

        except OSError:
            file_removed = False

        result["filename"] = document["filename"]
        result["file_removed"] = file_removed

        if not file_removed:

            result["warning"] = (
                "The document was removed from the database and "
                "index, but its uploaded file could not be deleted."
            )

        return result
