
import hashlib
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATABASE_DIR = PROJECT_ROOT / "storage" / "database"
DATABASE_PATH = DATABASE_DIR / "semanticai.db"


def get_connection():
    """Create a SQLite database connection."""

    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30,
    )

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def initialize_database():
    """Create the documents table and migrate existing databases."""

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_path TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                total_pages INTEGER,
                chunk_count INTEGER DEFAULT 0,
                status TEXT NOT NULL,
                error_message TEXT,
                uploaded_at TEXT NOT NULL,
                sha256 TEXT
            )
        """)

        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(documents)"
            )
        }

        if "sha256" not in columns:
            connection.execute("""
                ALTER TABLE documents
                ADD COLUMN sha256 TEXT
            """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_documents_uploaded_at
            ON documents(uploaded_at)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_documents_sha256
            ON documents(sha256)
        """)


def create_document(data: dict[str, Any]):
    """Insert a newly uploaded document."""

    with get_connection() as connection:

        connection.execute("""
            INSERT INTO documents (
                document_id,
                filename,
                file_type,
                file_path,
                size_bytes,
                total_pages,
                chunk_count,
                status,
                error_message,
                uploaded_at,
                sha256
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data["document_id"],
            data["filename"],
            data["file_type"],
            data["file_path"],
            data["size_bytes"],
            data.get("total_pages"),
            data.get("chunk_count", 0),
            data["status"],
            data.get("error_message"),
            datetime.now(timezone.utc).isoformat(),
            data.get("sha256"),
        ))


def update_document(
    document_id: str,
    status: str,
    chunk_count: int = 0,
    total_pages: int | None = None,
    error_message: str | None = None,
):
    """Update document processing information."""

    with get_connection() as connection:

        connection.execute("""
            UPDATE documents
            SET
                status = ?,
                chunk_count = ?,
                total_pages = ?,
                error_message = ?
            WHERE document_id = ?
        """, (
            status,
            chunk_count,
            total_pages,
            error_message,
            document_id,
        ))


def get_document_by_sha256(file_hash: str):
    """Find a document using its SHA-256 hash."""

    with get_connection() as connection:

        row = connection.execute("""
            SELECT *
            FROM documents
            WHERE sha256 = ?
            LIMIT 1
        """, (file_hash,)).fetchone()

        return dict(row) if row else None


def backfill_document_hashes():
    """Calculate hashes for existing uploaded documents."""

    updated = 0
    missing = 0

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT document_id, file_path
            FROM documents
            WHERE sha256 IS NULL
        """).fetchall()

        for row in rows:

            file_path = Path(row["file_path"])

            if not file_path.is_file():
                missing += 1
                continue

            file_hash = hashlib.sha256(
                file_path.read_bytes()
            ).hexdigest()

            connection.execute("""
                UPDATE documents
                SET sha256 = ?
                WHERE document_id = ?
            """, (
                file_hash,
                row["document_id"],
            ))

            updated += 1

    return {
        "updated": updated,
        "missing_files": missing,
    }


def delete_document_record(document_id: str) -> bool:
    """Delete a document's SQLite record."""

    with get_connection() as connection:

        cursor = connection.execute("""
            DELETE FROM documents
            WHERE document_id = ?
        """, (document_id,))

        return cursor.rowcount > 0


def list_documents():
    """Return all documents, newest first."""

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                document_id,
                filename,
                file_type,
                size_bytes,
                total_pages,
                chunk_count,
                status,
                error_message,
                uploaded_at
            FROM documents
            ORDER BY uploaded_at DESC
        """).fetchall()

        return [dict(row) for row in rows]


def get_document(document_id: str):
    """Retrieve a document by its ID."""

    with get_connection() as connection:

        row = connection.execute("""
            SELECT *
            FROM documents
            WHERE document_id = ?
        """, (document_id,)).fetchone()

        return dict(row) if row else None
