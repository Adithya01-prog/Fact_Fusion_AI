"""SQLite metadata storage for permanent historical evidence.

Step 6 of 8: Manages structured document and chunk metadata, content hashing,
and relational mappings to FAISS vector IDs for historical ClaimReview archives.
"""

from datetime import datetime, timezone
import hashlib
import os
import sqlite3
from typing import Any, Dict, List, Optional

from app.config import settings


def compute_content_hash(text: str) -> str:
    """Compute SHA-256 digest of normalized text for deduplication."""
    return hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()


class SQLiteMetadataStore:
    """SQLite metadata store managing historical documents and chunks."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or settings.historical_db_path
        self._ensure_db_dir()
        self.init_db()

    def _ensure_db_dir(self) -> None:
        """Create directory for the database file if it does not exist."""
        dir_name = os.path.dirname(self.db_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)

    def _get_connection(self) -> sqlite3.Connection:
        """Create a connection with foreign key constraints enabled."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init_db(self) -> None:
        """Initialize database schema tables and indexes."""
        with self._get_connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS historical_documents (
                    doc_id TEXT PRIMARY KEY,
                    claim_text TEXT NOT NULL,
                    claimant TEXT,
                    claim_date TEXT,
                    publisher_name TEXT,
                    publisher_site TEXT,
                    review_url TEXT,
                    review_date TEXT,
                    textual_rating TEXT,
                    language_code TEXT,
                    content_hash TEXT UNIQUE,
                    raw_file_path TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS historical_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    chunk_text TEXT NOT NULL,
                    chunk_hash TEXT,
                    faiss_id INTEGER UNIQUE,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES historical_documents(doc_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_docs_hash ON historical_documents(content_hash);
                CREATE INDEX IF NOT EXISTS idx_docs_lang ON historical_documents(language_code);
                CREATE INDEX IF NOT EXISTS idx_chunks_faiss_id ON historical_chunks(faiss_id);
            """)

    def document_exists_by_hash(self, content_hash: str) -> bool:
        """Check if a document with this content hash has already been ingested."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT 1 FROM historical_documents WHERE content_hash = ? LIMIT 1", (content_hash,))
            return cur.fetchone() is not None

    def insert_document(self, doc_data: Dict[str, Any]) -> bool:
        """Insert a historical document record if not a duplicate. Returns True if inserted."""
        content_hash = doc_data.get("content_hash") or compute_content_hash(
            doc_data.get("claim_text", "") + doc_data.get("review_url", "")
        )

        if self.document_exists_by_hash(content_hash):
            return False

        created_at = doc_data.get("created_at") or datetime.now(timezone.utc).isoformat()

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO historical_documents (
                    doc_id, claim_text, claimant, claim_date, publisher_name,
                    publisher_site, review_url, review_date, textual_rating,
                    language_code, content_hash, raw_file_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_data["doc_id"],
                    doc_data["claim_text"],
                    doc_data.get("claimant"),
                    doc_data.get("claim_date"),
                    doc_data.get("publisher_name"),
                    doc_data.get("publisher_site"),
                    doc_data.get("review_url"),
                    doc_data.get("review_date"),
                    doc_data.get("textual_rating"),
                    doc_data.get("language_code", "unknown"),
                    content_hash,
                    doc_data.get("raw_file_path"),
                    created_at,
                ),
            )
        return True

    def insert_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """Insert batch of chunk records mapped to FAISS integer IDs."""
        if not chunks:
            return

        with self._get_connection() as conn:
            conn.executemany(
                """
                INSERT INTO historical_chunks (
                    chunk_id, doc_id, chunk_index, chunk_text, chunk_hash, faiss_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["chunk_id"],
                        c["doc_id"],
                        c["chunk_index"],
                        c["chunk_text"],
                        c.get("chunk_hash") or compute_content_hash(c["chunk_text"]),
                        c["faiss_id"],
                        c.get("created_at") or datetime.now(timezone.utc).isoformat(),
                    )
                    for c in chunks
                ],
            )

    def get_chunks_by_faiss_ids(self, faiss_ids: List[int]) -> List[Dict[str, Any]]:
        """Retrieve chunk records and parent document metadata by FAISS integer IDs."""
        if not faiss_ids:
            return []

        placeholders = ",".join("?" for _ in faiss_ids)
        query = f"""
            SELECT
                c.chunk_id, c.doc_id, c.chunk_index, c.chunk_text, c.faiss_id,
                d.claim_text, d.claimant, d.publisher_name, d.review_url,
                d.review_date, d.textual_rating, d.language_code
            FROM historical_chunks c
            JOIN historical_documents d ON c.doc_id = d.doc_id
            WHERE c.faiss_id IN ({placeholders})
        """
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(query, faiss_ids)
            rows = cur.fetchall()
            return [dict(r) for r in rows]

    def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve document record by its primary key ID."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM historical_documents WHERE doc_id = ?", (doc_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    def get_storage_stats(self) -> Dict[str, Any]:
        """Return counts of stored documents, chunks, and database file size."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM historical_documents")
            doc_count = cur.fetchone()[0]

            cur.execute("SELECT COUNT(*) FROM historical_chunks")
            chunk_count = cur.fetchone()[0]

        db_size_bytes = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0

        return {
            "total_documents": doc_count,
            "total_chunks": chunk_count,
            "db_size_bytes": db_size_bytes,
            "db_path": self.db_path,
        }

    def clear_all(self) -> None:
        """Purge all document and chunk records (used for test isolation)."""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM historical_chunks")
            conn.execute("DELETE FROM historical_documents")


# Global default SQLite metadata store
sqlite_store = SQLiteMetadataStore()

