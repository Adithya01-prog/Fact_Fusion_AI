"""Historical ClaimReview ingestion service.

Step 6 of 8: Ingestion-compatible pipeline for Google Fact Check Data Download
and ClaimReview records into SQLite metadata, filesystem storage, and FAISS vector index.
"""

from datetime import datetime, timezone
import json
import os
from typing import Any, Dict, List, Optional
import uuid

from app.config import settings
from app.services.embedding_service import embedding_service
from app.services.temporary_rag import split_text_into_chunks
from app.storage.faiss_store import StorageLimitExceededError, faiss_store
from app.storage.sqlite_store import compute_content_hash, sqlite_store


class HistoricalIngestionService:
    """Manages ingestion of historical fact-checks with deduplication and storage limits."""

    def __init__(self, data_dir: Optional[str] = None) -> None:
        self.data_dir = data_dir or settings.historical_data_dir
        self.docs_dir = os.path.join(self.data_dir, "docs")
        self.import_dir = os.path.join(self.data_dir, "import")
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        """Create necessary filesystem storage directories."""
        os.makedirs(self.docs_dir, exist_ok=True)
        os.makedirs(self.import_dir, exist_ok=True)

    def ingest_records(
        self,
        records: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Ingest a list of structured ClaimReview records into historical storage.

        Args:
            records: List of dictionaries matching Google Fact Check ClaimReview format.

        Returns:
            Dict containing ingestion summary stats and warnings.
        """
        if not records:
            return {
                "status": "success",
                "ingested_documents": 0,
                "skipped_duplicates": 0,
                "chunks_created": 0,
                "warnings": ["No records provided for ingestion."],
            }

        ingested_count = 0
        skipped_count = 0
        chunks_created = 0
        warnings: List[str] = []

        for item in records:
            claim_text = item.get("claim_text") or item.get("text", "")
            if not claim_text or not claim_text.strip():
                warnings.append("Skipping record with missing claim text.")
                continue

            review_url = item.get("review_url") or item.get("url", "")
            content_hash = compute_content_hash(claim_text + review_url)

            # 1. Duplicate detection before embedding
            if sqlite_store.document_exists_by_hash(content_hash):
                skipped_count += 1
                continue

            # 2. Assign document ID and prepare document text
            doc_id = item.get("doc_id") or f"hist_{uuid.uuid4().hex[:12]}"
            full_text = item.get("full_text") or item.get("review_title") or claim_text
            summary_content = (
                f"Claim: {claim_text}\n"
                f"Claimant: {item.get('claimant', 'Unknown')}\n"
                f"Rating: {item.get('textual_rating', 'Unspecified')}\n"
                f"Publisher: {item.get('publisher_name', 'Unknown')}\n"
                f"Details: {full_text}"
            )

            # 3. Save raw document text to local filesystem
            doc_file_path = os.path.join(self.docs_dir, f"{doc_id}.txt")
            try:
                with open(doc_file_path, "w", encoding="utf-8") as f:
                    f.write(summary_content)
            except Exception as e:
                warnings.append(f"Failed to write document text to filesystem for {doc_id}: {str(e)}")
                doc_file_path = ""

            # 4. Insert document record into SQLite
            doc_record = {
                "doc_id": doc_id,
                "claim_text": claim_text,
                "claimant": item.get("claimant"),
                "claim_date": item.get("claim_date"),
                "publisher_name": item.get("publisher_name") or item.get("publisher"),
                "publisher_site": item.get("publisher_site"),
                "review_url": review_url,
                "review_date": item.get("review_date"),
                "textual_rating": item.get("textual_rating") or item.get("rating"),
                "language_code": item.get("language_code", "unknown"),
                "content_hash": content_hash,
                "raw_file_path": doc_file_path,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            sqlite_store.insert_document(doc_record)
            ingested_count += 1

            # 5. Chunk text for semantic embedding
            passages = split_text_into_chunks(summary_content, target_chunk_size=300)
            if not passages:
                passages = [summary_content]

            # 6. Generate embeddings using mandatory 'passage: ' prefix
            passage_vectors = embedding_service.embed_passages(passages)

            # 7. Add vectors to FAISS index with capacity checking
            try:
                assigned_faiss_ids = faiss_store.add_vectors(passage_vectors)
            except StorageLimitExceededError as limit_err:
                warnings.append(f"Storage limit reached during ingestion: {str(limit_err)}")
                break

            # 8. Record chunks in SQLite mapping to FAISS IDs
            chunk_records = []
            for c_idx, (p_text, f_id) in enumerate(zip(passages, assigned_faiss_ids)):
                chunk_records.append({
                    "chunk_id": f"{doc_id}_c{c_idx + 1}",
                    "doc_id": doc_id,
                    "chunk_index": c_idx,
                    "chunk_text": p_text,
                    "chunk_hash": compute_content_hash(p_text),
                    "faiss_id": f_id,
                })
            sqlite_store.insert_chunks(chunk_records)
            chunks_created += len(chunk_records)

        return {
            "status": "success",
            "ingested_documents": ingested_count,
            "skipped_duplicates": skipped_count,
            "chunks_created": chunks_created,
            "total_vectors_in_store": faiss_store.total_vectors,
            "warnings": warnings,
        }

    def ingest_from_file(self, file_path: str) -> Dict[str, Any]:
        """Ingest records from a JSON or JSONL file in the local filesystem."""
        if not os.path.exists(file_path):
            return {
                "status": "failed",
                "ingested_documents": 0,
                "skipped_duplicates": 0,
                "chunks_created": 0,
                "warnings": [f"Import file not found: {file_path}"],
            }

        records: List[Dict[str, Any]] = []
        try:
            if file_path.endswith(".jsonl"):
                with open(file_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            records.append(json.loads(line))
            else:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    records = data if isinstance(data, list) else data.get("claims", [])
        except Exception as exc:
            return {
                "status": "failed",
                "ingested_documents": 0,
                "skipped_duplicates": 0,
                "chunks_created": 0,
                "warnings": [f"Failed to read historical dataset file: {str(exc)}"],
            }

        return self.ingest_records(records)


# Global default historical ingestion service
historical_ingestion_service = HistoricalIngestionService()

