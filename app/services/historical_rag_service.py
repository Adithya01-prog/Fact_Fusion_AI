"""Advanced RAG retrieval service for permanent historical evidence.

Step 6 of 8: Performs semantic search with multilingual-e5 embeddings,
metadata filtering, relevance scoring, and source attribution over permanent local FAISS & SQLite.
Operates 100% offline without external API dependencies.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set
import numpy as np

from app.schemas.evidence_schemas import (
    EvidenceDocument,
    HistoricalEvidencePayload,
    RAGChunk,
)
from app.schemas.plan_schemas import ClaimVerificationPlan
from app.services.embedding_service import embedding_service
from app.storage.faiss_store import faiss_store
from app.storage.sqlite_store import sqlite_store


class HistoricalRAGService:
    """Advanced RAG retrieval over permanent local FAISS vector store and SQLite metadata."""

    @classmethod
    def search_historical_evidence(
        cls,
        plans: List[ClaimVerificationPlan],
        top_k_per_query: int = 4,
        similarity_threshold: float = 0.40,
    ) -> HistoricalEvidencePayload:
        """Execute Advanced RAG semantic search across historical evidence store.

        Args:
            plans: Verification plans from Phase 4 containing historical queries.
            top_k_per_query: Maximum chunks per query string.
            similarity_threshold: Minimum cosine similarity score.

        Returns:
            HistoricalEvidencePayload containing matched documents and ranked RAG chunks.
        """
        if not plans:
            return HistoricalEvidencePayload(
                status="success",
                retrieved_records=[],
                relevant_rag_chunks=[],
                total_results=0,
                warnings=["No verification plans provided for historical retrieval."],
            )

        # 1. Handle empty historical database gracefully
        if faiss_store.total_vectors == 0:
            return HistoricalEvidencePayload(
                status="success",
                retrieved_records=[],
                relevant_rag_chunks=[],
                total_results=0,
                warnings=[
                    "Historical evidence database is currently empty (no historical datasets ingested yet)."
                ],
            )

        seen_doc_ids: Set[str] = set()
        seen_chunk_ids: Set[str] = set()
        retrieved_documents: List[EvidenceDocument] = []
        retrieved_chunks: List[RAGChunk] = []
        warnings: List[str] = []
        timestamp = datetime.now(timezone.utc).isoformat()

        for plan in plans:
            claim_id = plan.claim_id
            queries = plan.historical_search_queries or [plan.claim_text]
            primary_lang = plan.required_languages[0] if plan.required_languages else None

            for q in queries:
                q_clean = q.strip()
                if not q_clean:
                    continue

                # 2. Embed query using mandatory 'query: ' prefix
                query_vector = embedding_service.embed_queries([q_clean])

                # 3. Vector search in FAISS store
                faiss_ids, scores = faiss_store.search(query_vector, top_k=top_k_per_query)
                if not faiss_ids:
                    continue

                # Map FAISS ID to score
                id_to_score = dict(zip(faiss_ids, scores))

                # 4. Retrieve structured metadata from SQLite
                chunk_rows = sqlite_store.get_chunks_by_faiss_ids(faiss_ids)

                for row in chunk_rows:
                    f_id = row["faiss_id"]
                    score = id_to_score.get(f_id, 0.0)

                    # Relevance evaluation
                    if score < similarity_threshold:
                        continue

                    # Optional language filtering if specified and present
                    doc_lang = row.get("language_code")
                    if primary_lang and doc_lang and doc_lang != "unknown" and doc_lang != primary_lang:
                        # Allow bilingual match if claim requires it, else penalize/skip
                        if "ta" in plan.required_languages and "en" in plan.required_languages:
                            pass
                        elif doc_lang != primary_lang:
                            continue

                    chunk_id = row["chunk_id"]
                    doc_id = row["doc_id"]

                    # 5. Deduplicate and collect chunk
                    if chunk_id not in seen_chunk_ids:
                        seen_chunk_ids.add(chunk_id)
                        retrieved_chunks.append(
                            RAGChunk(
                                chunk_id=chunk_id,
                                evidence_id=doc_id,
                                claim_id=claim_id,
                                chunk_index=row["chunk_index"],
                                text=row["chunk_text"],
                                similarity_score=score,
                                source_url=row["review_url"] or f"local://historical/{doc_id}",
                                publisher=row["publisher_name"] or "Historical Fact Checker",
                                publication_date=row["review_date"],
                                evidence_source_type="historical_rag",
                                metadata={
                                    "query_used": q_clean,
                                    "textual_rating": row["textual_rating"],
                                    "claimant": row["claimant"],
                                },
                            )
                        )

                    # 6. Deduplicate and collect parent evidence document
                    if doc_id not in seen_doc_ids:
                        seen_doc_ids.add(doc_id)
                        retrieved_documents.append(
                            EvidenceDocument(
                                evidence_id=doc_id,
                                claim_id=claim_id,
                                original_url=row["review_url"] or f"local://historical/{doc_id}",
                                article_title=f"Historical Fact Check: {row['claim_text'][:70]}",
                                publisher=row["publisher_name"] or "Historical Fact Checker",
                                publication_date=row["review_date"],
                                retrieval_date=timestamp,
                                original_language=row["language_code"] or "unknown",
                                extracted_text=row["chunk_text"],
                                evidence_source_type="historical_rag",
                                extraction_status="success",
                                fact_checker_rating=row["textual_rating"],
                                claimant=row["claimant"],
                                review_url=row["review_url"],
                            )
                        )

        # Sort chunks by relevance score descending
        retrieved_chunks.sort(key=lambda c: c.similarity_score, reverse=True)

        return HistoricalEvidencePayload(
            status="success",
            retrieved_records=retrieved_documents,
            relevant_rag_chunks=retrieved_chunks,
            total_results=len(retrieved_documents),
            warnings=warnings,
        )


# Global default historical RAG service
historical_rag_service = HistoricalRAGService()

