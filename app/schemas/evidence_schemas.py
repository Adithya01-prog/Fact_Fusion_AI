"""Pydantic schemas for Phase 6 (Live Evidence Retrieval) and Phase 7 (Historical RAG).

Defines structured data contracts for evidence documents, temporary RAG passages,
historical fact-check records, and unified evidence retrieval payloads.
"""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EvidenceSourceType(str, Enum):
    """Classification of evidence origin."""

    LIVE_WEB = "live_web"
    FACT_CHECK_REVIEW = "fact_check_review"
    HISTORICAL_RAG = "historical_rag"
    PRIMARY_RECORD = "primary_record"


class EvidenceDocument(BaseModel):
    """Structured representation of a retrieved evidence document or fact-check review."""

    evidence_id: str = Field(..., description="Unique identifier for the evidence item (e.g. 'ev_live_1')")
    claim_id: str = Field(..., description="ID of the factual claim this evidence relates to")
    original_url: str = Field(..., description="Source URL of the article or fact-check review")
    article_title: str = Field(..., description="Title of the article or publication")
    publisher: str = Field(..., description="Publisher name or domain (e.g. 'The Hindu', 'PIB', 'BOOM Live')")
    publication_date: Optional[str] = Field(default=None, description="Reported or extracted publication date")
    retrieval_date: str = Field(..., description="ISO timestamp when the evidence was retrieved")
    original_language: str = Field(default="unknown", description="Language of the evidence document")
    extracted_text: str = Field(..., description="Cleaned extracted article content or summary snippet")
    evidence_source_type: str = Field(
        default="live_web",
        description="Source classification ('live_web', 'fact_check_review', 'historical_rag')",
    )
    extraction_status: str = Field(
        default="success",
        description="Status of text extraction ('success', 'snippet_only', 'fetch_failed')",
    )
    # Fact-checking specific metadata
    fact_checker_rating: Optional[str] = Field(
        default=None, description="Textual rating or verdict published by the fact checker (e.g. 'False')"
    )
    claimant: Optional[str] = Field(
        default=None, description="Individual or entity alleged to have made the claim in the review"
    )
    review_url: Optional[str] = Field(
        default=None, description="Direct URL to the fact checker's review article"
    )
    raw_metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional technical metadata from the source"
    )


class RAGChunk(BaseModel):
    """A semantic text passage retrieved via vector similarity search."""

    chunk_id: str = Field(..., description="Unique passage chunk identifier")
    evidence_id: str = Field(..., description="ID of parent evidence document")
    claim_id: str = Field(..., description="ID of the target claim")
    chunk_index: int = Field(default=0, description="Sequential index within parent document")
    text: str = Field(..., description="Text content of the chunk passage")
    similarity_score: float = Field(
        default=0.0, description="Cosine similarity score against the query embedding (0.0 to 1.0)"
    )
    source_url: str = Field(..., description="Source URL for attribution")
    publisher: str = Field(..., description="Publisher name for attribution")
    publication_date: Optional[str] = Field(default=None, description="Publication date if available")
    evidence_source_type: str = Field(
        default="live_web", description="'live_web' for temporary RAG or 'historical_rag' for permanent store"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Ancillary chunk metadata"
    )


class ClaimLiveEvidence(BaseModel):
    """Aggregated live evidence and temporary RAG passages for a single claim."""

    claim_id: str = Field(..., description="ID of the claim")
    claim_text: str = Field(..., description="Verbatim text of the claim")
    search_queries_executed: List[str] = Field(
        default_factory=list, description="Queries executed via MCP tools"
    )
    evidence_documents: List[EvidenceDocument] = Field(
        default_factory=list, description="Deduplicated evidence documents retrieved"
    )
    relevant_rag_chunks: List[RAGChunk] = Field(
        default_factory=list, description="Top relevant passages retrieved via temporary RAG"
    )


class LiveEvidencePayload(BaseModel):
    """Standardized response payload for Phase 6 Live Evidence Retrieval."""

    status: str = Field(default="success", description="Retrieval status ('success', 'partial_uncertain', 'failed')")
    claim_evidences: List[ClaimLiveEvidence] = Field(
        default_factory=list, description="Live evidence mapped per claim"
    )
    total_documents_retrieved: int = Field(default=0, description="Total unique evidence documents retrieved")
    total_chunks_retrieved: int = Field(default=0, description="Total relevant passages extracted")
    warnings: List[str] = Field(default_factory=list, description="Diagnostic notices or API warnings")


class HistoricalEvidencePayload(BaseModel):
    """Standardized response payload for Phase 7 Historical Evidence Retrieval."""

    status: str = Field(default="success", description="Status ('success', 'partial_uncertain', 'failed', 'empty')")
    retrieved_records: List[EvidenceDocument] = Field(
        default_factory=list, description="Matching historical fact-check records"
    )
    relevant_rag_chunks: List[RAGChunk] = Field(
        default_factory=list, description="Top relevant semantic passages from permanent FAISS store"
    )
    total_results: int = Field(default=0, description="Total matching historical records")
    warnings: List[str] = Field(default_factory=list, description="Diagnostic notices or search warnings")


class CombinedEvidencePayload(BaseModel):
    """Unified evidence payload aggregating both Phase 6 live and Phase 7 historical evidence."""

    status: str = Field(default="success", description="Combined status ('success', 'partial_uncertain', 'failed')")
    live_evidence: LiveEvidencePayload = Field(
        ..., description="Evidence retrieved from live web and recent fact checks"
    )
    historical_evidence: HistoricalEvidencePayload = Field(
        ..., description="Evidence retrieved from local permanent historical RAG database"
    )
    total_evidence_count: int = Field(
        default=0, description="Combined total count of unique evidence documents"
    )
    warnings: List[str] = Field(default_factory=list, description="Aggregated warnings from all sources")

