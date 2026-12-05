"""FastAPI routing endpoints for Phase 6 (Live Evidence) and Phase 7 (Historical RAG)."""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.schemas.evidence_schemas import (
    CombinedEvidencePayload,
    HistoricalEvidencePayload,
    LiveEvidencePayload,
)
from app.schemas.plan_schemas import ClaimVerificationPlan, VerificationPlanPayload
from app.services.historical_ingestion_service import historical_ingestion_service
from app.services.historical_rag_service import historical_rag_service
from app.services.live_evidence_service import retrieve_live_evidence_for_plans
from app.storage.faiss_store import faiss_store
from app.storage.sqlite_store import sqlite_store

router = APIRouter(prefix="/api/v1/evidence", tags=["Evidence Retrieval"])


class HistoricalIngestRequest(BaseModel):
    """Request model for ingesting historical ClaimReview records."""

    records: Optional[List[Dict[str, Any]]] = Field(
        default=None, description="Direct list of ClaimReview dictionaries to ingest"
    )
    file_path: Optional[str] = Field(
        default=None, description="Local filesystem path to JSON/JSONL dataset file in data/historical/import/"
    )


class EvidenceRetrievalRequest(BaseModel):
    """Request model for evidence retrieval accepting Phase 4 payload or direct plan list."""

    plans: List[ClaimVerificationPlan] = Field(
        default_factory=list, description="List of verification plans generated in Phase 4"
    )
    status: Optional[str] = Field(default=None, description="Upstream Phase 4 status")
    total_plans: Optional[int] = Field(default=None, description="Total count of plans")
    source_language: Optional[str] = Field(default=None, description="Primary source language")
    ocr_uncertainty_noted: bool = Field(default=False, description="Whether OCR uncertainty was noted")
    enable_article_fetching: bool = Field(
        default=True, description="Whether to fetch accessible article text or use snippets"
    )


@router.post(
    "/live",
    response_model=LiveEvidencePayload,
    status_code=status.HTTP_200_OK,
    summary="Retrieve fresh live evidence and temporary RAG passages using Phase 4 plans",
)
async def retrieve_live_evidence(request: EvidenceRetrievalRequest) -> LiveEvidencePayload:
    """Execute live searches (Tavily) and fact-check lookups via MCP and extract temporary RAG passages."""
    plans = request.plans
    if not plans:
        return LiveEvidencePayload(
            status="success",
            claim_evidences=[],
            total_documents_retrieved=0,
            total_chunks_retrieved=0,
            warnings=["No verification plans provided."],
        )

    return await retrieve_live_evidence_for_plans(
        plans=plans,
        enable_article_fetching=request.enable_article_fetching,
    )


@router.post(
    "/historical/search",
    response_model=HistoricalEvidencePayload,
    status_code=status.HTTP_200_OK,
    summary="Advanced RAG retrieval over permanent local historical fact-check database",
)
async def search_historical_evidence(request: EvidenceRetrievalRequest) -> HistoricalEvidencePayload:
    """Perform semantic vector search and metadata filtering across local historical FAISS and SQLite."""
    plans = request.plans
    if not plans:
        return HistoricalEvidencePayload(
            status="success",
            retrieved_records=[],
            relevant_rag_chunks=[],
            total_results=0,
            warnings=["No verification plans provided."],
        )

    return historical_rag_service.search_historical_evidence(plans=plans)


@router.post(
    "/historical/ingest",
    status_code=status.HTTP_200_OK,
    summary="Ingest historical ClaimReview records into SQLite and FAISS storage",
)
async def ingest_historical_evidence(request: HistoricalIngestRequest) -> Dict[str, Any]:
    """Ingest ClaimReview records with deduplication, local text archival, and FAISS vector indexing."""
    if request.file_path:
        return historical_ingestion_service.ingest_from_file(request.file_path)
    elif request.records:
        return historical_ingestion_service.ingest_records(request.records)
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Must provide either 'records' list or 'file_path'.",
        )


@router.get(
    "/historical/stats",
    status_code=status.HTTP_200_OK,
    summary="Get storage usage and vector count statistics for historical RAG",
)
async def get_historical_storage_stats() -> Dict[str, Any]:
    """Return storage metrics including document counts, chunk counts, and total indexed vectors."""
    sqlite_stats = sqlite_store.get_storage_stats()
    return {
        "status": "healthy",
        "faiss_total_vectors": faiss_store.total_vectors,
        "sqlite_metadata": sqlite_stats,
    }


@router.post(
    "/retrieve",
    response_model=CombinedEvidencePayload,
    status_code=status.HTTP_200_OK,
    summary="Unified retrieval orchestrating both Phase 6 Live Evidence and Phase 7 Historical RAG",
)
async def retrieve_combined_evidence(request: EvidenceRetrievalRequest) -> CombinedEvidencePayload:
    """Execute both live evidence retrieval and historical Advanced RAG in parallel."""
    plans = request.plans

    # 1. Phase 6: Live Evidence Retrieval
    live_result = await retrieve_live_evidence_for_plans(
        plans=plans,
        enable_article_fetching=request.enable_article_fetching,
    )

    # 2. Phase 7: Historical Evidence Retrieval
    historical_result = historical_rag_service.search_historical_evidence(plans=plans)

    # 3. Combine warnings and compute overall status
    combined_warnings = list(live_result.warnings)
    for hw in historical_result.warnings:
        if hw not in combined_warnings:
            combined_warnings.append(hw)

    total_count = live_result.total_documents_retrieved + historical_result.total_results

    if live_result.status == "failed" and historical_result.status == "failed":
        comb_status = "failed"
    elif live_result.status == "partial_uncertain" or historical_result.status == "partial_uncertain":
        comb_status = "partial_uncertain"
    else:
        comb_status = "success"

    return CombinedEvidencePayload(
        status=comb_status,
        live_evidence=live_result,
        historical_evidence=historical_result,
        total_evidence_count=total_count,
        warnings=combined_warnings,
    )

