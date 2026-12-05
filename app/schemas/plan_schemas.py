"""Pydantic schemas for Step 3: Verification Planning (Phase 4).

Defines structured data contracts for formulating multi-source verification strategies,
search query generation, and evidence source categorization for extracted factual claims.
"""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.schemas.claim_schemas import FactualClaim


class SourceCategory(str, Enum):
    """Categorization of authoritative evidence sources."""

    GOVERNMENT_OFFICIAL = "government_official"
    ESTABLISHED_NEWS = "established_news"
    FACT_CHECKING = "fact_checking"
    SCIENTIFIC_RESEARCH = "scientific_research"
    PRIMARY_RECORD = "primary_record"
    OTHER = "other"


class FreshnessRequirement(str, Enum):
    """Temporal freshness criteria for evidence retrieval."""

    RECENT_BREAKING = "recent_breaking"
    CONTEMPORANEOUS = "contemporaneous"
    HISTORICAL = "historical"
    TIMELESS = "timeless"


class VerificationPriority(str, Enum):
    """Priority level for evidence verification sequencing."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ClaimVerificationPlan(BaseModel):
    """Structured verification plan for an individual factual claim."""

    claim_id: str = Field(
        ..., description="Unique identifier matching the input factual claim"
    )
    claim_text: str = Field(
        ..., description="Original verbatim factual claim statement to be verified"
    )
    verification_objective: str = Field(
        ...,
        description="Precise objective defining what specific assertion needs to be proven or disproven",
    )
    key_entities: List[str] = Field(
        default_factory=list,
        description="Target entities (persons, organizations) for search filtering",
    )
    relevant_locations: List[str] = Field(
        default_factory=list,
        description="Geographic scope relevant to the claim verification",
    )
    relevant_dates_or_timeframes: List[str] = Field(
        default_factory=list,
        description="Temporal anchors and timeframes to bound search queries",
    )
    live_search_queries: List[str] = Field(
        default_factory=list,
        description="Targeted queries for live web search engines (Tavily/News)",
    )
    historical_search_queries: List[str] = Field(
        default_factory=list,
        description="Search queries for fact-checking databases, previous debunks, and RAG archives",
    )
    preferred_source_categories: List[str] = Field(
        default_factory=list,
        description="Recommended credible source categories (e.g. government_official, established_news, fact_checking)",
    )
    required_languages: List[str] = Field(
        default_factory=list,
        description="Languages required for comprehensive evidence retrieval (e.g. ['en', 'ta'])",
    )
    freshness_requirement: str = Field(
        default="contemporaneous",
        description="Freshness constraint: 'recent_breaking', 'contemporaneous', 'historical', 'timeless'",
    )
    verification_priority: str = Field(
        default="high",
        description="Verification priority level: 'critical', 'high', 'medium', 'low'",
    )
    planning_rationale: str = Field(
        ...,
        description="Explanation of why these queries, sources, and priorities were chosen",
    )


class VerificationPlanRequest(BaseModel):
    """Request model for verification planning, accepting Phase 3 outputs or raw claim lists."""

    claims: List[FactualClaim] = Field(
        default_factory=list,
        description="List of factual claims from Phase 3 to generate verification plans for",
    )
    source_language: Optional[str] = Field(
        default=None,
        description="Primary language of the source claims ('en', 'ta', 'mixed', 'unknown')",
    )
    ocr_uncertainty_noted: bool = Field(
        default=False,
        description="Whether the upstream claims originated from uncertain OCR",
    )
    contextual_notes: Optional[str] = Field(
        default=None,
        description="Contextual guidance or notes from upstream extraction",
    )
    input_reference: Optional[str] = Field(
        default=None,
        description="Reference identifier from upstream processing",
    )
    extraction_metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Upstream extraction metadata",
    )
    status: Optional[str] = Field(
        default=None,
        description="Upstream extraction status",
    )
    total_claims: Optional[int] = Field(
        default=None,
        description="Total count of claims passed",
    )
    warnings: Optional[List[str]] = Field(
        default=None,
        description="Upstream warnings if any",
    )


class VerificationPlanPayload(BaseModel):
    """Standardized response payload containing generated verification plans."""

    status: str = Field(
        default="success",
        description="Overall planning status ('success', 'partial_uncertain', 'failed')",
    )
    plans: List[ClaimVerificationPlan] = Field(
        default_factory=list,
        description="List of structured verification plans for each claim",
    )
    total_plans: int = Field(
        default=0,
        description="Total number of verification plans generated",
    )
    source_language: str = Field(
        default="unknown",
        description="Primary language of input claims",
    )
    ocr_uncertainty_noted: bool = Field(
        default=False,
        description="Whether input claims carried OCR uncertainty",
    )
    planning_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata describing planning model and execution parameters",
    )
    warnings: List[str] = Field(
        default_factory=list,
        description="Planning warnings or diagnostic notices",
    )

