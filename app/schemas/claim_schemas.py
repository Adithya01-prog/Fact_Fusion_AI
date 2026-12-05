"""Pydantic schemas for Step 2: Claim Extraction."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.schemas.input_schemas import LanguageInfo, OCRMetadata


class FactualClaim(BaseModel):
    """An atomic, independently verifiable factual claim."""

    claim_id: str = Field(..., description="Unique identifier for the claim (e.g., 'claim_1')")
    claim_text: str = Field(
        ..., description="The atomic factual claim statement, preserving original meaning and language"
    )
    claim_type: str = Field(
        default="event",
        description="Category of claim (e.g., 'event', 'statistical', 'quote', 'historical', 'policy', 'other')",
    )
    entities: List[str] = Field(
        default_factory=list,
        description="Key entities, persons, or organizations involved in the claim",
    )
    locations: List[str] = Field(
        default_factory=list,
        description="Geographic places, cities, states, or countries mentioned",
    )
    dates_or_timeframes: List[str] = Field(
        default_factory=list,
        description="Dates, years, or timeframes referenced in the claim",
    )
    importance_weight: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Relative significance of the claim to the overall submission (0.0 to 1.0)",
    )


class ClaimExtractionRequest(BaseModel):
    """Request model for claim extraction, accepting raw text or Phase 2 outputs."""

    text: Optional[str] = Field(
        default=None, description="Direct text input for claim extraction"
    )
    normalized_text: Optional[str] = Field(
        default=None, description="Normalized text payload from Phase 2"
    )
    original_text: Optional[str] = Field(
        default=None, description="Verbatim original input text from Phase 2"
    )
    extracted_text: Optional[str] = Field(
        default=None, description="Raw OCR extracted text from Phase 2"
    )
    input_type: str = Field(
        default="text", description="Origin input type ('text' or 'image')"
    )
    language_info: Optional[LanguageInfo] = Field(
        default=None, description="Language detection metadata from Phase 2"
    )
    ocr_metadata: Optional[OCRMetadata] = Field(
        default=None, description="OCR execution and uncertainty metadata from Phase 2"
    )
    contextual_notes: Optional[str] = Field(
        default=None, description="Optional user or pipeline contextual remarks"
    )

    def get_content_to_extract(self) -> str:
        """Resolve the primary text content to be extracted."""
        content = self.normalized_text or self.text or self.extracted_text or self.original_text or ""
        return content.strip()


class ClaimExtractionPayload(BaseModel):
    """Structured response payload containing extracted atomic claims."""

    status: str = Field(
        default="success", description="Overall extraction status ('success', 'partial_uncertain', 'failed')"
    )
    input_reference: Optional[str] = Field(
        default=None, description="Brief identifier or reference for the submitted input"
    )
    claims: List[FactualClaim] = Field(
        default_factory=list, description="List of atomic, independently verifiable claims"
    )
    total_claims: int = Field(
        default=0, description="Total count of claims extracted"
    )
    source_language: str = Field(
        default="unknown", description="Primary language of the source text ('en', 'ta', 'mixed', 'unknown')"
    )
    extraction_metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Metadata concerning the extraction model and execution"
    )
    ocr_uncertainty_noted: bool = Field(
        default=False, description="Whether input text carries OCR uncertainty flags"
    )
    contextual_notes: Optional[str] = Field(
        default=None, description="Contextual guidance or notes regarding claims"
    )
    warnings: List[str] = Field(
        default_factory=list, description="Processing warnings or limitation notices"
    )

