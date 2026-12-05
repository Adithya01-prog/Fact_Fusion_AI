"""FastAPI routing endpoint for Step 2: Claim Extraction."""

from fastapi import APIRouter, HTTPException, status

from app.config import settings
from app.schemas.claim_schemas import ClaimExtractionPayload, ClaimExtractionRequest
from app.services.claim_extractor import extract_claims_with_gemini
from app.services.language_detection import detect_language

router = APIRouter(prefix="/api/v1/claims", tags=["Claim Extraction"])


@router.post(
    "/extract",
    response_model=ClaimExtractionPayload,
    status_code=status.HTTP_200_OK,
    summary="Extract atomic factual claims and entities from normalized text or Phase 2 outputs",
)
async def extract_claims(request: ClaimExtractionRequest) -> ClaimExtractionPayload:
    """Extract atomic factual claims, named entities, locations, and timeframes.

    Accepts direct text or standardized output payloads from Phase 2 (Text or Image).
    Strictly isolates factual claim extraction without generating verification verdicts.
    """
    content = request.get_content_to_extract()
    if not content:
        raise HTTPException(
            status_code=422,
            detail="No text content provided for claim extraction.",
        )

    # Determine source language
    if request.language_info and request.language_info.primary_language:
        source_lang = request.language_info.primary_language
    else:
        lang_res = detect_language(content)
        source_lang = lang_res.primary_language

    # Check for OCR uncertainty in incoming metadata
    ocr_uncertainty = False
    if request.ocr_metadata and request.ocr_metadata.uncertainty_flag:
        ocr_uncertainty = True

    # Call Gemini claim extractor
    claims, notes, warnings = await extract_claims_with_gemini(
        text=content,
        ocr_uncertainty_noted=ocr_uncertainty,
    )

    # Determine overall status
    if not claims and bool(warnings):
        overall_status = "failed"
    elif ocr_uncertainty or bool(warnings):
        overall_status = "partial_uncertain"
    else:
        overall_status = "success"

    # Input reference derivation
    input_ref = request.input_type
    if request.ocr_metadata:
        input_ref = f"image_{request.ocr_metadata.selected_engine}"

    extraction_meta = {
        "model_used": settings.gemini_claim_model,
        "input_type": request.input_type,
        "content_length_chars": len(content),
    }

    return ClaimExtractionPayload(
        status=overall_status,
        input_reference=input_ref,
        claims=claims,
        total_claims=len(claims),
        source_language=source_lang,
        extraction_metadata=extraction_meta,
        ocr_uncertainty_noted=ocr_uncertainty,
        contextual_notes=notes or request.contextual_notes,
        warnings=warnings,
    )
