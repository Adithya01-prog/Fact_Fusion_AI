"""FastAPI routing endpoint for Step 3: Verification Planning (Phase 4)."""

from fastapi import APIRouter, status

from app.config import settings
from app.schemas.plan_schemas import VerificationPlanPayload, VerificationPlanRequest
from app.services.verification_planner import generate_verification_plans_with_gemini

router = APIRouter(prefix="/api/v1/plans", tags=["Verification Planning"])


@router.post(
    "/generate",
    response_model=VerificationPlanPayload,
    status_code=status.HTTP_200_OK,
    summary="Generate structured verification plans and search queries for factual claims",
)
async def generate_plans(request: VerificationPlanRequest) -> VerificationPlanPayload:
    """Generate focused verification plans for input factual claims.

    Accepts structured claims from Phase 3 (Claim Extraction) and formulates
    targeted search queries, source priorities, and retrieval strategies.
    Strictly isolated: does NOT execute retrieval or assess truthfulness.
    """
    claims = request.claims

    # Handle empty claims list cleanly
    if not claims:
        return VerificationPlanPayload(
            status="success",
            plans=[],
            total_plans=0,
            source_language=request.source_language or "unknown",
            ocr_uncertainty_noted=request.ocr_uncertainty_noted,
            planning_metadata={
                "model_used": settings.gemini_claim_model,
                "total_claims_input": 0,
                "total_plans_generated": 0,
            },
            warnings=["No claims provided for verification planning."],
        )

    source_lang = request.source_language or "unknown"

    # Invoke Gemini verification planning service
    plans, warnings = await generate_verification_plans_with_gemini(
        claims=claims,
        source_language=request.source_language,
        ocr_uncertainty_noted=request.ocr_uncertainty_noted,
    )

    # Determine top-level status
    if not plans and bool(warnings):
        overall_status = "failed"
    elif request.ocr_uncertainty_noted or bool(warnings):
        overall_status = "partial_uncertain"
    else:
        overall_status = "success"

    planning_meta = {
        "model_used": settings.gemini_claim_model,
        "total_claims_input": len(claims),
        "total_plans_generated": len(plans),
    }

    return VerificationPlanPayload(
        status=overall_status,
        plans=plans,
        total_plans=len(plans),
        source_language=source_lang,
        ocr_uncertainty_noted=request.ocr_uncertainty_noted,
        planning_metadata=planning_meta,
        warnings=warnings,
    )

