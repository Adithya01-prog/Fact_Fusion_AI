"""Verification planning service using Google Gemini 3.1 Flash Lite via direct async HTTP (httpx).

Step 3 of 8: Generates structured verification strategies, search queries, and source
recommendations for factual claims without performing retrieval or judging veracity.
"""

import json
from typing import Any, Dict, List, Optional, Tuple
import httpx

from app.config import settings
from app.schemas.claim_schemas import FactualClaim
from app.schemas.plan_schemas import ClaimVerificationPlan
from app.services.claim_extractor import clean_gemini_json_response

VERIFICATION_PLANNING_SYSTEM_PROMPT = (
    "You are an expert verification planning engine for an evidence-based fact-checking architecture.\n"
    "Your sole task is to generate a comprehensive, structured verification plan for each factual claim provided.\n\n"
    "Rules:\n"
    "1. For each input claim, generate a dedicated verification plan.\n"
    "2. Preserve the exact 'claim_id' and 'claim_text' from the input.\n"
    "3. Define a clear, concrete 'verification_objective' stating what fact, event, metric, or relationship must be substantiated or refuted.\n"
    "4. Identify key entities, locations, and dates/timeframes to anchor search filters.\n"
    "5. Generate 2 to 4 focused 'live_search_queries' for real-time web retrieval (e.g. Tavily). "
    "Include specific keywords, names, action verbs, and dates. Avoid conversational phrasing. "
    "For non-English claims (e.g. Tamil), provide queries in BOTH the original language AND English to maximize retrieval of official reports.\n"
    "6. Generate 1 to 3 'historical_search_queries' for fact-checking databases, previous debunks, and RAG archives.\n"
    "7. Select 'preferred_source_categories' from: 'government_official', 'established_news', 'fact_checking', 'scientific_research', 'primary_record', 'other'.\n"
    "8. Specify 'required_languages' (e.g. ['en'], ['ta'], or ['en', 'ta']).\n"
    "9. Set 'freshness_requirement' to one of: 'recent_breaking', 'contemporaneous', 'historical', 'timeless'.\n"
    "10. Assign 'verification_priority' to one of: 'critical', 'high', 'medium', 'low', considering the claim's importance weight.\n"
    "11. Provide a concise 'planning_rationale' explaining the strategic retrieval choices.\n"
    "12. CRITICAL ARCHITECTURAL BOUNDARY: Do NOT evaluate or judge whether the claim is true or false. Do NOT generate any verdict (such as Supported, False, Misleading, Unverified). Do NOT execute any searches.\n"
    "13. Output MUST be valid JSON matching this exact structure:\n"
    "{\n"
    '  "plans": [\n'
    "    {\n"
    '      "claim_id": "claim_1",\n'
    '      "claim_text": "verbatim claim statement",\n'
    '      "verification_objective": "Determine whether...",\n'
    '      "key_entities": ["Entity1"],\n'
    '      "relevant_locations": ["Location1"],\n'
    '      "relevant_dates_or_timeframes": ["2026"],\n'
    '      "live_search_queries": ["query 1", "query 2"],\n'
    '      "historical_search_queries": ["historical query 1"],\n'
    '      "preferred_source_categories": ["government_official", "established_news"],\n'
    '      "required_languages": ["en"],\n'
    '      "freshness_requirement": "contemporaneous",\n'
    '      "verification_priority": "high",\n'
    '      "planning_rationale": "Rationale explaining why..."\n'
    "    }\n"
    "  ]\n"
    "}"
)

GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


async def generate_verification_plans_with_gemini(
    claims: List[FactualClaim],
    source_language: Optional[str] = None,
    ocr_uncertainty_noted: bool = False,
    timeout_seconds: float = 30.0,
    http_client: Optional[httpx.AsyncClient] = None,
) -> Tuple[List[ClaimVerificationPlan], List[str]]:
    """Send factual claims to Gemini 3.1 Flash Lite to formulate structured verification plans.

    Args:
        claims: List of factual claims extracted in Step 2.
        source_language: Primary language of claims.
        ocr_uncertainty_noted: Whether input claims had OCR uncertainty noted.
        timeout_seconds: HTTP request timeout.
        http_client: Optional injected AsyncClient for connection pooling and mocking.

    Returns:
        Tuple of (validated_plans_list, warnings_list).
    """
    warnings: List[str] = []

    if not claims:
        return [], ["No claims provided for verification planning."]

    if not settings.is_gemini_configured:
        warnings.append("Gemini API key is not configured in local environment (.env).")
        return [], warnings

    # Prepare claims context for LLM prompt
    claims_payload_data = [c.model_dump() for c in claims]
    claims_json_str = json.dumps(claims_payload_data, ensure_ascii=False, indent=2)

    uncertainty_note = ""
    if ocr_uncertainty_noted:
        uncertainty_note = (
            "\nNOTE: Some claims may have originated from OCR with potential noise. "
            "Ensure search queries focus on core verifiable assertions rather than potential OCR artifacts."
        )

    lang_note = f"Source Language: {source_language}\n" if source_language else ""

    user_prompt = (
        f"{lang_note}Generate structured verification plans for the following factual claims:{uncertainty_note}\n\n"
        f"---\n{claims_json_str}\n---"
    )

    payload: Dict[str, Any] = {
        "contents": [
            {
                "parts": [
                    {"text": VERIFICATION_PLANNING_SYSTEM_PROMPT},
                    {"text": user_prompt},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "maxOutputTokens": 4096,
        },
    }

    url = f"{GEMINI_API_BASE_URL}/{settings.gemini_claim_model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": settings.gemini_api_key,
    }

    async def _send_request(client: httpx.AsyncClient) -> Tuple[List[ClaimVerificationPlan], List[str]]:
        try:
            response = await client.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout_seconds,
            )

            if response.status_code == 429:
                return [], ["Gemini API free-tier quota exhausted (HTTP 429)."]
            elif response.status_code in (401, 403):
                return [], ["Gemini API authentication rejected. Please check your GEMINI_API_KEY."]
            elif response.status_code >= 500:
                return [], [f"Gemini API service temporarily unavailable (HTTP {response.status_code})."]

            response.raise_for_status()

            data = response.json()
            candidates = data.get("candidates", [])
            if not candidates:
                return [], ["Gemini returned no response candidates for planning."]

            parts = candidates[0].get("content", {}).get("parts", [])
            if not parts:
                return [], ["Gemini returned empty content for planning."]

            raw_json_str = parts[0].get("text", "").strip()
            cleaned_json = clean_gemini_json_response(raw_json_str)

            try:
                parsed_data = json.loads(cleaned_json)
            except json.JSONDecodeError as err:
                return [], [f"Failed to parse Gemini planning response as JSON: {str(err)}"]

            raw_plans = parsed_data.get("plans", [])
            if not isinstance(raw_plans, list):
                return [], ["Invalid response structure: 'plans' must be a list."]

            # Index input claims by claim_id for alignment and preservation
            claims_by_id = {c.claim_id: c for c in claims}
            claims_by_index = {i: c for i, c in enumerate(claims)}

            validated_plans: List[ClaimVerificationPlan] = []
            for i, p in enumerate(raw_plans):
                try:
                    if not isinstance(p, dict):
                        warnings.append(f"Skipping non-dictionary plan at index {i}.")
                        continue

                    # Guarantee alignment with original claim
                    cid = p.get("claim_id")
                    matched_claim = claims_by_id.get(cid) or claims_by_index.get(i)

                    if matched_claim:
                        if not p.get("claim_id"):
                            p["claim_id"] = matched_claim.claim_id
                        # Strictly preserve original verbatim claim text
                        p["claim_text"] = matched_claim.claim_text

                    # Validate plan schema
                    plan_obj = ClaimVerificationPlan(**p)
                    validated_plans.append(plan_obj)
                except Exception as val_err:
                    warnings.append(f"Skipping malformed verification plan at index {i}: {str(val_err)}")

            return validated_plans, warnings

        except httpx.TimeoutException:
            return [], [f"Gemini API planning request timed out after {timeout_seconds} seconds."]
        except httpx.RequestError as exc:
            return [], [f"Network error communicating with Gemini API during planning: {type(exc).__name__}"]
        except Exception as exc:
            return [], [f"Unexpected error during verification planning: {str(exc)}"]

    if http_client is not None:
        return await _send_request(http_client)
    else:
        async with httpx.AsyncClient() as client:
            return await _send_request(client)

