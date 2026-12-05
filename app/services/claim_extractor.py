"""Claim extraction service using Google Gemini 3.1 Flash Lite via direct async HTTP (httpx).

Extracts atomic factual claims, named entities, locations, and timeframes without
predicting veracity or generating verification verdicts.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple
import httpx

from app.config import settings
from app.schemas.claim_schemas import FactualClaim

CLAIM_EXTRACTION_SYSTEM_PROMPT = (
    "You are an objective claim extraction engine for a fact-checking pipeline.\n"
    "Your sole task is to identify and extract individual, atomic, verifiable factual claims from the provided text.\n\n"
    "Rules:\n"
    "1. Extract ONLY factual statements that can be independently verified against evidence.\n"
    "2. Split compound or multi-part statements into atomic, standalone claims.\n"
    "3. Preserve the exact original meaning and language. If the text is in Tamil, extract the claim in Tamil. Do NOT translate.\n"
    "4. Identify key entities (persons, organizations), locations, and dates/timeframes for each claim.\n"
    "5. Categorize each claim into one of: 'event', 'statistical', 'quote', 'historical', 'policy', 'other'.\n"
    "6. Assign an importance_weight between 0.0 and 1.0 indicating how central the claim is to the overall text.\n"
    "7. Exclude purely subjective opinions, beliefs, rhetoric, greetings, or questions.\n"
    "8. If the text contains OCR artifacts or marked '[unreadable]' sections, do NOT speculate or invent facts.\n"
    "9. CRITICAL: Do NOT evaluate or judge whether claims are true or false. Do NOT generate any verification verdict.\n"
    "10. Output MUST be valid JSON matching this exact structure:\n"
    "{\n"
    '  "claims": [\n'
    "    {\n"
    '      "claim_id": "claim_1",\n'
    '      "claim_text": "verifiable statement",\n'
    '      "claim_type": "event",\n'
    '      "entities": ["entity1"],\n'
    '      "locations": ["location1"],\n'
    '      "dates_or_timeframes": ["2026"],\n'
    '      "importance_weight": 0.9\n'
    "    }\n"
    "  ],\n"
    '  "contextual_notes": "optional overall summary of what was analyzed"\n'
    "}"
)

GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


def clean_gemini_json_response(raw_text: str) -> str:
    """Strip markdown code fence wrappers from LLM JSON response if present."""
    text = raw_text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        return match.group(1).strip()
    return text


async def extract_claims_with_gemini(
    text: str,
    ocr_uncertainty_noted: bool = False,
    timeout_seconds: float = 25.0,
    http_client: Optional[httpx.AsyncClient] = None,
) -> Tuple[List[FactualClaim], Optional[str], List[str]]:
    """Send text to Gemini 3.1 Flash Lite to extract structured factual claims.

    Args:
        text: Normalized text to extract claims from.
        ocr_uncertainty_noted: Flag indicating if the input source has OCR uncertainty.
        timeout_seconds: Request timeout in seconds.
        http_client: Optional injected httpx.AsyncClient for connection pooling and mocking.

    Returns:
        Tuple of (claims_list, contextual_notes, warnings_list).
    """
    warnings: List[str] = []

    if not text or not text.strip():
        return [], None, ["Input text is empty. No claims extracted."]

    if not settings.is_gemini_configured:
        warnings.append("Gemini API key is not configured in local environment (.env).")
        return [], None, warnings

    uncertainty_context = ""
    if ocr_uncertainty_noted:
        uncertainty_context = (
            "\nNOTE: The input text was generated via OCR and may contain minor noise or unreadable segments. "
            "Do not treat garbled text as facts."
        )

    user_prompt = f"Analyze the following text and extract all atomic factual claims in JSON format:{uncertainty_context}\n\n---\n{text}\n---"

    payload: Dict[str, Any] = {
        "contents": [
            {
                "parts": [
                    {"text": CLAIM_EXTRACTION_SYSTEM_PROMPT},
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

    async def _send_request(client: httpx.AsyncClient) -> Tuple[List[FactualClaim], Optional[str], List[str]]:
        try:
            response = await client.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout_seconds,
            )

            if response.status_code == 429:
                return [], None, ["Gemini API free-tier quota exhausted (HTTP 429)."]
            elif response.status_code in (401, 403):
                return [], None, ["Gemini API authentication rejected. Please check your GEMINI_API_KEY."]
            elif response.status_code >= 500:
                return [], None, [f"Gemini API service temporarily unavailable (HTTP {response.status_code})."]

            response.raise_for_status()

            data = response.json()
            candidates = data.get("candidates", [])
            if not candidates:
                return [], None, ["Gemini returned no response candidates."]

            parts = candidates[0].get("content", {}).get("parts", [])
            if not parts:
                return [], None, ["Gemini returned empty content."]

            raw_json_str = parts[0].get("text", "").strip()
            cleaned_json = clean_gemini_json_response(raw_json_str)

            try:
                parsed_data = json.loads(cleaned_json)
            except json.JSONDecodeError as err:
                return [], None, [f"Failed to parse Gemini response as JSON: {str(err)}"]

            raw_claims = parsed_data.get("claims", [])
            contextual_notes = parsed_data.get("contextual_notes")

            validated_claims: List[FactualClaim] = []
            for i, c in enumerate(raw_claims):
                try:
                    # Guarantee unique claim_id if missing or non-string
                    if not c.get("claim_id"):
                        c["claim_id"] = f"claim_{i + 1}"
                    claim_obj = FactualClaim(**c)
                    validated_claims.append(claim_obj)
                except Exception as val_err:
                    warnings.append(f"Skipping malformed claim entry: {str(val_err)}")

            return validated_claims, contextual_notes, warnings

        except httpx.TimeoutException:
            return [], None, [f"Gemini API request timed out after {timeout_seconds} seconds."]
        except httpx.RequestError as exc:
            return [], None, [f"Network error communicating with Gemini API: {type(exc).__name__}"]
        except Exception as exc:
            return [], None, [f"Unexpected error during claim extraction: {str(exc)}"]

    if http_client is not None:
        return await _send_request(http_client)
    else:
        async with httpx.AsyncClient() as client:
            return await _send_request(client)

