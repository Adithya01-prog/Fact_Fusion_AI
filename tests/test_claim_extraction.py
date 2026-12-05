"""Comprehensive tests for Step 2: Claim Extraction (Phase 3).

Guarantees 100% mocked external HTTP calls with ZERO live Gemini API credits consumed.
Verifies atomic claim splitting, entity/location/date extraction, multilingual preservation,
OCR uncertainty handling, and strict absence of truthfulness verdicts.
"""

import json
import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from app.config import settings
from app.main import app
from app.schemas.claim_schemas import FactualClaim
from app.services.claim_extractor import clean_gemini_json_response, extract_claims_with_gemini


@pytest.fixture
def anyio_backend():
    return "asyncio"


# --- Service Unit Tests ---


def test_clean_gemini_json_response():
    """Verify stripping of markdown code fences from LLM responses."""
    raw_fence = "```json\n{\n  \"claims\": []\n}\n```"
    assert clean_gemini_json_response(raw_fence) == '{\n  "claims": []\n}'

    plain = '{"claims": []}'
    assert clean_gemini_json_response(plain) == plain


@pytest.mark.anyio
async def test_extract_claims_empty_text():
    """Test that empty or whitespace-only input returns empty claims with a warning."""
    claims, notes, warnings = await extract_claims_with_gemini("")
    assert claims == []
    assert any("empty" in w.lower() for w in warnings)

    claims_ws, _, _ = await extract_claims_with_gemini("   \n\t ")
    assert claims_ws == []


@pytest.mark.anyio
async def test_extract_claims_missing_api_key(monkeypatch):
    """Test graceful handling when GEMINI_API_KEY is not configured."""
    monkeypatch.setattr("app.services.claim_extractor.settings.gemini_api_key", "")
    claims, notes, warnings = await extract_claims_with_gemini("Some verifiable news claim")
    assert claims == []
    assert any("not configured" in w.lower() for w in warnings)


@pytest.mark.anyio
async def test_extract_claims_single_factual_claim(monkeypatch):
    """Test extracting a single atomic factual claim with entities, locations, and timeframes."""
    monkeypatch.setattr("app.services.claim_extractor.settings.gemini_api_key", "mock_key_123")

    mock_gemini_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps({
                                "claims": [
                                    {
                                        "claim_id": "claim_1",
                                        "claim_text": "The Reserve Bank of India reduced the repo rate by 25 basis points in February 2026.",
                                        "claim_type": "statistical",
                                        "entities": ["Reserve Bank of India"],
                                        "locations": ["India"],
                                        "dates_or_timeframes": ["February 2026"],
                                        "importance_weight": 1.0,
                                    }
                                ],
                                "contextual_notes": "Single economic policy statement.",
                            })
                        }
                    ]
                }
            }
        ]
    }

    async def mock_handler(request: httpx.Request):
        assert request.headers.get("x-goog-api-key") == "mock_key_123"
        assert "gemini-3.1-flash-lite:generateContent" in str(request.url)
        return httpx.Response(200, json=mock_gemini_response)

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        claims, notes, warnings = await extract_claims_with_gemini(
            "The Reserve Bank of India reduced the repo rate by 25 basis points in February 2026.",
            http_client=client,
        )

    assert len(claims) == 1
    c = claims[0]
    assert c.claim_id == "claim_1"
    assert "Reserve Bank of India" in c.entities
    assert "February 2026" in c.dates_or_timeframes
    assert c.claim_type == "statistical"
    assert c.importance_weight == 1.0
    assert notes == "Single economic policy statement."
    assert warnings == []


@pytest.mark.anyio
async def test_compound_statement_splitting_and_multiple_claims(monkeypatch):
    """Test that compound sentences with multiple assertions are cleanly split into atomic claims."""
    monkeypatch.setattr("app.services.claim_extractor.settings.gemini_api_key", "mock_key_123")

    mock_gemini_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps({
                                "claims": [
                                    {
                                        "claim_id": "claim_1",
                                        "claim_text": "Prime Minister Narendra Modi visited Chennai on Sunday.",
                                        "claim_type": "event",
                                        "entities": ["Narendra Modi"],
                                        "locations": ["Chennai"],
                                        "dates_or_timeframes": ["Sunday"],
                                        "importance_weight": 0.8,
                                    },
                                    {
                                        "claim_id": "claim_2",
                                        "claim_text": "Prime Minister Narendra Modi inaugurated a new airport terminal costing Rs 1,200 crore.",
                                        "claim_type": "event",
                                        "entities": ["Narendra Modi"],
                                        "locations": ["Chennai"],
                                        "dates_or_timeframes": ["Sunday"],
                                        "importance_weight": 1.0,
                                    },
                                ],
                                "contextual_notes": "Split compound political itinerary statement.",
                            })
                        }
                    ]
                }
            }
        ]
    }

    async def mock_handler(request: httpx.Request):
        return httpx.Response(200, json=mock_gemini_response)

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        claims, notes, _ = await extract_claims_with_gemini(
            "Prime Minister Narendra Modi visited Chennai on Sunday and inaugurated a new airport terminal costing Rs 1,200 crore.",
            http_client=client,
        )

    assert len(claims) == 2
    assert claims[0].claim_text == "Prime Minister Narendra Modi visited Chennai on Sunday."
    assert "1,200 crore" in claims[1].claim_text
    assert claims[0].claim_id == "claim_1"
    assert claims[1].claim_id == "claim_2"


@pytest.mark.anyio
async def test_extract_claims_tamil_language_preservation(monkeypatch):
    """Test that Tamil claims are preserved in Tamil script without auto-translation."""
    monkeypatch.setattr("app.services.claim_extractor.settings.gemini_api_key", "mock_key_123")

    tamil_statement = "தமிழக அரசு அனைத்து குடும்ப அட்டைதாரர்களுக்கும் ரூ.1000 பொங்கல் பரிசு அறிவித்துள்ளது."

    mock_gemini_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps({
                                "claims": [
                                    {
                                        "claim_id": "claim_1",
                                        "claim_text": tamil_statement,
                                        "claim_type": "policy",
                                        "entities": ["தமிழக அரசு"],
                                        "locations": ["தமிழ்நாடு"],
                                        "dates_or_timeframes": ["பொங்கல்"],
                                        "importance_weight": 1.0,
                                    }
                                ],
                                "contextual_notes": "Tamil state welfare announcement.",
                            })
                        }
                    ]
                }
            }
        ]
    }

    async def mock_handler(request: httpx.Request):
        return httpx.Response(200, json=mock_gemini_response)

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        claims, _, _ = await extract_claims_with_gemini(tamil_statement, http_client=client)

    assert len(claims) == 1
    assert claims[0].claim_text == tamil_statement
    assert "தமிழக அரசு" in claims[0].entities


@pytest.mark.anyio
async def test_extract_claims_mixed_language(monkeypatch):
    """Test claim extraction on bilingual English and Tamil text."""
    monkeypatch.setattr("app.services.claim_extractor.settings.gemini_api_key", "mock_key_123")

    mock_gemini_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps({
                                "claims": [
                                    {
                                        "claim_id": "claim_1",
                                        "claim_text": "Chennai Metro Rail announced that Phase 2 பணிகள் will be completed by 2026.",
                                        "claim_type": "event",
                                        "entities": ["Chennai Metro Rail"],
                                        "locations": ["Chennai"],
                                        "dates_or_timeframes": ["2026"],
                                        "importance_weight": 0.9,
                                    }
                                ]
                            })
                        }
                    ]
                }
            }
        ]
    }

    async def mock_handler(request: httpx.Request):
        return httpx.Response(200, json=mock_gemini_response)

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        claims, _, _ = await extract_claims_with_gemini(
            "Chennai Metro Rail announced that Phase 2 பணிகள் will be completed by 2026.",
            http_client=client,
        )

    assert len(claims) == 1
    assert "பணிகள்" in claims[0].claim_text
    assert "Chennai Metro Rail" in claims[0].entities


@pytest.mark.anyio
async def test_extract_claims_malformed_json_handling(monkeypatch):
    """Test graceful handling when LLM returns unparseable text instead of valid JSON."""
    monkeypatch.setattr("app.services.claim_extractor.settings.gemini_api_key", "mock_key_123")

    mock_gemini_response = {
        "candidates": [
            {"content": {"parts": [{"text": "THIS IS NOT VALID JSON AT ALL {"}]}}
        ]
    }

    async def mock_handler(request: httpx.Request):
        return httpx.Response(200, json=mock_gemini_response)

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        claims, _, warnings = await extract_claims_with_gemini("Some text", http_client=client)

    assert claims == []
    assert any("failed to parse" in w.lower() for w in warnings)


@pytest.mark.anyio
async def test_extract_claims_api_error_and_timeout(monkeypatch):
    """Test handling of HTTP 429 quota exhaustion and timeout errors."""
    monkeypatch.setattr("app.services.claim_extractor.settings.gemini_api_key", "mock_key_123")

    # 1. Test 429 Quota Exhaustion
    async def mock_handler_429(request: httpx.Request):
        return httpx.Response(429, json={"error": {"message": "Resource has been exhausted"}})

    transport_429 = httpx.MockTransport(mock_handler_429)
    async with httpx.AsyncClient(transport=transport_429) as client:
        claims, _, warnings = await extract_claims_with_gemini("Test", http_client=client)
    assert claims == []
    assert any("quota exhausted" in w.lower() for w in warnings)

    # 2. Test Timeout
    async def mock_handler_timeout(request: httpx.Request):
        raise httpx.TimeoutException("Read timed out")

    transport_timeout = httpx.MockTransport(mock_handler_timeout)
    async with httpx.AsyncClient(transport=transport_timeout) as client:
        claims, _, warnings = await extract_claims_with_gemini("Test", http_client=client)
    assert claims == []
    assert any("timed out" in w.lower() for w in warnings)


# --- Endpoint Integration Tests (/api/v1/claims/extract) ---


@pytest.mark.anyio
async def test_endpoint_extract_claims_success(monkeypatch):
    """Test POST /api/v1/claims/extract end-to-end with mock Gemini response."""
    async def mock_gemini(text, ocr_uncertainty_noted=False, timeout_seconds=25.0, http_client=None):
        return [
            FactualClaim(
                claim_id="claim_1",
                claim_text="ISRO successfully launched the Chandrayaan-4 mission in 2026.",
                claim_type="event",
                entities=["ISRO"],
                locations=["Sriharikota"],
                dates_or_timeframes=["2026"],
                importance_weight=1.0,
            )
        ], "Scientific launch announcement", []

    monkeypatch.setattr("app.routes.claim_routes.extract_claims_with_gemini", mock_gemini)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        payload = {
            "text": "ISRO successfully launched the Chandrayaan-4 mission in 2026.",
            "input_type": "text",
        }
        res = await client.post("/api/v1/claims/extract", json=payload)

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["total_claims"] == 1
    assert data["claims"][0]["entities"] == ["ISRO"]
    assert data["claims"][0]["claim_id"] == "claim_1"
    assert data["source_language"] == "en"
    assert data["extraction_metadata"]["model_used"] == "gemini-3.1-flash-lite"


@pytest.mark.anyio
async def test_endpoint_extract_claims_from_phase2_ocr_payload(monkeypatch):
    """Test passing a simulated Phase 2 ImageInputResponse payload with OCR uncertainty."""
    async def mock_gemini(text, ocr_uncertainty_noted=False, timeout_seconds=25.0, http_client=None):
        assert ocr_uncertainty_noted is True
        return [
            FactualClaim(
                claim_id="claim_1",
                claim_text="Election Commission announced polling dates for state assembly.",
                claim_type="event",
                entities=["Election Commission"],
                locations=["State"],
                dates_or_timeframes=[],
                importance_weight=0.9,
            )
        ], None, []

    monkeypatch.setattr("app.routes.claim_routes.extract_claims_with_gemini", mock_gemini)

    # Simulated Phase 2 Image payload
    phase2_payload = {
        "normalized_text": "Election Commission announced polling dates for state assembly.",
        "input_type": "image",
        "language_info": {
            "primary_language": "en",
            "detected_languages": ["en"],
            "script_distribution": {"english_ratio": 1.0, "tamil_ratio": 0.0},
        },
        "ocr_metadata": {
            "primary_engine": "tesseract",
            "selected_engine": "tesseract",
            "uncertainty_flag": True,  # OCR uncertainty flag present!
            "warnings": ["Low confidence OCR words detected"],
        },
    }

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/v1/claims/extract", json=phase2_payload)

    assert res.status_code == 200
    data = res.json()
    assert data["ocr_uncertainty_noted"] is True
    assert data["status"] == "partial_uncertain"
    assert data["total_claims"] == 1


@pytest.mark.anyio
async def test_endpoint_empty_input_rejected():
    """Test that POST /api/v1/claims/extract with no content returns HTTP 422."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/v1/claims/extract", json={"text": ""})
        res_ws = await client.post("/api/v1/claims/extract", json={"text": "   \n  "})

    assert res.status_code == 422
    assert res_ws.status_code == 422


@pytest.mark.anyio
async def test_strict_absence_of_truthfulness_verdicts(monkeypatch):
    """CRITICAL: Assert that claim extraction NEVER generates verification verdicts.

    Verifies that terms like 'Supported', 'False', 'Misleading', 'Unverified' are never
    returned as outcome fields in the extraction response.
    """
    async def mock_gemini(text, ocr_uncertainty_noted=False, timeout_seconds=25.0, http_client=None):
        return [
            FactualClaim(
                claim_id="claim_1",
                claim_text="Government announced a subsidy reduction in 2026.",
                claim_type="policy",
                entities=["Government"],
                locations=[],
                dates_or_timeframes=["2026"],
                importance_weight=1.0,
            )
        ], None, []

    monkeypatch.setattr("app.routes.claim_routes.extract_claims_with_gemini", mock_gemini)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/v1/claims/extract", json={"text": "Government announced a subsidy reduction in 2026."})

    data = res.json()
    # Confirm output does NOT contain truthfulness fields
    assert "verdict" not in data
    assert "verification_status" not in data
    assert "is_true" not in data
    assert "is_fake" not in data

    for c in data["claims"]:
        assert "verdict" not in c
        assert "truth_value" not in c


@pytest.mark.anyio
async def test_endpoint_status_failed_on_unconfigured_api_key(monkeypatch):
    """Test that POST /api/v1/claims/extract returns status='failed' when GEMINI_API_KEY is not configured."""
    async def mock_gemini(text, ocr_uncertainty_noted=False, timeout_seconds=25.0, http_client=None):
        return [], None, ["Gemini API key is not configured in local environment (.env)."]

    monkeypatch.setattr("app.routes.claim_routes.extract_claims_with_gemini", mock_gemini)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/v1/claims/extract", json={"text": "Some text to verify"})

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "failed"
    assert data["total_claims"] == 0
    assert any("not configured" in w.lower() for w in data["warnings"])


@pytest.mark.anyio
async def test_endpoint_status_failed_on_gemini_5xx(monkeypatch):
    """Test that POST /api/v1/claims/extract returns status='failed' on Gemini 5xx server errors."""
    async def mock_gemini(text, ocr_uncertainty_noted=False, timeout_seconds=25.0, http_client=None):
        return [], None, ["Gemini API service temporarily unavailable (HTTP 503)."]

    monkeypatch.setattr("app.routes.claim_routes.extract_claims_with_gemini", mock_gemini)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/v1/claims/extract", json={"text": "Some text to verify"})

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "failed"
    assert data["total_claims"] == 0
    assert any("temporarily unavailable" in w.lower() for w in data["warnings"])


@pytest.mark.anyio
async def test_endpoint_status_failed_on_network_timeout(monkeypatch):
    """Test that POST /api/v1/claims/extract returns status='failed' on network timeout."""
    async def mock_gemini(text, ocr_uncertainty_noted=False, timeout_seconds=25.0, http_client=None):
        return [], None, ["Gemini API request timed out after 25.0 seconds."]

    monkeypatch.setattr("app.routes.claim_routes.extract_claims_with_gemini", mock_gemini)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/v1/claims/extract", json={"text": "Some text to verify"})

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "failed"
    assert data["total_claims"] == 0
    assert any("timed out" in w.lower() for w in data["warnings"])


@pytest.mark.anyio
async def test_endpoint_status_success_on_zero_claims(monkeypatch):
    """Test that clean input containing zero factual claims returns status='success' with 0 claims."""
    async def mock_gemini(text, ocr_uncertainty_noted=False, timeout_seconds=25.0, http_client=None):
        return [], "Text contains purely subjective feelings.", []

    monkeypatch.setattr("app.routes.claim_routes.extract_claims_with_gemini", mock_gemini)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/v1/claims/extract", json={"text": "I feel very happy today!"})

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["total_claims"] == 0
    assert data["claims"] == []
    assert data["warnings"] == []


@pytest.mark.anyio
async def test_endpoint_status_partial_uncertain_on_zero_claims_with_ocr_uncertainty(monkeypatch):
    """Test that zero claims with OCR uncertainty returns status='partial_uncertain'."""
    async def mock_gemini(text, ocr_uncertainty_noted=False, timeout_seconds=25.0, http_client=None):
        return [], "No claims found in noisy OCR segment.", []

    monkeypatch.setattr("app.routes.claim_routes.extract_claims_with_gemini", mock_gemini)

    phase2_payload = {
        "normalized_text": "Random noisy text",
        "input_type": "image",
        "ocr_metadata": {
            "primary_engine": "tesseract",
            "selected_engine": "tesseract",
            "uncertainty_flag": True,
        },
    }

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/v1/claims/extract", json=phase2_payload)

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "partial_uncertain"
    assert data["total_claims"] == 0
    assert data["ocr_uncertainty_noted"] is True

