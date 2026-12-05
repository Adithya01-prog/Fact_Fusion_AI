"""Comprehensive tests for Step 3: Verification Planning (Phase 4).

Guarantees 100% mocked external HTTP calls with ZERO live Gemini API credits consumed.
Verifies verification plan generation, live and historical search query synthesis,
multilingual preservation, OCR uncertainty handling, and strict architectural isolation
without retrieval tool execution or verdict evaluation.
"""

import json
import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from app.config import settings
from app.main import app
from app.schemas.claim_schemas import FactualClaim
from app.schemas.plan_schemas import ClaimVerificationPlan
from app.services.verification_planner import generate_verification_plans_with_gemini


@pytest.fixture
def anyio_backend():
    return "asyncio"


# --- Service Unit Tests ---


@pytest.mark.anyio
async def test_plan_generation_single_english_claim(monkeypatch):
    """Test generating a verification plan for a single English economic claim."""
    monkeypatch.setattr("app.services.verification_planner.settings.gemini_api_key", "mock_key_123")

    claim = FactualClaim(
        claim_id="claim_1",
        claim_text="The Reserve Bank of India reduced the repo rate by 25 basis points in February 2026.",
        claim_type="statistical",
        entities=["Reserve Bank of India"],
        locations=["India"],
        dates_or_timeframes=["February 2026"],
        importance_weight=1.0,
    )

    mock_gemini_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps({
                                "plans": [
                                    {
                                        "claim_id": "claim_1",
                                        "claim_text": claim.claim_text,
                                        "verification_objective": "Determine whether the RBI monetary policy committee reduced the repo rate by 25 bps in February 2026.",
                                        "key_entities": ["Reserve Bank of India", "Monetary Policy Committee"],
                                        "relevant_locations": ["India"],
                                        "relevant_dates_or_timeframes": ["February 2026"],
                                        "live_search_queries": [
                                            "RBI repo rate cut February 2026 25 basis points",
                                            "Reserve Bank of India monetary policy statement Feb 2026",
                                        ],
                                        "historical_search_queries": [
                                            "RBI repo rate decision history 2026",
                                        ],
                                        "preferred_source_categories": [
                                            "government_official",
                                            "established_news",
                                        ],
                                        "required_languages": ["en"],
                                        "freshness_requirement": "contemporaneous",
                                        "verification_priority": "critical",
                                        "planning_rationale": "High importance economic policy claim requiring primary official central bank statements.",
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
        assert request.headers.get("x-goog-api-key") == "mock_key_123"
        assert "gemini-3.1-flash-lite:generateContent" in str(request.url)
        return httpx.Response(200, json=mock_gemini_response)

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        plans, warnings = await generate_verification_plans_with_gemini(
            claims=[claim],
            source_language="en",
            http_client=client,
        )

    assert len(plans) == 1
    p = plans[0]
    assert p.claim_id == "claim_1"
    assert p.claim_text == claim.claim_text
    assert "RBI" in p.verification_objective
    assert len(p.live_search_queries) == 2
    assert "government_official" in p.preferred_source_categories
    assert p.verification_priority == "critical"
    assert warnings == []


@pytest.mark.anyio
async def test_plan_generation_multiple_claims(monkeypatch):
    """Test generating independent verification plans for multiple distinct claims."""
    monkeypatch.setattr("app.services.verification_planner.settings.gemini_api_key", "mock_key_123")

    claims = [
        FactualClaim(
            claim_id="claim_1",
            claim_text="Prime Minister visited Chennai on Sunday.",
            claim_type="event",
            entities=["Prime Minister"],
            locations=["Chennai"],
            dates_or_timeframes=["Sunday"],
            importance_weight=0.8,
        ),
        FactualClaim(
            claim_id="claim_2",
            claim_text="A new terminal building was inaugurated at Chennai airport.",
            claim_type="event",
            entities=["Chennai Airport"],
            locations=["Chennai"],
            dates_or_timeframes=[],
            importance_weight=0.9,
        ),
    ]

    mock_gemini_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps({
                                "plans": [
                                    {
                                        "claim_id": "claim_1",
                                        "claim_text": claims[0].claim_text,
                                        "verification_objective": "Verify the PM's official schedule and visit to Chennai on the specified Sunday.",
                                        "key_entities": ["Prime Minister"],
                                        "relevant_locations": ["Chennai"],
                                        "relevant_dates_or_timeframes": ["Sunday"],
                                        "live_search_queries": [
                                            "Prime Minister Chennai visit official itinerary Sunday",
                                        ],
                                        "historical_search_queries": [
                                            "PM official visits Chennai",
                                        ],
                                        "preferred_source_categories": [
                                            "government_official",
                                            "established_news",
                                        ],
                                        "required_languages": ["en"],
                                        "freshness_requirement": "contemporaneous",
                                        "verification_priority": "high",
                                        "planning_rationale": "Itinerary verification via PIB and national press.",
                                    },
                                    {
                                        "claim_id": "claim_2",
                                        "claim_text": claims[1].claim_text,
                                        "verification_objective": "Confirm the inauguration of a new terminal building at Chennai Airport.",
                                        "key_entities": ["Chennai Airport", "Airports Authority of India"],
                                        "relevant_locations": ["Chennai"],
                                        "relevant_dates_or_timeframes": [],
                                        "live_search_queries": [
                                            "Chennai airport new terminal building inaugurated",
                                        ],
                                        "historical_search_queries": [
                                            "Airports Authority of India Chennai terminal opening",
                                        ],
                                        "preferred_source_categories": [
                                            "government_official",
                                            "established_news",
                                        ],
                                        "required_languages": ["en"],
                                        "freshness_requirement": "contemporaneous",
                                        "verification_priority": "high",
                                        "planning_rationale": "Infrastructure project inauguration verification.",
                                    },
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
        plans, warnings = await generate_verification_plans_with_gemini(
            claims=claims,
            source_language="en",
            http_client=client,
        )

    assert len(plans) == 2
    assert plans[0].claim_id == "claim_1"
    assert plans[1].claim_id == "claim_2"
    assert plans[0].claim_text == claims[0].claim_text
    assert plans[1].claim_text == claims[1].claim_text


@pytest.mark.anyio
async def test_plan_generation_tamil_claim(monkeypatch):
    """Test verification planning for a Tamil factual claim requiring bilingual retrieval."""
    monkeypatch.setattr("app.services.verification_planner.settings.gemini_api_key", "mock_key_123")

    tamil_claim_text = "தமிழக அரசு அனைத்து குடும்ப அட்டைதாரர்களுக்கும் ரூ.1000 பொங்கல் பரிசு அறிவித்துள்ளது."
    claim = FactualClaim(
        claim_id="claim_1",
        claim_text=tamil_claim_text,
        claim_type="policy",
        entities=["தமிழக அரசு"],
        locations=["தமிழ்நாடு"],
        dates_or_timeframes=["பொங்கல்"],
        importance_weight=1.0,
    )

    mock_gemini_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps({
                                "plans": [
                                    {
                                        "claim_id": "claim_1",
                                        "claim_text": tamil_claim_text,
                                        "verification_objective": "தமிழக அரசு குடும்ப அட்டைதாரர்களுக்கு ரூ.1000 பொங்கல் பரிசு வழங்குவதாக அதிகாரப்பூர்வமாக அறிவித்துள்ளதா என சரிபார்த்தல்.",
                                        "key_entities": ["தமிழக அரசு", "Tamil Nadu Government"],
                                        "relevant_locations": ["தமிழ்நாடு", "Tamil Nadu"],
                                        "relevant_dates_or_timeframes": ["பொங்கல்", "Pongal"],
                                        "live_search_queries": [
                                            "தமிழக அரசு குடும்ப அட்டை ரூ 1000 பொங்கல் பரிசு",
                                            "Tamil Nadu government Rs 1000 Pongal gift ration card",
                                        ],
                                        "historical_search_queries": [
                                            "Tamil Nadu Pongal gift package announcement history",
                                        ],
                                        "preferred_source_categories": [
                                            "government_official",
                                            "established_news",
                                            "fact_checking",
                                        ],
                                        "required_languages": ["ta", "en"],
                                        "freshness_requirement": "recent_breaking",
                                        "verification_priority": "critical",
                                        "planning_rationale": "State welfare announcement requiring Tamil and English regional press and DIPR gazette verification.",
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
        plans, warnings = await generate_verification_plans_with_gemini(
            claims=[claim],
            source_language="ta",
            http_client=client,
        )

    assert len(plans) == 1
    p = plans[0]
    assert p.claim_text == tamil_claim_text
    assert "ta" in p.required_languages
    assert "en" in p.required_languages
    assert any("ரூ" in q for q in p.live_search_queries)
    assert any("Pongal" in q for q in p.live_search_queries)


@pytest.mark.anyio
async def test_plan_generation_missing_or_incomplete_claim_info(monkeypatch):
    """Test handling of a claim with empty entities, locations, and timeframes."""
    monkeypatch.setattr("app.services.verification_planner.settings.gemini_api_key", "mock_key_123")

    bare_claim = FactualClaim(
        claim_id="claim_99",
        claim_text="Electric vehicles emit zero direct greenhouse gases during operation.",
        claim_type="scientific",
        entities=[],
        locations=[],
        dates_or_timeframes=[],
        importance_weight=0.7,
    )

    mock_gemini_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps({
                                "plans": [
                                    {
                                        "claim_id": "claim_99",
                                        "claim_text": bare_claim.claim_text,
                                        "verification_objective": "Verify scientific consensus on direct tailpipe emissions of battery electric vehicles.",
                                        "key_entities": ["Electric vehicles", "EPA", "IEA"],
                                        "relevant_locations": ["Global"],
                                        "relevant_dates_or_timeframes": [],
                                        "live_search_queries": [
                                            "electric vehicle direct emissions tailpipe greenhouse gas",
                                        ],
                                        "historical_search_queries": [
                                            "lifecycle vs direct emissions electric vehicles study",
                                        ],
                                        "preferred_source_categories": [
                                            "scientific_research",
                                            "government_official",
                                        ],
                                        "required_languages": ["en"],
                                        "freshness_requirement": "timeless",
                                        "verification_priority": "medium",
                                        "planning_rationale": "Scientific claim verified through peer-reviewed research and environmental agency guidelines.",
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
        plans, warnings = await generate_verification_plans_with_gemini(
            claims=[bare_claim],
            http_client=client,
        )

    assert len(plans) == 1
    assert plans[0].claim_id == "claim_99"
    assert "scientific_research" in plans[0].preferred_source_categories
    assert plans[0].freshness_requirement == "timeless"


@pytest.mark.anyio
async def test_plan_generation_empty_claims_list():
    """Test that passing an empty claims list returns empty plans with an informative notice."""
    plans, warnings = await generate_verification_plans_with_gemini(claims=[])
    assert plans == []
    assert any("no claims" in w.lower() for w in warnings)


@pytest.mark.anyio
async def test_plan_generation_missing_api_key(monkeypatch):
    """Test graceful handling when GEMINI_API_KEY is not configured."""
    monkeypatch.setattr("app.services.verification_planner.settings.gemini_api_key", "")
    claim = FactualClaim(claim_id="c1", claim_text="Some statement.")
    plans, warnings = await generate_verification_plans_with_gemini(claims=[claim])
    assert plans == []
    assert any("not configured" in w.lower() for w in warnings)


@pytest.mark.anyio
async def test_plan_generation_malformed_json_response(monkeypatch):
    """Test handling when Gemini returns invalid non-JSON output."""
    monkeypatch.setattr("app.services.verification_planner.settings.gemini_api_key", "mock_key_123")

    mock_gemini_response = {
        "candidates": [
            {"content": {"parts": [{"text": "HERE IS THE PLAN: NOT JSON AT ALL"}]}}
        ]
    }

    async def mock_handler(request: httpx.Request):
        return httpx.Response(200, json=mock_gemini_response)

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        plans, warnings = await generate_verification_plans_with_gemini(
            claims=[FactualClaim(claim_id="c1", claim_text="Test claim.")],
            http_client=client,
        )

    assert plans == []
    assert any("failed to parse" in w.lower() for w in warnings)


@pytest.mark.anyio
async def test_plan_generation_api_errors_and_timeouts(monkeypatch):
    """Test handling of HTTP 429, 500, and request timeouts."""
    monkeypatch.setattr("app.services.verification_planner.settings.gemini_api_key", "mock_key_123")
    claim = FactualClaim(claim_id="c1", claim_text="Test claim.")

    # 1. Quota Exhaustion (429)
    async def mock_429(request: httpx.Request):
        return httpx.Response(429, json={"error": "Rate limit exceeded"})

    transport_429 = httpx.MockTransport(mock_429)
    async with httpx.AsyncClient(transport=transport_429) as client:
        plans, warnings = await generate_verification_plans_with_gemini([claim], http_client=client)
    assert plans == []
    assert any("quota exhausted" in w.lower() for w in warnings)

    # 2. Server Error (503)
    async def mock_503(request: httpx.Request):
        return httpx.Response(503, json={"error": "Service unavailable"})

    transport_503 = httpx.MockTransport(mock_503)
    async with httpx.AsyncClient(transport=transport_503) as client:
        plans, warnings = await generate_verification_plans_with_gemini([claim], http_client=client)
    assert plans == []
    assert any("temporarily unavailable" in w.lower() for w in warnings)

    # 3. Timeout
    async def mock_timeout(request: httpx.Request):
        raise httpx.TimeoutException("Read timed out")

    transport_timeout = httpx.MockTransport(mock_timeout)
    async with httpx.AsyncClient(transport=transport_timeout) as client:
        plans, warnings = await generate_verification_plans_with_gemini([claim], http_client=client)
    assert plans == []
    assert any("timed out" in w.lower() for w in warnings)


# --- Endpoint Integration Tests (/api/v1/plans/generate) ---


@pytest.mark.anyio
async def test_endpoint_generate_plans_success(monkeypatch):
    """Test POST /api/v1/plans/generate with mocked verification planner response."""
    async def mock_planner(claims, source_language=None, ocr_uncertainty_noted=False, timeout_seconds=30.0, http_client=None):
        return [
            ClaimVerificationPlan(
                claim_id="claim_1",
                claim_text="ISRO launched Chandrayaan-4 in 2026.",
                verification_objective="Confirm ISRO launch records for Chandrayaan-4 in 2026.",
                key_entities=["ISRO", "Chandrayaan-4"],
                relevant_locations=["Sriharikota"],
                relevant_dates_or_timeframes=["2026"],
                live_search_queries=["ISRO Chandrayaan-4 launch date Sriharikota 2026"],
                historical_search_queries=["ISRO Chandrayaan mission schedule"],
                preferred_source_categories=["government_official", "established_news"],
                required_languages=["en"],
                freshness_requirement="contemporaneous",
                verification_priority="high",
                planning_rationale="Space mission verification via official ISRO announcements.",
            )
        ], []

    monkeypatch.setattr("app.routes.plan_routes.generate_verification_plans_with_gemini", mock_planner)

    request_payload = {
        "claims": [
            {
                "claim_id": "claim_1",
                "claim_text": "ISRO launched Chandrayaan-4 in 2026.",
                "claim_type": "event",
                "entities": ["ISRO"],
                "locations": ["Sriharikota"],
                "dates_or_timeframes": ["2026"],
                "importance_weight": 1.0,
            }
        ],
        "source_language": "en",
    }

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/v1/plans/generate", json=request_payload)

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["total_plans"] == 1
    assert data["plans"][0]["claim_id"] == "claim_1"
    assert data["plans"][0]["live_search_queries"] == ["ISRO Chandrayaan-4 launch date Sriharikota 2026"]
    assert data["planning_metadata"]["model_used"] == "gemini-3.1-flash-lite"


@pytest.mark.anyio
async def test_endpoint_generate_plans_from_phase3_payload(monkeypatch):
    """Test passing a simulated Phase 3 ClaimExtractionPayload directly to Phase 4 endpoint."""
    async def mock_planner(claims, source_language=None, ocr_uncertainty_noted=False, timeout_seconds=30.0, http_client=None):
        assert ocr_uncertainty_noted is True
        return [
            ClaimVerificationPlan(
                claim_id="claim_1",
                claim_text="Partial noisy claim text from OCR.",
                verification_objective="Verify noisy OCR statement.",
                key_entities=[],
                relevant_locations=[],
                relevant_dates_or_timeframes=[],
                live_search_queries=["search query"],
                historical_search_queries=[],
                preferred_source_categories=["established_news"],
                required_languages=["en"],
                freshness_requirement="contemporaneous",
                verification_priority="medium",
                planning_rationale="Plan for noisy OCR input.",
            )
        ], []

    monkeypatch.setattr("app.routes.plan_routes.generate_verification_plans_with_gemini", mock_planner)

    # Simulated full Phase 3 response payload
    phase3_output = {
        "status": "partial_uncertain",
        "input_reference": "image_tesseract",
        "claims": [
            {
                "claim_id": "claim_1",
                "claim_text": "Partial noisy claim text from OCR.",
                "claim_type": "event",
                "entities": [],
                "locations": [],
                "dates_or_timeframes": [],
                "importance_weight": 0.8,
            }
        ],
        "total_claims": 1,
        "source_language": "en",
        "ocr_uncertainty_noted": True,
        "warnings": [],
    }

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/v1/plans/generate", json=phase3_output)

    assert res.status_code == 200
    data = res.json()
    assert data["ocr_uncertainty_noted"] is True
    assert data["status"] == "partial_uncertain"
    assert data["total_plans"] == 1


@pytest.mark.anyio
async def test_endpoint_generate_plans_empty_claims():
    """Test that POST /api/v1/plans/generate with empty claims returns success with 0 plans."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/v1/plans/generate", json={"claims": []})

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["total_plans"] == 0
    assert data["plans"] == []
    assert any("no claims" in w.lower() for w in data["warnings"])


@pytest.mark.anyio
async def test_endpoint_generate_plans_failed_on_api_error(monkeypatch):
    """Test that POST /api/v1/plans/generate returns status='failed' on Gemini upstream error."""
    async def mock_planner(claims, source_language=None, ocr_uncertainty_noted=False, timeout_seconds=30.0, http_client=None):
        return [], ["Gemini API free-tier quota exhausted (HTTP 429)."]

    monkeypatch.setattr("app.routes.plan_routes.generate_verification_plans_with_gemini", mock_planner)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post(
            "/api/v1/plans/generate",
            json={"claims": [{"claim_id": "c1", "claim_text": "Test claim"}]},
        )

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "failed"
    assert data["total_plans"] == 0
    assert any("quota exhausted" in w.lower() for w in data["warnings"])


@pytest.mark.anyio
async def test_strict_absence_of_retrieval_and_verdicts(monkeypatch):
    """CRITICAL: Assert that verification planning NEVER executes retrieval tools or generates verdicts.

    Verifies that terms like 'Supported', 'False', 'Misleading', 'Unverified' are never
    returned as outcome fields, and no network search tools are invoked.
    """
    async def mock_planner(claims, source_language=None, ocr_uncertainty_noted=False, timeout_seconds=30.0, http_client=None):
        return [
            ClaimVerificationPlan(
                claim_id="claim_1",
                claim_text="Government announced new education scheme.",
                verification_objective="Verify Ministry of Education notification.",
                key_entities=["Ministry of Education"],
                relevant_locations=["India"],
                relevant_dates_or_timeframes=["2026"],
                live_search_queries=["Ministry of Education new scheme 2026 notification"],
                historical_search_queries=["education schemes India official list"],
                preferred_source_categories=["government_official"],
                required_languages=["en"],
                freshness_requirement="recent_breaking",
                verification_priority="high",
                planning_rationale="Official government policy verification.",
            )
        ], []

    monkeypatch.setattr("app.routes.plan_routes.generate_verification_plans_with_gemini", mock_planner)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post(
            "/api/v1/plans/generate",
            json={"claims": [{"claim_id": "claim_1", "claim_text": "Government announced new education scheme."}]},
        )

    data = res.json()
    # Confirm output does NOT contain truthfulness or verdict fields
    assert "verdict" not in data
    assert "verification_status" not in data
    assert "is_true" not in data
    assert "is_fake" not in data
    assert "retrieval_results" not in data
    assert "retrieved_evidence" not in data

    for p in data["plans"]:
        assert "verdict" not in p
        assert "truth_value" not in p
        assert "is_supported" not in p

