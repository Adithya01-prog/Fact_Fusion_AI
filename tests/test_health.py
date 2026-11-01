"""Unit test for the FastAPI /health endpoint."""

import pytest
from httpx import ASGITransport, AsyncClient
from app.main import app
from app.config import settings


@pytest.mark.anyio
async def test_health_endpoint_success():
    """Verify that /health returns HTTP 200 with expected structure and no credential leakage."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    data = response.json()

    # Verify expected fields
    assert data["status"] == "healthy"
    assert data["app_name"] == "FactFusion AI"
    assert data["version"] == "0.1.0"
    assert "configuration" in data

    config = data["configuration"]
    assert config["max_agent_retries"] == 1
    assert "credentials_status" in config
    assert config["ocr_settings"]["gemini_vision_model"] == "gemini-3.1-flash-lite"

    # Strict Security Check: Verify that no sensitive key strings are leaked
    raw_response_text = response.text
    if settings.gemini_api_key:
        assert settings.gemini_api_key not in raw_response_text
    if settings.tavily_api_key:
        assert settings.tavily_api_key not in raw_response_text
    if settings.google_fact_check_api_key:
        assert settings.google_fact_check_api_key not in raw_response_text

