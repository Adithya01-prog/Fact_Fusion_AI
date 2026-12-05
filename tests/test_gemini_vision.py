"""Unit tests for Gemini Vision HTTP client (mocking all external HTTP calls).

Guarantees ZERO API credits are consumed during automated test execution.
"""

import httpx
import pytest

from app.services.gemini_vision_service import transcribe_image_with_gemini


@pytest.mark.anyio
async def test_gemini_vision_missing_api_key(monkeypatch):
    """Test that missing Gemini API key aborts cleanly without calling network."""
    monkeypatch.setattr("app.services.gemini_vision_service.settings.gemini_api_key", "")
    text, err = await transcribe_image_with_gemini(b"FAKE_IMAGE_BYTES", "image/png")
    assert text is None
    assert "not configured" in err.lower()


@pytest.mark.anyio
async def test_gemini_vision_successful_transcription(monkeypatch):
    """Test successful Gemini Vision transcription with mocked response."""
    monkeypatch.setattr("app.services.gemini_vision_service.settings.gemini_api_key", "mock_key_123")

    mock_response_data = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "Official Government Press Release: New Educational Guidelines Released"}
                    ]
                }
            }
        ]
    }

    async def mock_handler(request: httpx.Request):
        # Verify that x-goog-api-key header was included and approved model is targeted
        assert request.headers.get("x-goog-api-key") == "mock_key_123"
        assert "gemini-3.1-flash-lite:generateContent" in str(request.url)
        return httpx.Response(200, json=mock_response_data)

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        text, err = await transcribe_image_with_gemini(
            b"FAKE_BYTES", "image/png", http_client=client
        )

    assert err is None
    assert text == "Official Government Press Release: New Educational Guidelines Released"


@pytest.mark.anyio
async def test_gemini_vision_quota_exhaustion_429(monkeypatch):
    """Test that HTTP 429 quota exhaustion is parsed into a friendly message."""
    monkeypatch.setattr("app.services.gemini_vision_service.settings.gemini_api_key", "mock_key_123")

    async def mock_handler(request: httpx.Request):
        return httpx.Response(429, json={"error": {"message": "Resource has been exhausted"}})

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        text, err = await transcribe_image_with_gemini(
            b"FAKE_BYTES", "image/png", http_client=client
        )

    assert text is None
    assert "quota exhausted" in err.lower()


@pytest.mark.anyio
async def test_gemini_vision_service_failure_500(monkeypatch):
    """Test handling of 500 internal server error from Gemini API."""
    monkeypatch.setattr("app.services.gemini_vision_service.settings.gemini_api_key", "mock_key_123")

    async def mock_handler(request: httpx.Request):
        return httpx.Response(500, text="Internal Server Error")

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        text, err = await transcribe_image_with_gemini(
            b"FAKE_BYTES", "image/png", http_client=client
        )

    assert text is None
    assert "temporarily unavailable" in err.lower()


@pytest.mark.anyio
async def test_gemini_vision_timeout(monkeypatch):
    """Test handling of network timeout when contacting Gemini API."""
    monkeypatch.setattr("app.services.gemini_vision_service.settings.gemini_api_key", "mock_key_123")

    async def mock_handler(request: httpx.Request):
        raise httpx.TimeoutException("Connection timed out")

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        text, err = await transcribe_image_with_gemini(
            b"FAKE_BYTES", "image/png", http_client=client
        )

    assert text is None
    assert "timed out" in err.lower()


@pytest.mark.anyio
async def test_gemini_vision_secret_masking(monkeypatch):
    """Verify that secret API key is never included in error strings."""
    secret = "AIzaSySuperSecretKeyXYZ"
    monkeypatch.setattr("app.services.gemini_vision_service.settings.gemini_api_key", secret)

    async def mock_handler(request: httpx.Request):
        return httpx.Response(400, text="Invalid JSON request")

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        _, err = await transcribe_image_with_gemini(
            b"FAKE_BYTES", "image/png", http_client=client
        )

    assert secret not in str(err)

