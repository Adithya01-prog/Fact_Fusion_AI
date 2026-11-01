"""Integration test suite for Input Handling & OCR Pipeline endpoints (/api/v1/input/text and /api/v1/input/image)."""

import io
import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from app.config import settings
from app.main import app
from app.schemas.input_schemas import OCRConfidenceInfo


@pytest.fixture
def anyio_backend():
    return "asyncio"


# --- Text Input Endpoint Tests ---


@pytest.mark.anyio
async def test_text_endpoint_valid_english():
    """Case 1: Test valid English pasted text returns HTTP 200 and normalized text."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post(
            "/api/v1/input/text",
            json={"text": "   World Health Organization declares new global health advisory.  "},
        )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["input_type"] == "text"
    assert data["normalized_text"] == "World Health Organization declares new global health advisory."
    assert data["language_info"]["primary_language"] == "en"
    assert data["word_count"] == 8


@pytest.mark.anyio
async def test_text_endpoint_valid_tamil():
    """Case 2: Test valid Tamil pasted text returns HTTP 200 and preserves Tamil script."""
    tamil_str = "தமிழகத்தில் புதிய தொழில் கொள்கை அறிவிக்கப்பட்டுள்ளது."
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post(
            "/api/v1/input/text",
            json={"text": f"  {tamil_str}  "},
        )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["normalized_text"] == tamil_str
    assert data["language_info"]["primary_language"] == "ta"


@pytest.mark.anyio
async def test_text_endpoint_empty_input():
    """Case 3: Test that empty or whitespace-only text is rejected with HTTP 422."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res_empty = await client.post("/api/v1/input/text", json={"text": ""})
        res_ws = await client.post("/api/v1/input/text", json={"text": "    \n\t  "})

    assert res_empty.status_code == 422
    assert res_ws.status_code == 422


# --- Image Input Endpoint Tests ---


@pytest.mark.anyio
async def test_image_endpoint_valid_english_ocr(create_test_image, monkeypatch):
    """Case 4: Test valid English image with simulated adequate Tesseract OCR."""
    img_bytes = create_test_image(text="Breaking English News")

    # Mock Tesseract to return adequate result
    mock_conf = OCRConfidenceInfo(mean_confidence=88.0, low_confidence_word_ratio=0.05, word_count=3)
    monkeypatch.setattr(
        "app.routes.input_routes.run_tesseract_ocr",
        lambda img: ("Breaking English News", mock_conf, True, True, True, []),
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("news.png", img_bytes, "image/png")}
        res = await client.post("/api/v1/input/image", files=files)

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["extracted_text"] == "Breaking English News"
    assert data["ocr_metadata"]["selected_engine"] == "tesseract"
    assert data["ocr_metadata"]["fallback_triggered"] is False
    assert data["language_info"]["primary_language"] == "en"


@pytest.mark.anyio
async def test_image_endpoint_valid_tamil_ocr(create_test_image, monkeypatch):
    """Case 5: Test valid Tamil image with simulated adequate Tesseract OCR."""
    tamil_text = "முக்கிய செய்தி அறிக்கை"
    img_bytes = create_test_image(text=tamil_text)

    mock_conf = OCRConfidenceInfo(mean_confidence=85.0, low_confidence_word_ratio=0.05, word_count=3)
    monkeypatch.setattr(
        "app.routes.input_routes.run_tesseract_ocr",
        lambda img: (tamil_text, mock_conf, True, True, True, []),
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("tamil_news.png", img_bytes, "image/png")}
        res = await client.post("/api/v1/input/image", files=files)

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["extracted_text"] == tamil_text
    assert data["language_info"]["primary_language"] == "ta"


@pytest.mark.anyio
async def test_image_endpoint_mixed_language_ocr(create_test_image, monkeypatch):
    """Case 6: Test mixed English and Tamil image OCR."""
    mixed_text = "Breaking News: புதிய அறிவிப்பு வெளியிட்டுள்ளது"
    img_bytes = create_test_image(text=mixed_text)

    mock_conf = OCRConfidenceInfo(mean_confidence=82.0, low_confidence_word_ratio=0.08, word_count=4)
    monkeypatch.setattr(
        "app.routes.input_routes.run_tesseract_ocr",
        lambda img: (mixed_text, mock_conf, True, True, True, []),
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("mixed.png", img_bytes, "image/png")}
        res = await client.post("/api/v1/input/image", files=files)

    assert res.status_code == 200
    data = res.json()
    assert data["language_info"]["primary_language"] == "mixed"


@pytest.mark.anyio
async def test_image_endpoint_unsupported_format():
    """Case 7: Test that unsupported formats (BMP/PDF) are rejected with HTTP 415."""
    img = Image.new("RGB", (100, 100), color="red")
    buf = io.BytesIO()
    img.save(buf, format="BMP")
    bmp_bytes = buf.getvalue()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("image.bmp", bmp_bytes, "image/bmp")}
        res = await client.post("/api/v1/input/image", files=files)

    assert res.status_code == 415
    assert "not supported" in res.json()["detail"].lower()


@pytest.mark.anyio
async def test_image_endpoint_corrupted_image():
    """Case 8: Test that corrupted image bytes are rejected with HTTP 400."""
    corrupted_bytes = b"\x89PNG\r\n\x1a\n" + b"CORRUPTED_DATA_HERE"

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("corrupt.png", corrupted_bytes, "image/png")}
        res = await client.post("/api/v1/input/image", files=files)

    assert res.status_code == 400
    assert "corrupted" in res.json()["detail"].lower() or "decode" in res.json()["detail"].lower()


@pytest.mark.anyio
async def test_image_endpoint_empty_upload():
    """Case 9: Test that empty image file (0 bytes) is rejected with HTTP 400."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("empty.png", b"", "image/png")}
        res = await client.post("/api/v1/input/image", files=files)

    assert res.status_code == 400
    assert "empty" in res.json()["detail"].lower()


@pytest.mark.anyio
async def test_image_endpoint_oversized_file(monkeypatch):
    """Case 10: Test that oversized image file is rejected with HTTP 413."""
    # Temporarily set max size to 10 KB to test size limit
    monkeypatch.setattr("app.services.image_processing.settings.max_image_size_bytes", 10240)
    big_bytes = b"0" * 20000

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("big.png", big_bytes, "image/png")}
        res = await client.post("/api/v1/input/image", files=files)

    assert res.status_code == 413
    assert "exceeds maximum allowed limit" in res.json()["detail"].lower()


@pytest.mark.anyio
async def test_image_endpoint_dimension_limits(monkeypatch):
    """Case 11: Test that image exceeding dimension limit is rejected with HTTP 422."""
    monkeypatch.setattr("app.services.image_processing.settings.max_image_dimension", 500)

    # Create image of 600x100
    img = Image.new("RGB", (600, 100), color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("wide.png", buf.getvalue(), "image/png")}
        res = await client.post("/api/v1/input/image", files=files)

    assert res.status_code == 422
    assert "exceed maximum allowed limit" in res.json()["detail"].lower()


@pytest.mark.anyio
async def test_image_endpoint_poor_quality_triggers_fallback(create_test_image, monkeypatch):
    """Case 12 & 18: Poor-quality primary OCR triggers Gemini Vision fallback and succeeds."""
    img_bytes = create_test_image(text="Blurry Text")

    # Mock Tesseract returning low confidence (30%)
    poor_conf = OCRConfidenceInfo(mean_confidence=30.0, low_confidence_word_ratio=0.7, word_count=2)
    monkeypatch.setattr(
        "app.routes.input_routes.run_tesseract_ocr",
        lambda img: ("blurry txt", poor_conf, True, True, True, []),
    )

    # Mock Gemini Vision successfully transcribing
    async def mock_gemini(image_bytes, mime_type, timeout_seconds=20.0, http_client=None):
        return "Accurately Transcribed Clear Text from Fallback", None

    monkeypatch.setattr("app.routes.input_routes.transcribe_image_with_gemini", mock_gemini)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("blurry.png", img_bytes, "image/png")}
        res = await client.post("/api/v1/input/image", files=files)

    assert res.status_code == 200
    data = res.json()
    assert data["ocr_metadata"]["fallback_triggered"] is True
    assert data["ocr_metadata"]["selected_engine"] == "gemini_vision"
    assert data["extracted_text"] == "Accurately Transcribed Clear Text from Fallback"
    assert data["ocr_metadata"]["primary_ocr_text"] == "blurry txt"
    assert data["ocr_metadata"]["fallback_ocr_text"] == "Accurately Transcribed Clear Text from Fallback"


@pytest.mark.anyio
async def test_image_endpoint_tesseract_missing(create_test_image, monkeypatch):
    """Case 13: Test when Tesseract executable is missing, routes to fallback."""
    img_bytes = create_test_image(text="Some text")

    # Mock Tesseract as unavailable
    monkeypatch.setattr(
        "app.routes.input_routes.run_tesseract_ocr",
        lambda img: ("", None, False, False, False, ["Tesseract executable not found"]),
    )

    # Mock Gemini Vision succeeding
    async def mock_gemini(image_bytes, mime_type, timeout_seconds=20.0, http_client=None):
        return "Fallback text when Tesseract missing", None

    monkeypatch.setattr("app.routes.input_routes.transcribe_image_with_gemini", mock_gemini)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("test.png", img_bytes, "image/png")}
        res = await client.post("/api/v1/input/image", files=files)

    assert res.status_code == 200
    data = res.json()
    assert data["ocr_metadata"]["tesseract_available"] is False
    assert data["ocr_metadata"]["fallback_triggered"] is True
    assert data["extracted_text"] == "Fallback text when Tesseract missing"


@pytest.mark.anyio
async def test_image_endpoint_tamil_data_missing_warning(create_test_image, monkeypatch):
    """Case 14: Test warning when Tamil traineddata is missing."""
    img_bytes = create_test_image(text="English only")

    monkeypatch.setattr(
        "app.routes.input_routes.run_tesseract_ocr",
        lambda img: (
            "English only",
            OCRConfidenceInfo(mean_confidence=80.0, low_confidence_word_ratio=0.1, word_count=2),
            True,
            True,
            False,  # tamil_avail = False
            ["Tamil language data missing"],
        ),
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("test.png", img_bytes, "image/png")}
        res = await client.post("/api/v1/input/image", files=files)

    assert res.status_code == 200
    data = res.json()
    assert data["ocr_metadata"]["tamil_data_available"] is False
    assert any("tamil" in w.lower() for w in data["warnings"])


@pytest.mark.anyio
async def test_image_endpoint_gemini_key_missing_graceful_degrade(create_test_image, monkeypatch):
    """Case 15: Low quality primary OCR with missing Gemini key returns uncertain Tesseract output."""
    img_bytes = create_test_image(text="Poor text")

    poor_conf = OCRConfidenceInfo(mean_confidence=25.0, low_confidence_word_ratio=0.8, word_count=2)
    monkeypatch.setattr(
        "app.routes.input_routes.run_tesseract_ocr",
        lambda img: ("partial txt", poor_conf, True, True, True, []),
    )

    # Gemini key missing
    async def mock_gemini_nokey(image_bytes, mime_type, timeout_seconds=20.0, http_client=None):
        return None, "Gemini API key is not configured in local environment (.env)."

    monkeypatch.setattr("app.routes.input_routes.transcribe_image_with_gemini", mock_gemini_nokey)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("test.png", img_bytes, "image/png")}
        res = await client.post("/api/v1/input/image", files=files)

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "partial_uncertain"
    assert data["ocr_metadata"]["uncertainty_flag"] is True
    assert data["extracted_text"] == "partial txt"
    assert any("gemini api key is not configured" in w.lower() for w in data["warnings"])


@pytest.mark.anyio
async def test_image_endpoint_gemini_quota_exhaustion_429(create_test_image, monkeypatch):
    """Case 16: Gemini quota exhaustion returns uncertain primary output without crash."""
    img_bytes = create_test_image(text="Poor text")

    poor_conf = OCRConfidenceInfo(mean_confidence=30.0, low_confidence_word_ratio=0.7, word_count=2)
    monkeypatch.setattr(
        "app.routes.input_routes.run_tesseract_ocr",
        lambda img: ("partial text", poor_conf, True, True, True, []),
    )

    async def mock_gemini_429(image_bytes, mime_type, timeout_seconds=20.0, http_client=None):
        return None, "Gemini API free-tier quota exhausted (HTTP 429)."

    monkeypatch.setattr("app.routes.input_routes.transcribe_image_with_gemini", mock_gemini_429)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("test.png", img_bytes, "image/png")}
        res = await client.post("/api/v1/input/image", files=files)

    assert res.status_code == 200
    data = res.json()
    assert data["ocr_metadata"]["uncertainty_flag"] is True
    assert any("quota exhausted" in w.lower() for w in data["warnings"])


@pytest.mark.anyio
async def test_image_endpoint_gemini_timeout(create_test_image, monkeypatch):
    """Case 17: Gemini service timeout returns partial uncertainty."""
    img_bytes = create_test_image(text="Poor text")

    poor_conf = OCRConfidenceInfo(mean_confidence=20.0, low_confidence_word_ratio=0.9, word_count=2)
    monkeypatch.setattr(
        "app.routes.input_routes.run_tesseract_ocr",
        lambda img: ("noisy text", poor_conf, True, True, True, []),
    )

    async def mock_gemini_timeout(image_bytes, mime_type, timeout_seconds=20.0, http_client=None):
        return None, "Gemini Vision request timed out after 20.0 seconds."

    monkeypatch.setattr("app.routes.input_routes.transcribe_image_with_gemini", mock_gemini_timeout)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("test.png", img_bytes, "image/png")}
        res = await client.post("/api/v1/input/image", files=files)

    assert res.status_code == 200
    data = res.json()
    assert any("timed out" in w.lower() for w in data["warnings"])


@pytest.mark.anyio
async def test_secret_leakage_prevention(create_test_image, monkeypatch):
    """Case 20: Ensure API credentials never appear anywhere in responses or warnings."""
    secret_key = "AIzaSySuperSecretKeyToNeverExpose"
    monkeypatch.setattr("app.routes.input_routes.settings.gemini_api_key", secret_key)

    img_bytes = create_test_image(text="Test")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("test.png", img_bytes, "image/png")}
        res = await client.post("/api/v1/input/image", files=files)

    response_text = res.text
    assert secret_key not in response_text

