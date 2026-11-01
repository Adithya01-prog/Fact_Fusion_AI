"""Unit tests for primary OCR service, environment inspection, and adequacy evaluation."""

import pytest
from app.schemas.input_schemas import OCRConfidenceInfo
from app.services.ocr_service import evaluate_ocr_adequacy, inspect_tesseract_environment


def test_tesseract_missing_detection(monkeypatch):
    """Test environment inspection when Tesseract binary path does not exist."""
    monkeypatch.setattr(
        "app.services.ocr_service.settings.tesseract_cmd_path",
        r"C:\NonExistentDirectory\tesseract.exe",
    )
    is_installed, has_eng, has_tam, warnings = inspect_tesseract_environment()
    assert is_installed is False
    assert has_eng is False
    assert has_tam is False
    assert any("not found" in w for w in warnings)


def test_adequacy_evaluation_tesseract_missing():
    """Test that missing Tesseract is deemed inadequate and triggers fallback."""
    is_adequate, reason = evaluate_ocr_adequacy(
        extracted_text="",
        conf_info=None,
        tesseract_available=False,
        tamil_available=False,
        threshold=50.0,
    )
    assert is_adequate is False
    assert "not installed" in reason.lower()


def test_adequacy_evaluation_empty_output():
    """Test that empty extracted text is deemed inadequate."""
    is_adequate, reason = evaluate_ocr_adequacy(
        extracted_text="   \n  ",
        conf_info=OCRConfidenceInfo(mean_confidence=0.0, low_confidence_word_ratio=1.0, word_count=0),
        tesseract_available=True,
        tamil_available=True,
        threshold=50.0,
    )
    assert is_adequate is False
    assert "no text" in reason.lower()


def test_adequacy_evaluation_low_confidence():
    """Test that mean confidence below threshold is deemed inadequate."""
    conf_info = OCRConfidenceInfo(
        mean_confidence=38.5, low_confidence_word_ratio=0.3, word_count=10
    )
    is_adequate, reason = evaluate_ocr_adequacy(
        extracted_text="Some somewhat blurry text extracted from screenshot",
        conf_info=conf_info,
        tesseract_available=True,
        tamil_available=True,
        threshold=50.0,
    )
    assert is_adequate is False
    assert "below configured threshold" in reason.lower()


def test_adequacy_evaluation_excessive_low_confidence_words():
    """Test that high proportion (>50%) of words below conf 40 triggers fallback."""
    conf_info = OCRConfidenceInfo(
        mean_confidence=52.0,  # Mean is marginally above 50, but 60% of words are bad
        low_confidence_word_ratio=0.60,
        word_count=10,
    )
    is_adequate, reason = evaluate_ocr_adequacy(
        extracted_text="Mixed quality news headline with severe artifacts",
        conf_info=conf_info,
        tesseract_available=True,
        tamil_available=True,
        threshold=50.0,
    )
    assert is_adequate is False
    assert "low-confidence words" in reason.lower()


def test_adequacy_evaluation_high_noise_ratio():
    """Test that high OCR artifact noise ratio triggers fallback."""
    conf_info = OCRConfidenceInfo(
        mean_confidence=75.0, low_confidence_word_ratio=0.1, word_count=8
    )
    # High proportion of non-alphanumeric noise
    noisy_text = "||| ~~~ ### !!! @@@ %%% ^^^ &*& text 123"
    is_adequate, reason = evaluate_ocr_adequacy(
        extracted_text=noisy_text,
        conf_info=conf_info,
        tesseract_available=True,
        tamil_available=True,
        threshold=50.0,
    )
    assert is_adequate is False
    assert "noise ratio" in reason.lower()


def test_adequacy_evaluation_adequate_clean_text():
    """Test that clean, high-confidence OCR text is accepted as adequate."""
    conf_info = OCRConfidenceInfo(
        mean_confidence=88.5, low_confidence_word_ratio=0.05, word_count=12
    )
    clean_text = "Prime Minister announced a major new development scheme in New Delhi."
    is_adequate, reason = evaluate_ocr_adequacy(
        extracted_text=clean_text,
        conf_info=conf_info,
        tesseract_available=True,
        tamil_available=True,
        threshold=50.0,
    )
    assert is_adequate is True
    assert reason is None

