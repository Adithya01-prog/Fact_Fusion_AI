"""Unit tests for text processing, normalization, and script/language detection."""

import pytest
from app.services.language_detection import detect_language
from app.services.text_processing import calculate_text_metrics, normalize_text


def test_valid_english_text_normalization():
    """Test normalization and detection for standard English text."""
    raw = "   Breaking   News: The Government has announced a new   economic policy!  \n\n\n  Details inside.  "
    normalized = normalize_text(raw)
    assert "Breaking News: The Government has announced a new economic policy!" in normalized
    assert "Details inside." in normalized
    assert "   " not in normalized

    lang_info = detect_language(normalized)
    assert lang_info.primary_language == "en"
    assert "en" in lang_info.detected_languages
    assert lang_info.script_distribution["english_ratio"] > 0.85


def test_valid_tamil_text_normalization():
    """Test normalization and detection for Tamil text with composite glyphs."""
    raw = "  \u200Bபிரதமர் புதிய  திட்டத்தை அறிவித்தார்.  \n\nவிவரங்கள் விரைவில் வரும்.  "
    normalized = normalize_text(raw)
    # Ensure zero-width character is stripped
    assert "\u200B" not in normalized
    assert "பிரதமர் புதிய திட்டத்தை அறிவித்தார்." in normalized

    lang_info = detect_language(normalized)
    assert lang_info.primary_language == "ta"
    assert "ta" in lang_info.detected_languages
    assert lang_info.script_distribution["tamil_ratio"] > 0.85


def test_mixed_english_tamil_text():
    """Test language detection for mixed English and Tamil content."""
    raw = "Breaking News: புதிய திட்டம் announced by the Prime Minister in Chennai."
    normalized = normalize_text(raw)
    lang_info = detect_language(normalized)
    assert lang_info.primary_language == "mixed"
    assert "en" in lang_info.detected_languages
    assert "ta" in lang_info.detected_languages
    assert lang_info.script_distribution["english_ratio"] > 0.15
    assert lang_info.script_distribution["tamil_ratio"] > 0.10


def test_empty_and_insufficient_text():
    """Test that empty or non-alphabetic text produces unknown language classification."""
    assert normalize_text("") == ""
    assert normalize_text("   \n\t  ") == ""

    # Digits and symbols only
    lang_info = detect_language("1234567890 !@#$%^&*()")
    assert lang_info.primary_language == "unknown"
    assert lang_info.detected_languages == []


def test_text_metrics_calculation():
    """Test character and word count calculations across languages."""
    text_en = "Hello world this is a test"
    chars, words = calculate_text_metrics(text_en)
    assert chars == len(text_en)
    assert words == 6

    text_ta = "வணக்கம் உலகம்"
    chars_ta, words_ta = calculate_text_metrics(text_ta)
    assert words_ta == 2


def test_tamil_unicode_zwj_and_zwnj_preservation():
    """Verify that ZWNJ (U+200C) and ZWJ (U+200D) are strictly preserved,

    while unwanted zero-width space (U+200B) and BOM (U+FEFF) are stripped.
    """
    # Sample containing ZWNJ, ZWJ, ZWSP, and BOM
    raw = "\uFEFFதமிழ்\u200Cநாடு \u200Bமற்றும் ஸ்ரீ\u200Dலங்கா செய்தி அறிக்கை."
    normalized = normalize_text(raw)

    # 1. ZWNJ (U+200C) MUST be preserved
    assert "\u200C" in normalized
    assert "தமிழ்\u200Cநாடு" in normalized

    # 2. ZWJ (U+200D) MUST be preserved
    assert "\u200D" in normalized
    assert "ஸ்ரீ\u200Dலங்கா" in normalized

    # 3. Unwanted ZWSP (U+200B) and BOM (U+FEFF) MUST be stripped
    assert "\u200B" not in normalized
    assert "\uFEFF" not in normalized

    # 4. Verify Tamil pulli (U+0BCD) and vowel signs remain intact
    assert "செய்தி" in normalized
    assert "அறிக்கை" in normalized


def test_mixed_tamil_english_with_emojis_and_zwj():
    """Verify that mixed English/Tamil text with ZWJ emoji sequences is preserved intact."""
    # 👨‍👩‍👧 is composed of [Man, ZWJ, Woman, ZWJ, Girl] = U+1F468 U+200D U+1F469 U+200D U+1F467
    family_emoji = "\U0001F468\u200D\U0001F469\u200D\U0001F467"
    raw = f"Breaking News {family_emoji}: தமிழக அரசு வெளியிட்ட புதிய அறிவிப்பு!"
    normalized = normalize_text(raw)

    # Emoji sequence must retain its ZWJs and not be split or corrupted
    assert family_emoji in normalized
    assert "Breaking News" in normalized
    assert "தமிழக அரசு வெளியிட்ட புதிய அறிவிப்பு!" in normalized

    # Language detector should recognize mixed content
    lang_info = detect_language(normalized)
    assert lang_info.primary_language == "mixed"
    assert "en" in lang_info.detected_languages
    assert "ta" in lang_info.detected_languages

