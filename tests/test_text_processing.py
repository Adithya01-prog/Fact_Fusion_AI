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


def test_tamil_zwnj_and_zwj_preservation():
    """Verify that ZWNJ (U+200C) and ZWJ (U+200D) are strictly preserved while ZWSP (U+200B) and BOM (U+FEFF) are stripped."""
    # Text with ZWNJ (Zero-Width Non-Joiner)
    raw_zwnj = "தமிழ்\u200Cநாடு"
    norm_zwnj = normalize_text(raw_zwnj)
    assert "\u200C" in norm_zwnj, "ZWNJ (U+200C) must be preserved in normalized Tamil text"
    assert norm_zwnj == "தமிழ்\u200Cநாடு"

    # Text with ZWJ (Zero-Width Joiner)
    raw_zwj = "ஸ்ரீ\u200Dலங்கா"
    norm_zwj = normalize_text(raw_zwj)
    assert "\u200D" in norm_zwj, "ZWJ (U+200D) must be preserved in normalized Tamil text"
    assert norm_zwj == "ஸ்ரீ\u200Dலங்கா"

    # Text with ZWSP (Zero-Width Space) - must be stripped
    raw_zwsp = "தமிழ்\u200Bநாடு"
    norm_zwsp = normalize_text(raw_zwsp)
    assert "\u200B" not in norm_zwsp, "ZWSP (U+200B) must be stripped"
    assert norm_zwsp == "தமிழ்நாடு"

    # Text with BOM (U+FEFF) - must be stripped
    raw_bom = "\uFEFFசெய்தி அறிக்கை"
    norm_bom = normalize_text(raw_bom)
    assert "\uFEFF" not in norm_bom, "BOM (U+FEFF) must be stripped"
    assert norm_bom == "செய்தி அறிக்கை"


def test_emoji_zwj_sequence_preservation():
    """Verify that compound emoji sequences using ZWJ (U+200D) are not corrupted."""
    # Family emoji: Man + ZWJ + Woman + ZWJ + Girl (U+1F468 U+200D U+1F469 U+200D U+1F467)
    family_emoji = "👨‍👩‍👧"
    normalized = normalize_text(f"Family announcement: {family_emoji} புதிய திட்டம்")
    assert family_emoji in normalized
    assert "\u200D" in normalized


def test_tamil_vowel_signs_and_pulli_integrity():
    """Verify that Tamil pulli (virama) and secondary vowel signs maintain canonical composition."""
    sample = "கௌரி, க்ஷேமம், மற்றும் ஸ்ரீபெரும்புதூர்"
    normalized = normalize_text(sample)
    assert normalized == sample
    # Verify Pulli (U+0BCD) presence
    assert "\u0BCD" in normalized
    # Verify Au length mark (U+0BD7) / vowel signs
    assert any(0x0BBE <= ord(c) <= 0x0BD7 for c in normalized)

