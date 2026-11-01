"""Language and script detection service for FactFusion AI.

Provides deterministic, zero-cost script identification for English, Tamil,
and mixed English/Tamil content using Unicode codepoint inspection.
"""

from typing import Dict, List, Tuple
from app.schemas.input_schemas import LanguageInfo

# Unicode ranges
TAMIL_START = 0x0B80
TAMIL_END = 0x0BFF


def is_tamil_char(ch: str) -> bool:
    """Check if a character falls within the Unicode Tamil block."""
    code = ord(ch)
    return TAMIL_START <= code <= TAMIL_END


def is_latin_char(ch: str) -> bool:
    """Check if a character falls within the ASCII Latin alphabet."""
    code = ord(ch)
    return (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A)


def detect_language(text: str) -> LanguageInfo:
    """Detect script and language distribution for English and Tamil.

    Args:
        text: Normalized or raw text string.

    Returns:
        LanguageInfo object containing primary language, list of detected languages,
        and script distribution ratios.
    """
    if not text or not text.strip():
        return LanguageInfo(
            primary_language="unknown",
            detected_languages=[],
            script_distribution={"english_ratio": 0.0, "tamil_ratio": 0.0},
        )

    tamil_count = 0
    latin_count = 0
    other_alpha_count = 0

    for ch in text:
        if ch.isalpha():
            if is_tamil_char(ch):
                tamil_count += 1
            elif is_latin_char(ch):
                latin_count += 1
            else:
                other_alpha_count += 1

    total_alpha = tamil_count + latin_count + other_alpha_count

    # If insufficient alphabetic content is available (e.g., only numbers or symbols)
    if total_alpha < 3:
        return LanguageInfo(
            primary_language="unknown",
            detected_languages=[],
            script_distribution={"english_ratio": 0.0, "tamil_ratio": 0.0},
        )

    tamil_ratio = round(tamil_count / total_alpha, 4)
    english_ratio = round(latin_count / total_alpha, 4)
    other_ratio = round(other_alpha_count / total_alpha, 4)

    distribution: Dict[str, float] = {
        "english_ratio": english_ratio,
        "tamil_ratio": tamil_ratio,
    }
    if other_ratio > 0:
        distribution["other_ratio"] = other_ratio

    detected_langs: List[str] = []
    if english_ratio > 0.05:
        detected_langs.append("en")
    if tamil_ratio > 0.05:
        detected_langs.append("ta")

    # Classification logic:
    # If both scripts have meaningful presence (>= 10% each), classify as "mixed"
    if tamil_ratio >= 0.10 and english_ratio >= 0.10:
        primary = "mixed"
    elif tamil_ratio >= 0.70:
        primary = "ta"
    elif english_ratio >= 0.70:
        primary = "en"
    elif tamil_ratio > 0.0:
        primary = "ta"
    elif english_ratio > 0.0:
        primary = "en"
    else:
        primary = "unknown"

    return LanguageInfo(
        primary_language=primary,
        detected_languages=detected_langs,
        script_distribution=distribution,
    )
