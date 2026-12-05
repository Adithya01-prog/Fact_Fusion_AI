"""Text processing and normalization service for FactFusion AI.

Provides deterministic cleaning and Unicode normalization while strictly
preserving the exact meaning, script integrity, and formatting context.
"""

import re
import unicodedata
from typing import Tuple


# Regex pattern to match unwanted zero-width whitespace and BOM (preserves ZWJ U+200D and ZWNJ U+200C)
ZERO_WIDTH_WHITESPACE_PATTERN = re.compile(r"[\u200B\uFEFF]")

# Regex pattern for collapsing horizontal whitespace (spaces, tabs)
HORIZONTAL_WHITESPACE_PATTERN = re.compile(r"[^\S\r\n]+")

# Regex pattern for collapsing excessive blank lines (more than 2 consecutive newlines)
EXCESSIVE_NEWLINES_PATTERN = re.compile(r"\n{3,}")


def normalize_text(raw_text: str) -> str:
    """Safely normalize text without altering its semantic meaning.

    Applies:
    1. Unicode NFC normalization (canonical decomposition followed by canonical composition),
       ensuring proper rendering of Tamil composite glyphs.
    2. Replacing non-breaking space (U+00A0) with standard space.
    3. Stripping unwanted zero-width space (U+200B) and BOM (U+FEFF), while strictly
       preserving Zero-Width Joiner (ZWJ, U+200D) and Zero-Width Non-Joiner (ZWNJ, U+200C).
    4. Standardizing newline formats (CRLF/CR -> LF).
    5. Collapsing excessive horizontal whitespace while retaining line and paragraph structure.

    Args:
        raw_text: Verbatim user-submitted text string.

    Returns:
        Cleaned, normalized text string.
    """
    if not raw_text:
        return ""

    # 1. Unicode NFC normalization
    normalized = unicodedata.normalize("NFC", raw_text)

    # 2. Replace non-breaking spaces with standard space
    normalized = normalized.replace("\u00a0", " ")

    # 3. Strip unwanted zero-width space and BOM, strictly preserving ZWJ (U+200D) and ZWNJ (U+200C)
    normalized = ZERO_WIDTH_WHITESPACE_PATTERN.sub("", normalized)

    # 3. Standardize newline characters to LF
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    # 4. Collapse multiple horizontal spaces and tabs into a single space per line
    lines = normalized.split("\n")
    cleaned_lines = [HORIZONTAL_WHITESPACE_PATTERN.sub(" ", line).strip() for line in lines]
    normalized = "\n".join(cleaned_lines)

    # 5. Limit consecutive blank lines to maximum of 2 (paragraph break)
    normalized = EXCESSIVE_NEWLINES_PATTERN.sub("\n\n", normalized)

    return normalized.strip()


def calculate_text_metrics(text: str) -> Tuple[int, int]:
    """Calculate character count and word count for a text string.

    Args:
        text: Input string.

    Returns:
        Tuple of (character_count, word_count).
    """
    if not text:
        return 0, 0

    char_count = len(text)
    # Split on any whitespace to count words across languages
    words = text.split()
    word_count = len(words)

    return char_count, word_count

