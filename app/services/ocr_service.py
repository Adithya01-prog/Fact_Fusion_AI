"""Primary OCR service using local Tesseract OCR with English and Tamil support."""

import os
import re
from typing import Dict, List, Optional, Tuple
from PIL import Image
import pytesseract
from pytesseract import Output

from app.config import settings
from app.schemas.input_schemas import OCRConfidenceInfo


def get_tessdata_dir() -> Optional[str]:
    """Find the tessdata directory based on TESSDATA_PREFIX or executable location."""
    # Check TESSDATA_PREFIX environment variable
    tessdata_env = os.environ.get("TESSDATA_PREFIX")
    if tessdata_env and os.path.isdir(tessdata_env):
        return tessdata_env

    # Check relative to configured tesseract binary path
    cmd_path = settings.tesseract_cmd_path
    if cmd_path and os.path.isfile(cmd_path):
        base_dir = os.path.dirname(cmd_path)
        candidate = os.path.join(base_dir, "tessdata")
        if os.path.isdir(candidate):
            return candidate

    # Common Windows default location
    common_win = r"C:\Program Files\Tesseract-OCR\tessdata"
    if os.path.isdir(common_win):
        return common_win

    return None


def inspect_tesseract_environment() -> Tuple[bool, bool, bool, List[str]]:
    """Inspect local system for Tesseract binary and language data packs.

    Returns:
        Tuple of (is_installed, has_english_data, has_tamil_data, warnings).
    """
    warnings: List[str] = []
    cmd_path = settings.tesseract_cmd_path

    # Check executable
    is_installed = bool(cmd_path and os.path.isfile(cmd_path))
    if not is_installed:
        warnings.append(
            f"Tesseract executable was not found at '{cmd_path}'. Local OCR is unavailable."
        )
        return False, False, False, warnings

    # Check tessdata directory
    tessdata_dir = get_tessdata_dir()
    if not tessdata_dir:
        warnings.append(
            "Tesseract tessdata directory could not be located. Language files cannot be verified."
        )
        return True, False, False, warnings

    eng_path = os.path.join(tessdata_dir, "eng.traineddata")
    tam_path = os.path.join(tessdata_dir, "tam.traineddata")

    has_eng = os.path.isfile(eng_path)
    has_tam = os.path.isfile(tam_path)

    if not has_eng:
        warnings.append("English language data (eng.traineddata) is missing from tessdata.")
    if not has_tam:
        warnings.append(
            "Tamil language data (tam.traineddata) is missing from tessdata. Tamil recognition will be degraded or unavailable."
        )

    return True, has_eng, has_tam, warnings


def run_tesseract_ocr(
    image: Image.Image,
) -> Tuple[str, Optional[OCRConfidenceInfo], bool, bool, bool, List[str]]:
    """Execute Tesseract OCR on a PIL image with dual English and Tamil language data.

    Args:
        image: PIL Image in RGB format.

    Returns:
        Tuple of:
          - extracted_text (str)
          - confidence_info (OCRConfidenceInfo | None)
          - tesseract_available (bool)
          - english_available (bool)
          - tamil_available (bool)
          - warnings (List[str])
    """
    is_installed, has_eng, has_tam, warnings = inspect_tesseract_environment()

    if not is_installed:
        return "", None, False, False, False, warnings

    # Configure pytesseract executable path
    pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd_path

    # Determine languages to request
    lang_codes = []
    if has_tam:
        lang_codes.append("tam")
    if has_eng:
        lang_codes.append("eng")

    if not lang_codes:
        # Fall back to default
        lang_str = "eng"
    else:
        lang_str = "+".join(lang_codes)

    try:
        # Run image_to_data to capture word-level confidence and text simultaneously
        data = pytesseract.image_to_data(
            image,
            lang=lang_str,
            config="--psm 3",
            output_type=Output.DICT,
        )

        words = []
        confidences = []
        low_conf_count = 0

        num_entries = len(data.get("text", []))
        for i in range(num_entries):
            w = (data["text"][i] or "").strip()
            conf_val = data["conf"][i]

            # In Tesseract, conf can be string or float/int; -1 means non-text block
            try:
                conf_num = float(conf_val)
            except (ValueError, TypeError):
                conf_num = -1.0

            if w and conf_num >= 0:
                words.append(w)
                confidences.append(conf_num)
                if conf_num < 40.0:
                    low_conf_count += 1

        extracted_text = " ".join(words).strip()
        word_count = len(words)

        if word_count > 0:
            mean_conf = round(sum(confidences) / word_count, 2)
            low_conf_ratio = round(low_conf_count / word_count, 4)
        else:
            mean_conf = 0.0
            low_conf_ratio = 1.0

        conf_info = OCRConfidenceInfo(
            mean_confidence=mean_conf,
            low_confidence_word_ratio=low_conf_ratio,
            word_count=word_count,
        )

        return extracted_text, conf_info, True, has_eng, has_tam, warnings

    except Exception as e:
        warnings.append(f"Tesseract OCR execution failed: {str(e)}")
        return "", None, True, has_eng, has_tam, warnings


def evaluate_ocr_adequacy(
    extracted_text: str,
    conf_info: Optional[OCRConfidenceInfo],
    tesseract_available: bool,
    tamil_available: bool,
    threshold: float,
) -> Tuple[bool, Optional[str]]:
    """Determine whether Tesseract output is adequate or requires secondary fallback.

    Args:
        extracted_text: Extracted text from Tesseract.
        conf_info: Word confidence metrics.
        tesseract_available: Whether Tesseract binary was available.
        tamil_available: Whether Tamil traineddata was present.
        threshold: Confidence percentage threshold (e.g. 50.0).

    Returns:
        Tuple of (is_adequate: bool, fallback_reason: Optional[str]).
    """
    if not tesseract_available:
        return False, "Tesseract executable is not installed or not found at configured path."

    clean_text = extracted_text.strip()
    if not clean_text:
        return False, "Primary OCR extracted no text from the image."

    # If confidence info is missing
    if conf_info is None:
        return False, "OCR confidence information was not available."

    # Check mean confidence
    if conf_info.mean_confidence is not None and conf_info.mean_confidence < threshold:
        return (
            False,
            f"Mean OCR confidence ({conf_info.mean_confidence:.1f}%) is below configured threshold of {threshold:.1f}%.",
        )

    # Check ratio of very low confidence words
    if (
        conf_info.low_confidence_word_ratio is not None
        and conf_info.word_count > 3
        and conf_info.low_confidence_word_ratio > 0.50
    ):
        return (
            False,
            f"High proportion of low-confidence words ({conf_info.low_confidence_word_ratio * 100:.1f}% have confidence < 40).",
        )

    # Check noise-to-character ratio (garbage characters, repeated punctuation, OCR artifacts)
    alpha_num_count = sum(1 for ch in clean_text if ch.isalnum())
    total_len = len(clean_text)
    if total_len > 10:
        alpha_ratio = alpha_num_count / total_len
        if alpha_ratio < 0.40:
            return (
                False,
                f"Extracted text has a high noise ratio ({alpha_ratio * 100:.1f}% alphanumeric characters).",
            )

    return True, None

