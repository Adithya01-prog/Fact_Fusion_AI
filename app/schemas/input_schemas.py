"""Pydantic schemas for Phase 2: Input Handling & OCR Pipeline."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class TextInputRequest(BaseModel):
    """Request model for submitted text input."""

    text: str = Field(..., description="Raw user-submitted news or claim text")

    @field_validator("text")
    @classmethod
    def validate_non_empty(cls, v: str) -> str:
        """Ensure submitted text is not empty or pure whitespace."""
        if not v or not v.strip():
            raise ValueError("Input text cannot be empty or whitespace-only.")
        return v


class LanguageInfo(BaseModel):
    """Structured information about detected language and script distribution."""

    primary_language: str = Field(
        ..., description="Detected primary language code ('en', 'ta', 'mixed', 'unknown')"
    )
    detected_languages: List[str] = Field(
        default_factory=list, description="List of recognized language codes"
    )
    script_distribution: Dict[str, float] = Field(
        default_factory=dict,
        description="Character ratio breakdown by script (e.g., {'english_ratio': 0.8, 'tamil_ratio': 0.2})",
    )


class TextInputResponse(BaseModel):
    """Response model for text input processing."""

    status: str = Field(default="success", description="Processing status")
    input_type: str = Field(default="text", description="Type of input processed")
    original_text: str = Field(..., description="Verbatim user-submitted text")
    normalized_text: str = Field(..., description="Cleaned, normalized text representation")
    language_info: LanguageInfo = Field(..., description="Script and language detection metadata")
    character_count: int = Field(..., description="Total character count of normalized text")
    word_count: int = Field(..., description="Total word count of normalized text")
    warnings: List[str] = Field(default_factory=list, description="Processing warnings if any")


class OCRConfidenceInfo(BaseModel):
    """Detailed confidence metrics extracted from Tesseract OCR word data."""

    mean_confidence: Optional[float] = Field(
        default=None, description="Average confidence score across extracted words (0-100)"
    )
    low_confidence_word_ratio: Optional[float] = Field(
        default=None,
        description="Ratio of words with confidence below 40.0 (0.0 to 1.0)",
    )
    word_count: int = Field(default=0, description="Number of recognized words")


class OCRMetadata(BaseModel):
    """Metadata regarding primary OCR and secondary fallback execution."""

    primary_engine: str = Field(default="tesseract", description="Primary OCR engine name")
    fallback_engine: Optional[str] = Field(
        default=None, description="Fallback engine name if invoked"
    )
    selected_engine: str = Field(
        ..., description="Engine whose output was selected for final text"
    )
    primary_ocr_text: str = Field(default="", description="Raw text output from Tesseract")
    fallback_ocr_text: Optional[str] = Field(
        default=None, description="Raw text output from Gemini Vision fallback"
    )
    fallback_triggered: bool = Field(
        default=False, description="Whether fallback mechanism was activated"
    )
    fallback_reason: Optional[str] = Field(
        default=None, description="Reason fallback was triggered"
    )
    confidence_info: Optional[OCRConfidenceInfo] = Field(
        default=None, description="Confidence metrics from primary OCR"
    )
    tesseract_available: bool = Field(
        default=False, description="Whether Tesseract executable was found on system"
    )
    tamil_data_available: bool = Field(
        default=False, description="Whether Tamil language data (tam.traineddata) was found"
    )
    uncertainty_flag: bool = Field(
        default=False, description="True if text extraction has low confidence or partial errors"
    )
    warnings: List[str] = Field(default_factory=list, description="OCR-related warnings")


class ImageMetadata(BaseModel):
    """Technical metadata for the uploaded image file."""

    filename: str = Field(..., description="Original filename")
    content_type: str = Field(..., description="MIME content type")
    file_size_bytes: int = Field(..., description="File size in bytes")
    dimensions: Dict[str, int] = Field(
        ..., description="Width and height in pixels: {'width': int, 'height': int}"
    )
    format: str = Field(..., description="Image format detected by parser (PNG, JPEG, WEBP)")


class ImageInputResponse(BaseModel):
    """Response model for uploaded image processing and OCR."""

    status: str = Field(default="success", description="Overall processing status")
    input_type: str = Field(default="image", description="Type of input processed")
    extracted_text: str = Field(..., description="Selected raw OCR extracted text")
    normalized_text: str = Field(..., description="Cleaned, normalized text representation")
    language_info: LanguageInfo = Field(..., description="Script and language detection metadata")
    ocr_metadata: OCRMetadata = Field(..., description="OCR engine execution and quality metadata")
    image_metadata: ImageMetadata = Field(..., description="Uploaded image file properties")
    warnings: List[str] = Field(default_factory=list, description="Aggregated warnings")

