"""FastAPI routing endpoints for Step 1: Input Handling & OCR Pipeline."""

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.config import settings
from app.schemas.input_schemas import (
    ImageInputResponse,
    OCRMetadata,
    TextInputRequest,
    TextInputResponse,
)
from app.services.gemini_vision_service import transcribe_image_with_gemini
from app.services.image_processing import ImageValidationError, validate_and_load_image
from app.services.language_detection import detect_language
from app.services.ocr_service import evaluate_ocr_adequacy, run_tesseract_ocr
from app.services.text_processing import calculate_text_metrics, normalize_text

router = APIRouter(prefix="/api/v1/input", tags=["Input Handling & OCR"])


@router.post(
    "/text",
    response_model=TextInputResponse,
    status_code=status.HTTP_200_OK,
    summary="Process and normalize pasted news or claim text",
)
async def process_text_input(request: TextInputRequest) -> TextInputResponse:
    """Validate, clean, normalize, and detect script for user-submitted text.

    Preserves the verbatim original text while creating a safe Unicode-normalized
    representation ready for Step 2: Claim Extraction.
    """
    raw_text = request.text
    if not raw_text or not raw_text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Input text cannot be empty or whitespace-only.",
        )

    # Apply safe Unicode normalization
    normalized = normalize_text(raw_text)
    char_count, word_count = calculate_text_metrics(normalized)

    # Detect language/script (English, Tamil, mixed, or unknown)
    lang_info = detect_language(normalized)

    return TextInputResponse(
        status="success",
        input_type="text",
        original_text=raw_text,
        normalized_text=normalized,
        language_info=lang_info,
        character_count=char_count,
        word_count=word_count,
        warnings=[],
    )


@router.post(
    "/image",
    response_model=ImageInputResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload image, screenshot, or poster for OCR and normalization",
)
async def process_image_input(file: UploadFile = File(...)) -> ImageInputResponse:
    """Process an uploaded screenshot or poster image.

    Validates format, size, dimensions, and integrity.
    Executes primary Tesseract OCR (with eng+tam) and conditionally falls back to
    Gemini 3.1 Flash Lite Vision when primary output is inadequate.
    """
    # 1. Read binary contents
    try:
        file_bytes = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {str(e)}",
        )

    filename = file.filename or "upload"
    content_type = file.content_type or "application/octet-stream"

    # 2. Validate and decode image
    try:
        img, img_metadata = validate_and_load_image(file_bytes, filename, content_type)
    except ImageValidationError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)

    # 3. Primary OCR: Tesseract
    (
        tess_text,
        conf_info,
        tess_avail,
        eng_avail,
        tam_avail,
        ocr_warnings,
    ) = run_tesseract_ocr(img)

    # 4. Evaluate primary OCR quality
    is_adequate, fallback_reason = evaluate_ocr_adequacy(
        extracted_text=tess_text,
        conf_info=conf_info,
        tesseract_available=tess_avail,
        tamil_available=tam_avail,
        threshold=settings.ocr_confidence_threshold,
    )

    fallback_triggered = False
    fallback_text: str | None = None
    selected_engine = "tesseract"
    final_raw_text = tess_text
    uncertainty_flag = False

    # 5. Conditional Fallback: Gemini Vision
    if not is_adequate:
        fallback_triggered = True
        gemini_text, gemini_error = await transcribe_image_with_gemini(
            image_bytes=file_bytes,
            mime_type=img_metadata.content_type,
        )

        if gemini_text is not None and gemini_text.strip():
            fallback_text = gemini_text
            final_raw_text = gemini_text
            selected_engine = "gemini_vision"
        else:
            # Fallback could not execute or failed
            selected_engine = "tesseract"
            final_raw_text = tess_text
            uncertainty_flag = True
            if gemini_error:
                ocr_warnings.append(f"Fallback attempted but failed: {gemini_error}")
    else:
        # Tesseract adequate
        selected_engine = "tesseract"
        final_raw_text = tess_text

    # 6. Normalize final extracted text
    normalized = normalize_text(final_raw_text)

    # 7. Script / Language detection
    lang_info = detect_language(normalized)

    # 8. Set uncertainty flag if empty or low quality
    if not normalized:
        uncertainty_flag = True
        ocr_warnings.append("No readable text could be extracted from the image.")

    ocr_meta = OCRMetadata(
        primary_engine="tesseract",
        fallback_engine="gemini_vision" if fallback_triggered else None,
        selected_engine=selected_engine,
        primary_ocr_text=tess_text,
        fallback_ocr_text=fallback_text,
        fallback_triggered=fallback_triggered,
        fallback_reason=fallback_reason,
        confidence_info=conf_info,
        tesseract_available=tess_avail,
        tamil_data_available=tam_avail,
        uncertainty_flag=uncertainty_flag,
        warnings=ocr_warnings,
    )

    return ImageInputResponse(
        status="success" if not uncertainty_flag else "partial_uncertain",
        input_type="image",
        extracted_text=final_raw_text,
        normalized_text=normalized,
        language_info=lang_info,
        ocr_metadata=ocr_meta,
        image_metadata=img_metadata,
        warnings=ocr_warnings,
    )

