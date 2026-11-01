"""Image validation, inspection, and temporary file management service for FactFusion AI."""

import io
import os
import tempfile
from contextlib import contextmanager
from typing import Generator, Tuple
from PIL import Image, UnidentifiedImageError

from app.config import settings
from app.schemas.input_schemas import ImageMetadata


# Supported format mappings
SUPPORTED_FORMATS = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
}

# Explicitly unsupported common formats to provide helpful rejection messages
UNSUPPORTED_FORMATS = {"GIF", "BMP", "TIFF", "ICO", "PDF"}


class ImageValidationError(Exception):
    """Custom exception raised when an uploaded image fails validation."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def validate_and_load_image(
    file_bytes: bytes, filename: str, content_type: str
) -> Tuple[Image.Image, ImageMetadata]:
    """Validate image file size, format, dimensions, and integrity.

    Args:
        file_bytes: Raw binary content of the uploaded file.
        filename: Original file name provided by the client.
        content_type: Header-reported MIME type.

    Returns:
        Tuple of (Decoded PIL Image in RGB mode, ImageMetadata schema).

    Raises:
        ImageValidationError: If image is empty, oversized, corrupted, or unsupported.
    """
    file_size = len(file_bytes)

    # 1. Empty file validation
    if file_size == 0:
        raise ImageValidationError("Uploaded image file is empty (0 bytes).", status_code=400)

    # 2. File size validation
    if file_size > settings.max_image_size_bytes:
        max_mb = settings.max_image_size_bytes / (1024 * 1024)
        raise ImageValidationError(
            f"Image file size ({file_size / (1024 * 1024):.2f} MB) exceeds maximum allowed limit of {max_mb:.0f} MB.",
            status_code=413,
        )

    # 3. Quick MIME type pre-check (client-reported)
    # Reject obvious non-images or unsupported document types (e.g. PDF)
    if "pdf" in filename.lower() or content_type == "application/pdf":
        raise ImageValidationError(
            "PDF documents are not supported in Phase 2. Supported formats: PNG, JPEG, WEBP.",
            status_code=415,
        )

    # 4. Binary integrity verification via Pillow
    try:
        buffer = io.BytesIO(file_bytes)
        temp_img = Image.open(buffer)
        raw_format = (temp_img.format or "").upper()

        # Check for unsupported common formats
        if raw_format in UNSUPPORTED_FORMATS:
            raise ImageValidationError(
                f"Image format '{raw_format}' is not supported. Supported formats: PNG, JPEG, WEBP.",
                status_code=415,
            )

        # Check against strictly supported formats
        if raw_format not in SUPPORTED_FORMATS:
            raise ImageValidationError(
                f"Unsupported image format '{raw_format}'. Supported formats: PNG, JPEG, WEBP.",
                status_code=415,
            )

        # Run verify() to detect truncated or corrupted image data
        temp_img.verify()

    except UnidentifiedImageError:
        raise ImageValidationError(
            "Could not decode image. The file is either corrupted or not a valid image.",
            status_code=400,
        )
    except ImageValidationError:
        raise
    except Exception as e:
        raise ImageValidationError(
            f"Image corrupted or invalid: {str(e)}", status_code=400
        )

    # 5. Re-open image for processing (verify closes/invalidates the stream)
    try:
        buffer.seek(0)
        img = Image.open(buffer)
        width, height = img.size
        actual_format = img.format or raw_format
    except Exception as e:
        raise ImageValidationError(
            f"Failed to load image after verification: {str(e)}", status_code=400
        )

    # 6. Dimension validation
    min_dim = 10
    if width < min_dim or height < min_dim:
        raise ImageValidationError(
            f"Image dimensions ({width}x{height}) are too small. Minimum required dimension is {min_dim}x{min_dim} pixels.",
            status_code=422,
        )

    max_dim = settings.max_image_dimension
    if width > max_dim or height > max_dim:
        raise ImageValidationError(
            f"Image dimensions ({width}x{height}) exceed maximum allowed limit of {max_dim}x{max_dim} pixels.",
            status_code=422,
        )

    # Normalize image to RGB for OCR processing (handles RGBA, Palette, Greyscale)
    if img.mode != "RGB":
        img = img.convert("RGB")

    metadata = ImageMetadata(
        filename=filename,
        content_type=SUPPORTED_FORMATS.get(actual_format, content_type),
        file_size_bytes=file_size,
        dimensions={"width": width, "height": height},
        format=actual_format,
    )

    return img, metadata


@contextmanager
def safe_temp_image_file(file_bytes: bytes, suffix: str = ".png") -> Generator[str, None, None]:
    """Context manager that writes bytes to a temporary file and guarantees its deletion.

    Args:
        file_bytes: Raw binary content to write.
        suffix: File extension (e.g., .png).

    Yields:
        Absolute path to the temporary file.
    """
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_path = temp_file.name
    try:
        temp_file.write(file_bytes)
        temp_file.flush()
        temp_file.close()
        yield temp_path
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

