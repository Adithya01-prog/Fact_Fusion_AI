"""Unit tests for image file validation, format constraints, and temporary file cleanup."""

import io
import os
import pytest
from PIL import Image

from app.config import settings
from app.services.image_processing import (
    ImageValidationError,
    safe_temp_image_file,
    validate_and_load_image,
)


def test_valid_image_formats(create_test_image):
    """Test that PNG, JPEG, and WEBP formats are accepted and loaded."""
    for fmt, mime in [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")]:
        img_bytes = create_test_image(format_name=fmt)
        img, meta = validate_and_load_image(img_bytes, f"test.{fmt.lower()}", mime)
        assert img is not None
        assert meta.format == fmt
        assert meta.dimensions["width"] == 300
        assert meta.dimensions["height"] == 150


def test_empty_image_rejected():
    """Test that empty (0 bytes) file upload is rejected with HTTP 400."""
    with pytest.raises(ImageValidationError) as exc_info:
        validate_and_load_image(b"", "empty.png", "image/png")
    assert exc_info.value.status_code == 400
    assert "empty" in exc_info.value.message.lower()


def test_oversized_image_rejected():
    """Test that file exceeding MAX_IMAGE_SIZE_BYTES is rejected with HTTP 413."""
    oversized_bytes = b"0" * (settings.max_image_size_bytes + 1024)
    with pytest.raises(ImageValidationError) as exc_info:
        validate_and_load_image(oversized_bytes, "huge.png", "image/png")
    assert exc_info.value.status_code == 413
    assert "exceeds maximum allowed limit" in exc_info.value.message


def test_corrupted_image_rejected():
    """Test that corrupted image bytes fail decode and verify with HTTP 400."""
    corrupted_bytes = b"\x89PNG\r\n\x1a\n" + b"CORRUPTED_GARBAGE_BYTES_12345"
    with pytest.raises(ImageValidationError) as exc_info:
        validate_and_load_image(corrupted_bytes, "corrupt.png", "image/png")
    assert exc_info.value.status_code == 400
    assert "corrupt" in exc_info.value.message.lower() or "decode" in exc_info.value.message.lower()


def test_unsupported_format_rejected():
    """Test that unsupported image formats like BMP, GIF, and PDF are rejected with HTTP 415."""
    # Create BMP in memory
    img = Image.new("RGB", (100, 100), color="blue")
    bmp_buffer = io.BytesIO()
    img.save(bmp_buffer, format="BMP")
    bmp_bytes = bmp_buffer.getvalue()

    with pytest.raises(ImageValidationError) as exc_info:
        validate_and_load_image(bmp_bytes, "test.bmp", "image/bmp")
    assert exc_info.value.status_code == 415
    assert "not supported" in exc_info.value.message.lower()

    # Test PDF filename
    with pytest.raises(ImageValidationError) as exc_info_pdf:
        validate_and_load_image(b"%PDF-1.4...", "document.pdf", "application/pdf")
    assert exc_info_pdf.value.status_code == 415


def test_image_dimension_limits(create_test_image):
    """Test rejection when image dimensions exceed 4096px or are below 10px."""
    # Too small
    small_bytes = create_test_image(width=5, height=5)
    with pytest.raises(ImageValidationError) as exc_info_small:
        validate_and_load_image(small_bytes, "tiny.png", "image/png")
    assert exc_info_small.value.status_code == 422
    assert "too small" in exc_info_small.value.message

    # Exceeding dimension limit
    limit = settings.max_image_dimension
    oversized_dim_img = Image.new("RGB", (limit + 10, 100), color="white")
    buf = io.BytesIO()
    oversized_dim_img.save(buf, format="PNG")
    with pytest.raises(ImageValidationError) as exc_info_large:
        validate_and_load_image(buf.getvalue(), "wide.png", "image/png")
    assert exc_info_large.value.status_code == 422
    assert "exceed maximum allowed limit" in exc_info_large.value.message


def test_temporary_file_cleanup(create_test_image):
    """Test that safe_temp_image_file creates a temporary file and cleans it up upon exit."""
    img_bytes = create_test_image()
    temp_path_captured = None

    with safe_temp_image_file(img_bytes, suffix=".png") as temp_path:
        temp_path_captured = temp_path
        assert os.path.exists(temp_path)
        assert os.path.getsize(temp_path) > 0

    # After with-block, verify file was deleted
    assert not os.path.exists(temp_path_captured)

