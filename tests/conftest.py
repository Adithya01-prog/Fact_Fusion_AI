"""Pytest fixtures and helpers for FactFusion AI testing."""

import io
import pytest
from PIL import Image, ImageDraw


@pytest.fixture
def create_test_image():
    """Factory fixture to create in-memory PNG/JPEG/WEBP images with specified dimensions and text."""
    def _create(
        text: str = "Test Image",
        width: int = 300,
        height: int = 150,
        format_name: str = "PNG",
        bg_color: str = "white",
        text_color: str = "black",
    ) -> bytes:
        img = Image.new("RGB", (width, height), color=bg_color)
        draw = ImageDraw.Draw(img)
        draw.text((20, 50), text, fill=text_color)
        buffer = io.BytesIO()
        img.save(buffer, format=format_name)
        return buffer.getvalue()

    return _create

