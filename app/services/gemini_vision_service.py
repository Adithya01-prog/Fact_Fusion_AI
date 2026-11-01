"""Secondary OCR fallback service using Google Gemini Vision via direct HTTP (httpx).

Adheres strictly to the zero-cost requirement and provides transcription-only prompting
without claim verification or word fabrication.
"""

import base64
from typing import Optional, Tuple
import httpx

from app.config import settings

# Explicit OCR transcription prompt ensuring faithful extraction
VISION_OCR_PROMPT = (
    "You are an objective OCR transcription tool. "
    "Transcribe all readable text from this image verbatim in its original language (English, Tamil, or both). "
    "Do not correct spelling errors. Do not translate. "
    "Do not evaluate, judge, or comment on whether the claims are true or false. "
    "If any word or character is unreadable, represent it strictly as [unreadable]. "
    "Output ONLY the transcribed text."
)

GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


async def transcribe_image_with_gemini(
    image_bytes: bytes,
    mime_type: str,
    timeout_seconds: float = 20.0,
    http_client: Optional[httpx.AsyncClient] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Transcribe an image using Gemini Vision via direct REST API call.

    Args:
        image_bytes: Raw binary bytes of the image file.
        mime_type: MIME type of the image ('image/png', 'image/jpeg', 'image/webp').
        timeout_seconds: Request timeout in seconds.
        http_client: Optional injected httpx.AsyncClient (for testing and connection pooling).

    Returns:
        Tuple of (transcribed_text, error_message). If successful, error_message is None.
    """
    # 1. Check if Gemini API key is configured
    if not settings.is_gemini_configured:
        return None, "Gemini API key is not configured in local environment (.env)."

    # 2. Encode image to Base64
    b64_image = base64.b64encode(image_bytes).decode("utf-8")

    # 3. Construct API request body according to official REST specification
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": VISION_OCR_PROMPT},
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": b64_image,
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 2048,
        },
    }

    url = f"{GEMINI_API_BASE_URL}/{settings.gemini_vision_model}:generateContent"

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": settings.gemini_api_key,
    }

    # 4. Execute HTTP request (reusing injected client or creating a scoped one)
    async def _send_request(client: httpx.AsyncClient) -> Tuple[Optional[str], Optional[str]]:
        try:
            response = await client.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout_seconds,
            )

            # Handle HTTP errors gracefully
            if response.status_code == 429:
                return None, "Gemini API free-tier quota exhausted (HTTP 429)."
            elif response.status_code in (401, 403):
                return None, "Gemini API authentication rejected. Please check your GEMINI_API_KEY."
            elif response.status_code == 400:
                return None, f"Gemini API rejected request format (HTTP 400): {response.text}"
            elif response.status_code >= 500:
                return None, f"Gemini API service temporarily unavailable (HTTP {response.status_code})."

            response.raise_for_status()

            # Parse response
            data = response.json()
            candidates = data.get("candidates", [])
            if not candidates:
                return None, "Gemini Vision returned no candidates in response."

            first_candidate = candidates[0]
            content = first_candidate.get("content", {})
            parts = content.get("parts", [])
            if not parts:
                return None, "Gemini Vision returned empty content parts."

            extracted_text = parts[0].get("text", "").strip()
            return extracted_text, None

        except httpx.TimeoutException:
            return None, f"Gemini Vision request timed out after {timeout_seconds} seconds."
        except httpx.RequestError as exc:
            return None, f"Network error during Gemini Vision request: {type(exc).__name__}"
        except Exception as exc:
            return None, f"Unexpected error during Gemini Vision processing: {str(exc)}"

    if http_client is not None:
        return await _send_request(http_client)
    else:
        async with httpx.AsyncClient() as client:
            return await _send_request(client)

