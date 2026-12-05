"""Google Fact Check Tools Claim Search API client.

Step 4 of 8: Queries the Google Fact Check Tools Claim Search API for published ClaimReview records.
"""

from typing import Any, Dict, List, Optional
import httpx

from app.config import settings

GOOGLE_FACT_CHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"


async def search_fact_check(
    query: str,
    language_code: Optional[str] = None,
    page_size: int = 5,
    max_age_days: Optional[int] = None,
    timeout_seconds: float = 15.0,
    http_client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Search Google Fact Check Tools Claim Search API for existing ClaimReview records.

    Args:
        query: Query string or claim text to search.
        language_code: Optional language code (e.g. 'en', 'ta') to filter fact checks.
        page_size: Maximum number of claim records to return (default 5).
        max_age_days: Maximum age of fact checks in days.
        timeout_seconds: HTTP request timeout.
        http_client: Optional injected httpx.AsyncClient.

    Returns:
        Structured dictionary containing 'claims', 'query', 'status', and 'warnings'.
    """
    if not query or not query.strip():
        return {
            "status": "failed",
            "query": query,
            "claims": [],
            "warnings": ["Query string is empty."],
        }

    if not settings.is_google_fact_check_configured:
        return {
            "status": "failed",
            "query": query,
            "claims": [],
            "warnings": ["Google Fact Check API key is not configured in local environment (.env)."],
        }

    params: Dict[str, Any] = {
        "key": settings.google_fact_check_api_key,
        "query": query.strip(),
        "pageSize": max(1, min(page_size, 20)),
    }
    if language_code:
        params["languageCode"] = language_code
    if max_age_days:
        params["maxAgeDays"] = max_age_days

    async def _send(client: httpx.AsyncClient) -> Dict[str, Any]:
        try:
            resp = await client.get(
                GOOGLE_FACT_CHECK_URL,
                params=params,
                timeout=timeout_seconds,
            )

            if resp.status_code == 401 or resp.status_code == 403:
                return {
                    "status": "failed",
                    "query": query,
                    "claims": [],
                    "warnings": ["Google Fact Check API authentication failed (invalid or unauthorized API key)."],
                }
            elif resp.status_code == 429:
                return {
                    "status": "failed",
                    "query": query,
                    "claims": [],
                    "warnings": ["Google Fact Check API rate limit exceeded (HTTP 429)."],
                }
            elif resp.status_code >= 500:
                return {
                    "status": "failed",
                    "query": query,
                    "claims": [],
                    "warnings": [f"Google Fact Check API server error (HTTP {resp.status_code})."],
                }

            resp.raise_for_status()
            data = resp.json()

            raw_claims = data.get("claims", [])
            normalized_claims = []
            for item in raw_claims:
                if not isinstance(item, dict):
                    continue

                claim_text = item.get("text", "")
                claimant = item.get("claimant", "")
                claim_date = item.get("claimDate", "")

                reviews = []
                for r in item.get("claimReview", []):
                    if not isinstance(r, dict):
                        continue
                    pub = r.get("publisher", {})
                    reviews.append(
                        {
                            "publisher_name": pub.get("name", "") if isinstance(pub, dict) else "",
                            "publisher_site": pub.get("site", "") if isinstance(pub, dict) else "",
                            "review_url": r.get("url", ""),
                            "review_title": r.get("title", ""),
                            "review_date": r.get("reviewDate", ""),
                            "textual_rating": r.get("textualRating", ""),
                            "language_code": r.get("languageCode", ""),
                        }
                    )

                normalized_claims.append(
                    {
                        "claim_text": claim_text,
                        "claimant": claimant,
                        "claim_date": claim_date,
                        "reviews": reviews,
                    }
                )

            return {
                "status": "success",
                "query": query,
                "claims": normalized_claims,
                "total_claims": len(normalized_claims),
                "warnings": [],
            }

        except httpx.TimeoutException:
            return {
                "status": "failed",
                "query": query,
                "claims": [],
                "warnings": [f"Google Fact Check API request timed out after {timeout_seconds} seconds."],
            }
        except httpx.RequestError as exc:
            return {
                "status": "failed",
                "query": query,
                "claims": [],
                "warnings": [f"Network error communicating with Google Fact Check API: {type(exc).__name__}"],
            }
        except Exception as exc:
            return {
                "status": "failed",
                "query": query,
                "claims": [],
                "warnings": [f"Unexpected error during Google Fact Check search: {str(exc)}"],
            }

    if http_client is not None:
        return await _send(http_client)
    else:
        async with httpx.AsyncClient() as client:
            return await _send(client)

