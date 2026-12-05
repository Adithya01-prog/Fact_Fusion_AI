"""Tavily Search API client for live web news and evidence retrieval.

Step 4 of 8: Provides direct API integration for the Tavily live search engine.
"""

from typing import Any, Dict, List, Optional
import httpx

from app.config import settings

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


async def search_tavily(
    query: str,
    max_results: int = 5,
    search_depth: str = "basic",
    include_domains: Optional[List[str]] = None,
    exclude_domains: Optional[List[str]] = None,
    timeout_seconds: float = 15.0,
    http_client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Execute live web search using the Tavily Search API.

    Args:
        query: Search query string.
        max_results: Maximum number of search results to return (default 5).
        search_depth: Search depth, either 'basic' or 'advanced'.
        include_domains: Optional list of domains to restrict search to.
        exclude_domains: Optional list of domains to exclude from search.
        timeout_seconds: HTTP request timeout.
        http_client: Optional injected httpx.AsyncClient for testing/connection pooling.

    Returns:
        Structured dictionary containing 'results', 'query', 'status', and 'warnings'.
    """
    if not query or not query.strip():
        return {
            "status": "failed",
            "query": query,
            "results": [],
            "warnings": ["Query string is empty."],
        }

    if not settings.is_tavily_configured:
        return {
            "status": "failed",
            "query": query,
            "results": [],
            "warnings": ["Tavily API key is not configured in local environment (.env)."],
        }

    payload: Dict[str, Any] = {
        "api_key": settings.tavily_api_key,
        "query": query.strip(),
        "max_results": max(1, min(max_results, 20)),
        "search_depth": search_depth if search_depth in ("basic", "advanced") else "basic",
        "include_answer": False,
        "include_raw_content": False,
    }
    if include_domains:
        payload["include_domains"] = include_domains
    if exclude_domains:
        payload["exclude_domains"] = exclude_domains

    async def _send(client: httpx.AsyncClient) -> Dict[str, Any]:
        try:
            resp = await client.post(
                TAVILY_SEARCH_URL,
                json=payload,
                timeout=timeout_seconds,
            )

            if resp.status_code == 401 or resp.status_code == 403:
                return {
                    "status": "failed",
                    "query": query,
                    "results": [],
                    "warnings": ["Tavily API authentication failed (invalid or rejected API key)."],
                }
            elif resp.status_code == 429:
                return {
                    "status": "failed",
                    "query": query,
                    "results": [],
                    "warnings": ["Tavily API free-tier quota exhausted (HTTP 429)."],
                }
            elif resp.status_code >= 500:
                return {
                    "status": "failed",
                    "query": query,
                    "results": [],
                    "warnings": [f"Tavily API server error (HTTP {resp.status_code})."],
                }

            resp.raise_for_status()
            data = resp.json()

            raw_results = data.get("results", [])
            normalized_results = []
            for item in raw_results:
                if not isinstance(item, dict):
                    continue
                normalized_results.append(
                    {
                        "title": item.get("title", ""),
                        "url": item.get("url", ""),
                        "content": item.get("content", ""),
                        "score": float(item.get("score", 0.0)),
                        "published_date": item.get("published_date"),
                        "source": item.get("source", ""),
                    }
                )

            return {
                "status": "success",
                "query": query,
                "results": normalized_results,
                "warnings": [],
            }

        except httpx.TimeoutException:
            return {
                "status": "failed",
                "query": query,
                "results": [],
                "warnings": [f"Tavily API request timed out after {timeout_seconds} seconds."],
            }
        except httpx.RequestError as exc:
            return {
                "status": "failed",
                "query": query,
                "results": [],
                "warnings": [f"Network error communicating with Tavily API: {type(exc).__name__}"],
            }
        except Exception as exc:
            return {
                "status": "failed",
                "query": query,
                "results": [],
                "warnings": [f"Unexpected error during Tavily search: {str(exc)}"],
            }

    if http_client is not None:
        return await _send(http_client)
    else:
        async with httpx.AsyncClient() as client:
            return await _send(client)

