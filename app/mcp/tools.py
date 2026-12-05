"""Official MCP tool definitions for FactFusion AI evidence retrieval.

Step 4 of 8: Exposes Tavily Search and Google Fact Check APIs as genuine MCP SDK tools
with validated schemas, sanitized error reporting, and standard CallToolResult payloads.
"""

from contextlib import contextmanager
from contextvars import ContextVar
import json
import re
from typing import Iterator, List, Literal, Optional
import httpx
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

from app.config import settings
from app.tools.google_fact_check_client import search_fact_check
from app.tools.tavily_client import search_tavily

# Optional per-context HTTP client used strictly by offline test fixtures to mock provider APIs
# while exercising the real MCP server/client protocol stack end-to-end.
_provider_http_client: ContextVar[Optional[httpx.AsyncClient]] = ContextVar(
    "mcp_provider_http_client", default=None
)


@contextmanager
def bind_provider_http_client(client: Optional[httpx.AsyncClient]) -> Iterator[None]:
    """Bind an optional httpx.AsyncClient to the current async context for provider tools."""
    token = _provider_http_client.set(client)
    try:
        yield
    finally:
        _provider_http_client.reset(token)


def _sanitize_error_text(message: str) -> str:
    """Ensure no configured secret values or key query params appear in MCP error output."""
    sanitized = message or "Tool execution failed."
    for secret in (
        settings.tavily_api_key,
        settings.google_fact_check_api_key,
        settings.gemini_api_key,
    ):
        if secret and secret.strip():
            sanitized = sanitized.replace(secret.strip(), "[REDACTED]")
    sanitized = re.sub(r"([?&](?:key|api_key)=)[^&\s]+", r"\1[REDACTED]", sanitized, flags=re.I)
    return sanitized


def _error_result(message: str) -> CallToolResult:
    """Construct a standard MCP error CallToolResult."""
    return CallToolResult(
        content=[TextContent(type="text", text=_sanitize_error_text(message))],
        is_error=True,
    )


def _success_result(payload: dict) -> CallToolResult:
    """Construct a standard MCP success CallToolResult with JSON text and structured content."""
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload,
        is_error=False,
    )


def register_mcp_tools(server: MCPServer) -> None:
    """Register FactFusion AI evidence retrieval tools on the given MCPServer instance."""

    @server.tool(
        name="tavily_search",
        description=(
            "Search live web news and online documents using the Tavily Search API. "
            "Returns titles, URLs, snippets, publication dates, and source attribution."
        ),
    )
    async def tavily_search(
        query: str,
        max_results: int = 5,
        search_depth: Literal["basic", "advanced"] = "basic",
        include_domains: Optional[List[str]] = None,
        exclude_domains: Optional[List[str]] = None,
    ) -> CallToolResult:
        """Execute live web news retrieval via Tavily Search API."""
        if not query or not query.strip():
            return _error_result("Missing or empty required argument: 'query'")
        if max_results < 1 or max_results > 20:
            return _error_result("Argument 'max_results' must be between 1 and 20.")

        try:
            resp = await search_tavily(
                query=query,
                max_results=max_results,
                search_depth=search_depth,
                include_domains=include_domains,
                exclude_domains=exclude_domains,
                http_client=_provider_http_client.get(),
            )
        except Exception as exc:
            return _error_result(f"Tavily tool invocation failed: {type(exc).__name__}")

        if resp.get("status") == "failed":
            warnings = resp.get("warnings", ["Tavily search failed."])
            return _error_result("; ".join(str(w) for w in warnings))

        results = resp.get("results", [])
        return _success_result(
            {
                "results": results,
                "query": query,
                "total_results": len(results),
            }
        )

    @server.tool(
        name="google_fact_check_search",
        description=(
            "Search existing published fact-checks using the Google Fact Check Tools Claim Search API. "
            "Returns verified claim reviews, publisher names, review URLs, and textual verdicts."
        ),
    )
    async def google_fact_check_search(
        query: str,
        language_code: Optional[str] = None,
        page_size: int = 5,
        max_age_days: Optional[int] = None,
    ) -> CallToolResult:
        """Execute published ClaimReview lookup via Google Fact Check Tools API."""
        if not query or not query.strip():
            return _error_result("Missing or empty required argument: 'query'")
        if page_size < 1 or page_size > 20:
            return _error_result("Argument 'page_size' must be between 1 and 20.")
        if max_age_days is not None and max_age_days < 1:
            return _error_result("Argument 'max_age_days' must be a positive integer.")

        try:
            resp = await search_fact_check(
                query=query,
                language_code=language_code,
                page_size=page_size,
                max_age_days=max_age_days,
                http_client=_provider_http_client.get(),
            )
        except Exception as exc:
            return _error_result(f"Google Fact Check tool invocation failed: {type(exc).__name__}")

        if resp.get("status") == "failed":
            warnings = resp.get("warnings", ["Google Fact Check search failed."])
            return _error_result("; ".join(str(w) for w in warnings))

        claims = resp.get("claims", [])
        return _success_result(
            {
                "claims": claims,
                "query": query,
                "total_claims": len(claims),
            }
        )
