"""Tests for Phase 5: Genuine Model Context Protocol (MCP) Implementation.

Verifies official MCP SDK server initialization, capability negotiation, standard tool
discovery (tools/list), tool invocation (tools/call) over both SDK memory streams and
FastAPI Streamable HTTP (/mcp), error/secret handling, session lifecycle, and Phase 6
integration using 100% offline mocked provider HTTP fixtures.
"""

import json
import httpx
import httpx2
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import TextContent
import pytest

from app.main import create_app
from app.mcp.client import (
    FactFusionMCPClient,
    extract_mcp_tool_error,
    extract_mcp_tool_payload,
)
from app.mcp.tools import _provider_http_client
from app.schemas.plan_schemas import ClaimVerificationPlan
from app.services.embedding_service import embedding_service
from app.services.live_evidence_service import retrieve_live_evidence_for_plans


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ---------------------------------------------------------------------------
# 1. Official MCP Initialization, Capabilities, Discovery & Streamable HTTP
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_mcp_initialization_capabilities_and_tool_discovery():
    """Verify official MCP handshake, capability negotiation, and tools/list schemas."""
    async with FactFusionMCPClient() as client:
        init_res = client.initialize_result
        assert init_res is not None
        assert init_res.server_info.name == "FactFusion AI MCP Server"
        assert init_res.server_info.version == "0.1.0"
        assert init_res.protocol_version
        assert init_res.capabilities.tools is not None

        tools = await client.list_tools()
        tool_map = {t.name: t for t in tools}
        assert "tavily_search" in tool_map
        assert "google_fact_check_search" in tool_map

        tavily_schema = tool_map["tavily_search"].input_schema
        assert "query" in tavily_schema["properties"]
        assert "max_results" in tavily_schema["properties"]
        assert "search_depth" in tavily_schema["properties"]
        assert "query" in tavily_schema["required"]

        fc_schema = tool_map["google_fact_check_search"].input_schema
        assert "query" in fc_schema["properties"]
        assert "language_code" in fc_schema["properties"]
        assert "page_size" in fc_schema["properties"]
        assert "query" in fc_schema["required"]


@pytest.mark.anyio
async def test_streamable_http_mcp_endpoint_end_to_end(monkeypatch):
    """Verify external SDK streamable_http_client connects to FastAPI /mcp, negotiates, lists, and invokes tools."""
    monkeypatch.setattr("app.tools.tavily_client.settings.tavily_api_key", "mock_tavily_key")
    monkeypatch.setattr(
        "app.tools.google_fact_check_client.settings.google_fact_check_api_key", "mock_fc_key"
    )

    async def mock_provider_handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "api.tavily.com/search" in url_str:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Streamable HTTP Tavily Result",
                            "url": "https://example.com/streamable-news",
                            "content": "Verified snippet retrieved via /mcp Streamable HTTP.",
                            "score": 0.94,
                            "published_date": "2026-03-01",
                            "source": "example.com",
                        }
                    ]
                },
            )
        if "factchecktools.googleapis.com" in url_str:
            return httpx.Response(
                200,
                json={
                    "claims": [
                        {
                            "text": "Test claim via Streamable HTTP",
                            "claimant": "Social Post",
                            "claimDate": "2026-03-01T00:00:00Z",
                            "claimReview": [
                                {
                                    "publisher": {"name": "BOOM", "site": "boomlive.in"},
                                    "url": "https://boomlive.in/factcheck/1",
                                    "title": "False claim check",
                                    "reviewDate": "2026-03-02T00:00:00Z",
                                    "textualRating": "False",
                                    "languageCode": "en",
                                }
                            ],
                        }
                    ]
                },
            )
        return httpx.Response(404)

    test_app = create_app(use_default_mcp_server=False)
    mcp_srv = test_app.state.mcp_server

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_provider_handler)) as provider_client:
        from app.mcp.tools import bind_provider_http_client

        with bind_provider_http_client(provider_client):
            async with mcp_srv.session_manager.run():
                async with httpx2.AsyncClient(
                    transport=httpx2.ASGITransport(app=test_app),
                    base_url="http://127.0.0.1:8000",
                ) as asgi_client:
                    health_res = await asgi_client.get("/health")
                    assert health_res.status_code == 200

                    async with streamable_http_client(
                        "http://127.0.0.1:8000/mcp", http_client=asgi_client
                    ) as (read_stream, write_stream):
                        async with ClientSession(read_stream, write_stream) as session:
                            init_res = await session.initialize()
                            assert init_res.server_info.name == "FactFusion AI MCP Server"

                            tools_res = await session.list_tools()
                            assert {t.name for t in tools_res.tools} == {
                                "tavily_search",
                                "google_fact_check_search",
                            }

                            tav_res = await session.call_tool(
                                "tavily_search", {"query": "RBI repo rate", "max_results": 2}
                            )
                            assert tav_res.is_error is False
                            tav_payload = extract_mcp_tool_payload(tav_res)
                            assert tav_payload["total_results"] == 1
                            assert (
                                tav_payload["results"][0]["title"]
                                == "Streamable HTTP Tavily Result"
                            )

                            fc_res = await session.call_tool(
                                "google_fact_check_search",
                                {"query": "Test claim", "language_code": "en"},
                            )
                            assert fc_res.is_error is False
                            fc_payload = extract_mcp_tool_payload(fc_res)
                            assert fc_payload["total_claims"] == 1
                            assert fc_payload["claims"][0]["reviews"][0]["textual_rating"] == "False"


# ---------------------------------------------------------------------------
# 2. Tool Execution, Validation, Errors, and Secret Protection via SDK
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_tavily_tool_execution_success(monkeypatch):
    """Verify tavily_search invocation returns standard MCP CallToolResult."""
    monkeypatch.setattr("app.tools.tavily_client.settings.tavily_api_key", "mock_tavily_key")

    mock_response_data = {
        "results": [
            {
                "title": "RBI cuts repo rate by 25 bps",
                "url": "https://example.com/rbi-rate-cut",
                "content": "The Reserve Bank of India reduced the key repo rate to 6.25 percent.",
                "score": 0.95,
                "published_date": "2026-02-10",
                "source": "example.com",
            }
        ]
    }

    async def mock_handler(request: httpx.Request):
        assert "api.tavily.com/search" in str(request.url)
        return httpx.Response(200, json=mock_response_data)

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as http_client:
        async with FactFusionMCPClient(provider_http_client=http_client) as mcp_client:
            res = await mcp_client.call_tool(
                "tavily_search",
                {"query": "RBI repo rate 2026", "max_results": 3, "search_depth": "basic"},
            )

    assert res.is_error is False
    assert isinstance(res.content[0], TextContent)
    parsed_text = json.loads(res.content[0].text)
    payload = extract_mcp_tool_payload(res)
    assert payload == parsed_text
    assert payload["total_results"] == 1
    assert payload["results"][0]["title"] == "RBI cuts repo rate by 25 bps"
    assert payload["results"][0]["url"] == "https://example.com/rbi-rate-cut"


@pytest.mark.anyio
async def test_google_fact_check_tool_execution_success(monkeypatch):
    """Verify google_fact_check_search invocation returns standard MCP CallToolResult."""
    monkeypatch.setattr(
        "app.tools.google_fact_check_client.settings.google_fact_check_api_key", "mock_fc_key"
    )

    mock_response_data = {
        "claims": [
            {
                "text": "Government announced free electricity for all households.",
                "claimant": "Viral social media post",
                "claimDate": "2026-01-15T00:00:00Z",
                "claimReview": [
                    {
                        "publisher": {"name": "PIB Fact Check", "site": "pib.gov.in"},
                        "url": "https://pib.gov.in/factcheck/123",
                        "title": "Claim of free electricity scheme is fake",
                        "reviewDate": "2026-01-16T00:00:00Z",
                        "textualRating": "Fake",
                        "languageCode": "en",
                    }
                ],
            }
        ]
    }

    async def mock_handler(request: httpx.Request):
        assert "factchecktools.googleapis.com" in str(request.url)
        assert "key=mock_fc_key" in str(request.url)
        return httpx.Response(200, json=mock_response_data)

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as http_client:
        async with FactFusionMCPClient(provider_http_client=http_client) as mcp_client:
            res = await mcp_client.call_tool(
                "google_fact_check_search",
                {"query": "free electricity scheme", "language_code": "en"},
            )

    assert res.is_error is False
    payload = extract_mcp_tool_payload(res)
    assert payload["total_claims"] == 1
    claim = payload["claims"][0]
    assert "free electricity" in claim["claim_text"]
    assert claim["reviews"][0]["publisher_name"] == "PIB Fact Check"
    assert claim["reviews"][0]["textual_rating"] == "Fake"


@pytest.mark.anyio
async def test_mcp_tools_missing_api_keys(monkeypatch):
    """Verify MCP tools return standard is_error=True when API keys are unconfigured."""
    monkeypatch.setattr("app.tools.tavily_client.settings.tavily_api_key", "")
    monkeypatch.setattr("app.tools.google_fact_check_client.settings.google_fact_check_api_key", "")

    async with FactFusionMCPClient() as mcp_client:
        tav_res = await mcp_client.call_tool("tavily_search", {"query": "test query"})
        assert tav_res.is_error is True
        assert "not configured" in extract_mcp_tool_error(tav_res).lower()

        fc_res = await mcp_client.call_tool("google_fact_check_search", {"query": "test query"})
        assert fc_res.is_error is True
        assert "not configured" in extract_mcp_tool_error(fc_res).lower()


@pytest.mark.anyio
async def test_mcp_tools_invalid_and_missing_arguments():
    """Verify SDK schema validation and runtime argument validation return is_error=True."""
    async with FactFusionMCPClient() as mcp_client:
        tav_empty = await mcp_client.call_tool("tavily_search", {"query": "   "})
        assert tav_empty.is_error is True
        assert "empty" in extract_mcp_tool_error(tav_empty).lower()

        fc_missing = await mcp_client.call_tool("google_fact_check_search", {})
        assert fc_missing.is_error is True

        tav_bad_range = await mcp_client.call_tool(
            "tavily_search", {"query": "valid", "max_results": 99}
        )
        assert tav_bad_range.is_error is True

        tav_bad_type = await mcp_client.call_tool(
            "tavily_search", {"query": "valid", "max_results": "invalid_int"}
        )
        assert tav_bad_type.is_error is True


@pytest.mark.anyio
async def test_mcp_tools_api_errors_rate_limits_and_secret_redaction(monkeypatch):
    """Verify HTTP 429, 503, and unexpected errors return sanitized MCP errors without key leakage."""
    monkeypatch.setattr("app.tools.tavily_client.settings.tavily_api_key", "super_secret_tavily")
    monkeypatch.setattr(
        "app.tools.google_fact_check_client.settings.google_fact_check_api_key",
        "super_secret_fc_key",
    )

    async def mock_error_handler(request: httpx.Request):
        if "api.tavily.com" in str(request.url):
            return httpx.Response(429, json={"error": "Rate limit exceeded"})
        return httpx.Response(503, json={"error": "Unavailable"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_error_handler)) as http_client:
        async with FactFusionMCPClient(provider_http_client=http_client) as mcp_client:
            tav_res = await mcp_client.call_tool("tavily_search", {"query": "test"})
            assert tav_res.is_error is True
            tav_err = extract_mcp_tool_error(tav_res)
            assert "quota exhausted" in tav_err.lower()
            assert "super_secret_tavily" not in tav_err

            fc_res = await mcp_client.call_tool("google_fact_check_search", {"query": "test"})
            assert fc_res.is_error is True
            fc_err = extract_mcp_tool_error(fc_res)
            assert "server error" in fc_err.lower()
            assert "super_secret_fc_key" not in fc_err


@pytest.mark.anyio
async def test_mcp_tools_timeouts(monkeypatch):
    """Verify provider timeout exceptions map safely to MCP is_error=True responses."""
    monkeypatch.setattr("app.tools.tavily_client.settings.tavily_api_key", "mock_key")

    async def mock_timeout(request: httpx.Request):
        raise httpx.TimeoutException("Search timed out")

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_timeout)) as http_client:
        async with FactFusionMCPClient(provider_http_client=http_client) as mcp_client:
            res = await mcp_client.call_tool("tavily_search", {"query": "test"})

    assert res.is_error is True
    assert "timed out" in extract_mcp_tool_error(res).lower()


@pytest.mark.anyio
async def test_mcp_unregistered_tool_call():
    """Verify calling a non-existent tool via MCP returns an error CallToolResult."""
    async with FactFusionMCPClient() as mcp_client:
        res = await mcp_client.call_tool("nonexistent_tool", {"query": "abc"})
    assert res.is_error is True
    assert extract_mcp_tool_error(res)


# ---------------------------------------------------------------------------
# 3. Session Lifecycle, Server Unavailability, and Phase 6 Integration
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_mcp_session_lifecycle_and_context_cleanup():
    """Verify MCP client initializes once, closes cleanly, and resets provider contextvar on exit."""
    assert _provider_http_client.get() is None
    dummy_http = httpx.AsyncClient()
    try:
        with pytest.raises(RuntimeError, match="boom"):
            async with FactFusionMCPClient(provider_http_client=dummy_http) as mcp_client:
                assert mcp_client.session is not None
                assert _provider_http_client.get() is dummy_http
                raise RuntimeError("boom")
        assert _provider_http_client.get() is None
        assert mcp_client.session is None
    finally:
        await dummy_http.aclose()


@pytest.mark.anyio
async def test_phase6_handles_mcp_server_unavailable(monkeypatch):
    """Verify Phase 6 fails safely when the MCP client cannot connect to an unavailable MCP server."""
    embedding_service.enable_mock_mode()
    try:
        async def unreachable_enter(self):
            raise ConnectionError("MCP server unavailable")

        monkeypatch.setattr(FactFusionMCPClient, "__aenter__", unreachable_enter)

        plan = ClaimVerificationPlan(
            claim_id="c_down",
            claim_text="Test claim while MCP server is down.",
            verification_objective="Verify safe error handling.",
            live_search_queries=["test query"],
            historical_search_queries=[],
            preferred_source_categories=["established_news"],
            required_languages=["en"],
            planning_rationale="Resilience test.",
        )

        payload = await retrieve_live_evidence_for_plans(plans=[plan], enable_article_fetching=False)
        assert payload.status == "failed"
        assert payload.total_documents_retrieved == 0
        assert any("unavailable" in w.lower() for w in payload.warnings)
    finally:
        embedding_service.disable_mock_mode()


@pytest.mark.anyio
async def test_phase6_reuses_single_mcp_session_across_multiple_claims(monkeypatch):
    """Verify Phase 6 creates one MCP session per retrieval request and executes all claims through it."""
    embedding_service.enable_mock_mode()
    monkeypatch.setattr("app.tools.tavily_client.settings.tavily_api_key", "mock_key")
    monkeypatch.setattr("app.tools.google_fact_check_client.settings.google_fact_check_api_key", "mock_key")

    enter_count = 0
    orig_enter = FactFusionMCPClient.__aenter__

    async def tracked_enter(self):
        nonlocal enter_count
        enter_count += 1
        return await orig_enter(self)

    monkeypatch.setattr(FactFusionMCPClient, "__aenter__", tracked_enter)

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "api.tavily.com" in url_str:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Public News Report",
                            "url": "https://example.com/public-story",
                            "content": "Verified public news snippet content for Phase 6.",
                            "source": "example.com",
                        }
                    ]
                },
            )
        if "factchecktools.googleapis.com" in url_str:
            return httpx.Response(200, json={"claims": []})
        return httpx.Response(404)

    plans = [
        ClaimVerificationPlan(
            claim_id="claim_1",
            claim_text="First factual claim statement.",
            verification_objective="Verify first claim.",
            live_search_queries=["first claim news"],
            historical_search_queries=["first claim check"],
            preferred_source_categories=["established_news"],
            required_languages=["en"],
            planning_rationale="Test 1.",
        ),
        ClaimVerificationPlan(
            claim_id="claim_2",
            claim_text="Second factual claim statement.",
            verification_objective="Verify second claim.",
            live_search_queries=["second claim news"],
            historical_search_queries=["second claim check"],
            preferred_source_categories=["established_news"],
            required_languages=["en"],
            planning_rationale="Test 2.",
        ),
    ]

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as http_client:
            payload = await retrieve_live_evidence_for_plans(
                plans=plans,
                enable_article_fetching=False,
                http_client=http_client,
            )

        assert enter_count == 1
        assert payload.status == "success"
        assert len(payload.claim_evidences) == 2
        assert payload.total_documents_retrieved == 2
    finally:
        embedding_service.disable_mock_mode()
