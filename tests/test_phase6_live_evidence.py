"""Tests for Phase 6: Live Evidence Retrieval & Temporary RAG Processing.

Verifies end-to-end execution of verification plans through MCP, URL deduplication,
HTML article extraction, multilingual E5 embeddings with query/passage prefixes,
ephemeral FAISS indexing, and source attribution preservation.
"""

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.schemas.evidence_schemas import EvidenceDocument
from app.schemas.plan_schemas import ClaimVerificationPlan
from app.services.content_extractor import clean_html_content, normalize_url
from app.services.embedding_service import embedding_service
from app.services.live_evidence_service import retrieve_live_evidence_for_plans
from app.services.temporary_rag import TemporaryRAGProcessor, split_text_into_chunks


@pytest.fixture(autouse=True)
def enable_mock_embeddings():
    """Ensure fast deterministic mock embeddings for test isolation."""
    embedding_service.enable_mock_mode()
    yield
    embedding_service.disable_mock_mode()


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_url_normalization_and_deduplication():
    """Verify stripping of tracking parameters, anchors, and trailing slashes."""
    url1 = "https://example.com/news/article/?utm_source=twitter&utm_medium=social"
    url2 = "https://example.com/news/article#section-1"
    url3 = "https://EXAMPLE.COM/news/article/"

    assert normalize_url(url1) == "https://example.com/news/article"
    assert normalize_url(url2) == "https://example.com/news/article"
    assert normalize_url(url3) == "https://example.com/news/article"


def test_html_content_cleaning():
    """Verify removal of scripts, styling, navigation, and advertisement boilerplate."""
    dirty_html = """
    <html>
      <head><title>News Title</title><style>.ads { color: red; }</style></head>
      <body>
        <nav><a href="/">Home</a><a href="/about">About</a></nav>
        <header><h1>Site Header</h1></header>
        <article>
          <h1>RBI Announces New Policy</h1>
          <p>The Reserve Bank of India reduced the key repo rate by 25 basis points on Friday.</p>
          <p>The decision was taken by the Monetary Policy Committee unanimously to support growth.</p>
        </article>
        <script>console.log("analytics");</script>
        <footer><p>Copyright 2026. All rights reserved.</p></footer>
      </body>
    </html>
    """
    clean_text = clean_html_content(dirty_html)
    assert "The Reserve Bank of India reduced the key repo rate" in clean_text
    assert "Monetary Policy Committee" in clean_text
    assert "Site Header" not in clean_text
    assert "Copyright 2026" not in clean_text
    assert "console.log" not in clean_text


def test_text_chunking_sentence_boundaries():
    """Verify that chunking divides text into coherent segments respecting sentence ends."""
    text = (
        "The quick brown fox jumps over the lazy dog. "
        "A second sentence follows with details about the wildlife observation in the forest. "
        "The researchers recorded several animal movements over a three-week study period. "
        "All data was verified by the state environmental bureau."
    )
    chunks = split_text_into_chunks(text, target_chunk_size=120, overlap_chars=20)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk) > 30


def test_e5_prefix_enforcement(monkeypatch):
    """Verify that queries use 'query: ' prefix and passages use 'passage: ' prefix."""
    recorded_texts = []

    def mock_encode(texts):
        recorded_texts.extend(texts)
        return embedding_service._generate_mock_embeddings(texts)

    monkeypatch.setattr(embedding_service, "_encode", mock_encode)

    embedding_service.embed_queries(["Did RBI cut interest rate?"])
    embedding_service.embed_passages(["RBI announced a rate cut of 25 bps."])

    assert any(t.startswith("query: Did RBI cut interest rate?") for t in recorded_texts)
    assert any(t.startswith("passage: RBI announced a rate cut of 25 bps.") for t in recorded_texts)


def test_temporary_rag_indexing_and_attribution():
    """Verify ephemeral FAISS indexing and retrieval with preserved source attribution."""
    doc1 = EvidenceDocument(
        evidence_id="ev_1",
        claim_id="c_1",
        original_url="https://rbi.org.in/press/2026-02",
        article_title="Monetary Policy Statement February 2026",
        publisher="Reserve Bank of India",
        publication_date="2026-02-10",
        retrieval_date="2026-02-10T10:00:00Z",
        extracted_text=(
            "The Monetary Policy Committee decided to reduce the policy repo rate under the liquidity "
            "adjustment facility by 25 basis points to 6.25 per cent with immediate effect. "
            "The decision was taken in view of benign inflation projections and growth momentum."
        ),
        evidence_source_type="live_web",
        extraction_status="success",
    )

    doc2 = EvidenceDocument(
        evidence_id="ev_2",
        claim_id="c_1",
        original_url="https://example.com/sports/cricket",
        article_title="National Cricket Team Wins Match",
        publisher="Sports Daily",
        publication_date="2026-02-10",
        retrieval_date="2026-02-10T10:00:00Z",
        extracted_text="The national cricket team secured a thrilling victory in the final over of the series.",
        evidence_source_type="live_web",
        extraction_status="success",
    )

    chunks = TemporaryRAGProcessor.index_and_retrieve(
        documents=[doc1, doc2],
        query="RBI repo rate reduction monetary policy committee",
        claim_id="c_1",
        top_k=2,
        similarity_threshold=0.20,
    )

    assert len(chunks) >= 1
    top_chunk = chunks[0]
    assert top_chunk.evidence_id == "ev_1"
    assert top_chunk.publisher == "Reserve Bank of India"
    assert top_chunk.source_url == "https://rbi.org.in/press/2026-02"
    assert "Monetary Policy Committee" in top_chunk.text


@pytest.mark.anyio
async def test_live_evidence_service_retrieval(monkeypatch):
    """Test full Phase 6 orchestrator executing live Tavily and FactCheck lookups via MCP."""
    monkeypatch.setattr("app.tools.tavily_client.settings.tavily_api_key", "mock_key")
    monkeypatch.setattr("app.tools.google_fact_check_client.settings.google_fact_check_api_key", "mock_key")

    plan = ClaimVerificationPlan(
        claim_id="claim_1",
        claim_text="The Reserve Bank of India reduced the repo rate by 25 basis points in February 2026.",
        verification_objective="Confirm RBI repo rate reduction in February 2026.",
        live_search_queries=["RBI repo rate cut February 2026"],
        historical_search_queries=["RBI repo rate cut claim check"],
        preferred_source_categories=["government_official", "established_news"],
        required_languages=["en"],
        planning_rationale="Economic statement verification.",
    )

    async def mock_handler(request: httpx.Request):
        url_str = str(request.url)
        if "api.tavily.com" in url_str:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "RBI cuts repo rate by 25 bps in Feb 2026 meeting",
                            "url": "https://example.com/rbi-rate-cut",
                            "content": "The Reserve Bank of India announced a 25 basis point reduction in the repo rate.",
                            "published_date": "2026-02-10",
                            "source": "example.com",
                        }
                    ]
                },
            )
        elif "factchecktools.googleapis.com" in url_str:
            return httpx.Response(200, json={"claims": []})
        elif "example.com/rbi-rate-cut" in url_str:
            return httpx.Response(
                200,
                text="<html><body><article><p>The Reserve Bank of India announced a 25 basis point reduction in the repo rate to 6.25% in its February monetary policy review.</p></article></body></html>",
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        payload = await retrieve_live_evidence_for_plans(
            plans=[plan],
            enable_article_fetching=True,
            http_client=client,
        )

    assert payload.status == "success"
    assert payload.total_documents_retrieved >= 1
    assert len(payload.claim_evidences) == 1
    claim_ev = payload.claim_evidences[0]
    assert claim_ev.claim_id == "claim_1"
    assert len(claim_ev.evidence_documents) >= 1
    doc = claim_ev.evidence_documents[0]
    assert doc.original_url == "https://example.com/rbi-rate-cut"
    assert "Reserve Bank of India" in doc.extracted_text


@pytest.mark.anyio
async def test_endpoint_live_evidence_retrieval(monkeypatch):
    """Test POST /api/v1/evidence/live FastAPI endpoint executing genuine MCP client/server calls."""
    async def mock_search_tavily(query, **kwargs):
        return {
            "status": "success",
            "query": query,
            "results": [
                {
                    "title": "News article",
                    "url": "https://test.news/article1",
                    "content": "Sample article content regarding the topic.",
                    "score": 0.9,
                    "published_date": "2026-02-10",
                    "source": "test.news",
                }
            ],
            "warnings": [],
        }

    async def mock_search_fact_check(query, **kwargs):
        return {"status": "success", "query": query, "claims": [], "total_claims": 0, "warnings": []}

    monkeypatch.setattr("app.mcp.tools.search_tavily", mock_search_tavily)
    monkeypatch.setattr("app.mcp.tools.search_fact_check", mock_search_fact_check)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        request_body = {
            "plans": [
                {
                    "claim_id": "c1",
                    "claim_text": "Sample claim statement.",
                    "verification_objective": "Test objective",
                    "live_search_queries": ["query 1"],
                    "historical_search_queries": ["query 2"],
                    "preferred_source_categories": ["established_news"],
                    "required_languages": ["en"],
                    "planning_rationale": "Test rationale",
                }
            ],
            "enable_article_fetching": False,
        }
        res = await client.post("/api/v1/evidence/live", json=request_body)

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["total_documents_retrieved"] >= 1

