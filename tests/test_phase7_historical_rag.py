"""Tests for Phase 7: Historical Evidence Retrieval (Advanced RAG).

Verifies ClaimReview ingestion, duplicate detection before embedding,
FAISS vector storage & retrieval with E5 prefixes, metadata filtering in SQLite,
storage limit enforcement, empty database handling, and offline retrieval capability.
"""

import json
import os
import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from app.config import settings
from app.main import app
from app.schemas.plan_schemas import ClaimVerificationPlan
from app.services.embedding_service import embedding_service
from app.services.historical_ingestion_service import historical_ingestion_service
from app.services.historical_rag_service import historical_rag_service
from app.storage.faiss_store import StorageLimitExceededError, faiss_store
from app.storage.sqlite_store import sqlite_store


@pytest.fixture(autouse=True)
def setup_test_environment(tmp_path, monkeypatch):
    """Use isolated temporary paths for SQLite, FAISS, and filesystem storage."""
    embedding_service.enable_mock_mode()

    test_db = str(tmp_path / "test_historical.db")
    test_faiss = str(tmp_path / "test_faiss.bin")
    test_data_dir = str(tmp_path / "test_data")

    monkeypatch.setattr("app.storage.sqlite_store.settings.historical_db_path", test_db)
    monkeypatch.setattr("app.storage.faiss_store.settings.faiss_index_path", test_faiss)
    monkeypatch.setattr("app.services.historical_ingestion_service.settings.historical_data_dir", test_data_dir)

    # Re-initialize stores with temp paths
    sqlite_store.db_path = test_db
    sqlite_store._ensure_db_dir()
    sqlite_store.init_db()

    faiss_store.index_path = test_faiss
    faiss_store._ensure_index_dir()
    faiss_store.clear_all()

    historical_ingestion_service.data_dir = test_data_dir
    historical_ingestion_service.docs_dir = os.path.join(test_data_dir, "docs")
    historical_ingestion_service.import_dir = os.path.join(test_data_dir, "import")
    historical_ingestion_service._ensure_dirs()

    yield

    sqlite_store.clear_all()
    faiss_store.clear_all()
    embedding_service.disable_mock_mode()


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_empty_database_handling():
    """Verify that querying an empty historical database returns 0 results gracefully without error."""
    plan = ClaimVerificationPlan(
        claim_id="c_empty",
        claim_text="Some historical assertion.",
        verification_objective="Verify claim.",
        historical_search_queries=["historical query"],
        planning_rationale="Test empty state.",
    )

    res = historical_rag_service.search_historical_evidence(plans=[plan])
    assert res.status == "success"
    assert res.total_results == 0
    assert len(res.retrieved_records) == 0
    assert any("empty" in w.lower() for w in res.warnings)


def test_ingest_records_and_deduplication():
    """Verify ingestion of ClaimReview items and strict duplicate detection before embedding."""
    sample_records = [
        {
            "claim_text": "Government announced 5000 rupees monthly pension for all citizens.",
            "claimant": "Social Media Post",
            "claim_date": "2026-01-10",
            "publisher_name": "BOOM Live",
            "publisher_site": "boomlive.in",
            "review_url": "https://boomlive.in/fact-check/pension-5000",
            "review_date": "2026-01-12",
            "textual_rating": "False",
            "language_code": "en",
            "full_text": "A viral claim asserts that the central government has announced a pension scheme. The PIB confirmed no such scheme exists.",
        }
    ]

    # First Ingestion
    res1 = historical_ingestion_service.ingest_records(sample_records)
    assert res1["status"] == "success"
    assert res1["ingested_documents"] == 1
    assert res1["skipped_duplicates"] == 0
    assert res1["chunks_created"] >= 1
    assert faiss_store.total_vectors >= 1

    # Second Ingestion with identical records (Deduplication Check)
    res2 = historical_ingestion_service.ingest_records(sample_records)
    assert res2["status"] == "success"
    assert res2["ingested_documents"] == 0
    assert res2["skipped_duplicates"] == 1
    # Vector count must NOT increase
    assert faiss_store.total_vectors == res1["total_vectors_in_store"]


def test_ingest_from_json_file(tmp_path):
    """Verify ingestion from a local JSON dataset file in import format."""
    dataset_file = tmp_path / "import_claims.json"
    data = [
        {
            "claim_text": "ISRO launched Aditya-L1 spacecraft.",
            "publisher_name": "Factly",
            "review_url": "https://factly.in/aditya-l1-fact-check",
            "textual_rating": "True",
            "language_code": "en",
            "full_text": "Fact-check verifying the launch timeline of the Aditya-L1 solar observatory mission.",
        }
    ]
    with open(dataset_file, "w", encoding="utf-8") as f:
        json.dump(data, f)

    res = historical_ingestion_service.ingest_from_file(str(dataset_file))
    assert res["status"] == "success"
    assert res["ingested_documents"] == 1
    assert faiss_store.total_vectors >= 1


def test_advanced_rag_search_and_attribution():
    """Verify semantic retrieval, metadata alignment, and source attribution."""
    # 1. Ingest historical fact-checks
    records = [
        {
            "claim_text": "WHO declared new global emergency in 2026.",
            "publisher_name": "Alt News",
            "review_url": "https://altnews.in/who-emergency-2026",
            "textual_rating": "Misleading",
            "language_code": "en",
            "full_text": "WHO spokesperson clarified that no new emergency declaration was issued in 2026.",
        },
        {
            "claim_text": "Tamil Nadu farmers receive subsidy grant.",
            "publisher_name": "YouTurn",
            "review_url": "https://youturn.in/tn-farmer-grant",
            "textual_rating": "True",
            "language_code": "ta",
            "full_text": "தமிழக அரசு விவசாயிகளுக்கு புதிய மானியம் வழங்குகிறது என உறுதி செய்யப்பட்டது.",
        },
    ]
    historical_ingestion_service.ingest_records(records)

    # 2. Search using Phase 4 plan
    plan = ClaimVerificationPlan(
        claim_id="claim_who",
        claim_text="WHO declared new global emergency in 2026.",
        verification_objective="Confirm if WHO issued global emergency declaration in 2026.",
        historical_search_queries=["WHO declared emergency 2026 fact check"],
        preferred_source_categories=["fact_checking"],
        required_languages=["en"],
        planning_rationale="Health declaration verification.",
    )

    res = historical_rag_service.search_historical_evidence(plans=[plan], similarity_threshold=0.20)
    assert res.status == "success"
    assert res.total_results >= 1
    doc = res.retrieved_records[0]
    assert doc.publisher == "Alt News"
    assert doc.fact_checker_rating == "Misleading"
    assert "https://altnews.in/who-emergency-2026" in doc.original_url


def test_storage_limit_enforcement(monkeypatch):
    """Verify that exceeding max_storage_vectors stops ingestion and raises error."""
    monkeypatch.setattr("app.storage.faiss_store.settings.max_storage_vectors", 2)

    records = [
        {"claim_text": f"Claim number {i}", "review_url": f"https://example.com/{i}", "full_text": f"Details for claim {i}"}
        for i in range(5)
    ]

    res = historical_ingestion_service.ingest_records(records)
    # Should stop when limit of 2 is reached
    assert faiss_store.total_vectors <= 2
    assert any("storage limit" in w.lower() for w in res["warnings"])


@pytest.mark.anyio
async def test_offline_historical_retrieval_endpoint():
    """Verify that historical search works without internet / when external APIs are unconfigured."""
    # Ingest record into local store
    historical_ingestion_service.ingest_records([
        {
            "claim_text": "NASA discovered water ocean on Europa.",
            "publisher_name": "Science Check",
            "review_url": "https://sciencecheck.org/europa",
            "textual_rating": "Supported",
            "language_code": "en",
            "full_text": "NASA Europa Clipper data confirms evidence of subsurface liquid ocean.",
        }
    ])

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        req = {
            "plans": [
                {
                    "claim_id": "c1",
                    "claim_text": "NASA discovered water ocean on Europa.",
                    "verification_objective": "Verify Europa subsurface ocean discovery.",
                    "historical_search_queries": ["NASA Europa subsurface ocean discovery"],
                    "preferred_source_categories": ["scientific_research"],
                    "required_languages": ["en"],
                    "planning_rationale": "Space science claim.",
                }
            ]
        }
        res = await client.post("/api/v1/evidence/historical/search", json=req)

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["total_results"] >= 1
    assert data["retrieved_records"][0]["publisher"] == "Science Check"


@pytest.mark.anyio
async def test_combined_retrieval_endpoint(monkeypatch):
    """Test unified /api/v1/evidence/retrieve endpoint executing live MCP and historical retrieval."""
    async def mock_search_tavily(query, **kwargs):
        return {"status": "success", "query": query, "results": [], "warnings": []}

    async def mock_search_fact_check(query, **kwargs):
        return {"status": "success", "query": query, "claims": [], "total_claims": 0, "warnings": []}

    monkeypatch.setattr("app.mcp.tools.search_tavily", mock_search_tavily)
    monkeypatch.setattr("app.mcp.tools.search_fact_check", mock_search_fact_check)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        req = {
            "plans": [
                {
                    "claim_id": "c_comb",
                    "claim_text": "Sample combined retrieval test claim.",
                    "verification_objective": "Objective",
                    "live_search_queries": ["live query"],
                    "historical_search_queries": ["historical query"],
                    "required_languages": ["en"],
                    "planning_rationale": "Combined test",
                }
            ],
            "enable_article_fetching": False,
        }
        res = await client.post("/api/v1/evidence/retrieve", json=req)

    assert res.status_code == 200
    data = res.json()
    assert "live_evidence" in data
    assert "historical_evidence" in data
    assert "total_evidence_count" in data

