"""Central configuration management for FactFusion AI.

Loads settings from environment variables and local .env file using Pydantic Settings.
Guarantees API credentials are never exposed in string representations or logs.
"""

from functools import lru_cache
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration with strict environment variable loading."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Core Application Settings
    app_name: str = Field(default="FactFusion AI", description="Application name")
    app_env: str = Field(default="development", description="Environment mode")
    app_port: int = Field(default=8000, description="Local HTTP server port")
    log_level: str = Field(default="INFO", description="Logging verbosity")

    # API Credentials (never exposed in responses or logs)
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    tavily_api_key: str = Field(default="", description="Tavily Live Search API key")
    google_fact_check_api_key: str = Field(
        default="", description="Google Fact Check Claim Search API key"
    )

    # Verification & Workflow Controls (Approved: max 1 retry, 2 rounds)
    max_agent_retries: int = Field(
        default=1,
        description="Maximum agent query refinement retries for insufficient evidence",
    )

    # Local Storage & Vector Controls (Approved: configurable upper bound)
    max_storage_vectors: int = Field(
        default=10000,
        description="Configurable threshold for local FAISS vector storage monitoring",
    )
    historical_data_dir: str = Field(
        default="data/historical",
        description="Local filesystem directory for historical documents and indexes",
    )
    historical_db_path: str = Field(
        default="data/historical/historical_evidence.db",
        description="SQLite database path for historical document and chunk metadata",
    )
    faiss_index_path: str = Field(
        default="data/historical/faiss_index.bin",
        description="Local path for the persistent historical FAISS vector index",
    )
    embedding_model_name: str = Field(
        default="intfloat/multilingual-e5-small",
        description="Approved local embedding model identifier",
    )

    # Live Article Extraction Security & Resource Controls (Phase 6)
    article_fetch_timeout_seconds: float = Field(
        default=5.0,
        description="Total wall-clock timeout in seconds across redirects when fetching an article",
    )
    article_max_response_bytes: int = Field(
        default=2 * 1024 * 1024,
        description="Maximum raw and decompressed article response size in bytes (default 2 MB)",
    )
    article_max_redirects: int = Field(
        default=5,
        description="Maximum number of validated HTTP redirects allowed per article fetch",
    )

    # Windows OCR Path & Quality Controls (Phase 2)
    tesseract_cmd_path: str = Field(
        default=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        description="Local path to Tesseract OCR executable on Windows",
    )
    ocr_confidence_threshold: float = Field(
        default=50.0,
        description="Minimum word-level OCR confidence score (0-100) before considering output inadequate",
    )

    # Image Upload Validation Controls (Phase 2)
    max_image_size_bytes: int = Field(
        default=10 * 1024 * 1024,
        description="Maximum allowed image upload size in bytes (default 10 MB)",
    )
    max_image_dimension: int = Field(
        default=4096,
        description="Maximum allowed image width or height in pixels",
    )
    gemini_vision_model: str = Field(
        default="gemini-3.1-flash-lite",
        description="Configurable Gemini model identifier for Vision fallback",
    )
    gemini_claim_model: str = Field(
        default="gemini-3.1-flash-lite",
        description="Configurable Gemini model identifier for Claim Extraction (Phase 3) and Verification Planning (Phase 4)",
    )

    @property
    def is_gemini_configured(self) -> bool:
        """Check if Gemini API key is configured without exposing the key value."""
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    @property
    def is_tavily_configured(self) -> bool:
        """Check if Tavily API key is configured without exposing the key value."""
        return bool(self.tavily_api_key and self.tavily_api_key.strip())

    @property
    def is_google_fact_check_configured(self) -> bool:
        """Check if Google Fact Check API key is configured without exposing the key value."""
        return bool(
            self.google_fact_check_api_key and self.google_fact_check_api_key.strip()
        )

    def get_safe_summary(self) -> dict:
        """Return a dictionary of configuration status without revealing secrets."""
        return {
            "app_name": self.app_name,
            "app_env": self.app_env,
            "app_port": self.app_port,
            "log_level": self.log_level,
            "max_agent_retries": self.max_agent_retries,
            "max_storage_vectors": self.max_storage_vectors,
            "ocr_settings": {
                "confidence_threshold": self.ocr_confidence_threshold,
                "tesseract_path": self.tesseract_cmd_path,
                "gemini_vision_model": self.gemini_vision_model,
            },
            "claim_settings": {
                "gemini_claim_model": self.gemini_claim_model,
            },
            "rag_settings": {
                "max_storage_vectors": self.max_storage_vectors,
                "embedding_model": self.embedding_model_name,
                "historical_data_dir": self.historical_data_dir,
            },
            "article_fetch_settings": {
                "timeout_seconds": self.article_fetch_timeout_seconds,
                "max_response_bytes": self.article_max_response_bytes,
                "max_redirects": self.article_max_redirects,
            },
            "image_limits": {
                "max_size_bytes": self.max_image_size_bytes,
                "max_dimension_px": self.max_image_dimension,
            },
            "credentials_status": {
                "gemini_api_key_configured": self.is_gemini_configured,
                "tavily_api_key_configured": self.is_tavily_configured,
                "google_fact_check_key_configured": self.is_google_fact_check_configured,
            },
        }


@lru_cache()
def get_settings() -> Settings:
    """Return a cached singleton instance of application settings."""
    return Settings()


settings = get_settings()

