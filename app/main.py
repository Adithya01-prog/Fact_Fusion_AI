"""FactFusion AI - Main Application Entry Point.

Minimal FastAPI application establishing server lifecycle and health-check verification.
"""

from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.routes.input_routes import router as input_router

app = FastAPI(
    title=settings.app_name,
    description="An Evidence-Based Multimodal Framework for Fake News Detection and Verification",
    version="0.1.0",
)

# Configure CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(input_router)


@app.get(
    "/health",
    tags=["System"],
    summary="Health Check & Configuration Status",
    status_code=status.HTTP_200_OK,
)
async def health_check() -> dict:
    """Check backend readiness and configuration status.
    
    Returns the operating status and verification of environment configurations
    without exposing sensitive credentials.
    """
    safe_config = settings.get_safe_summary()
    return {
        "status": "healthy",
        "app_name": settings.app_name,
        "version": "0.1.0",
        "environment": settings.app_env,
        "configuration": safe_config,
    }

