"""FactFusion AI - Main Application Entry Point.

FastAPI application establishing server lifecycle, API routes, health-check verification,
and the official Streamable HTTP MCP transport endpoint (/mcp).
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.mcp.server import create_mcp_http_app, create_mcp_server, mcp_server as default_mcp_server
from app.routes.claim_routes import router as claim_router
from app.routes.evidence_routes import router as evidence_router
from app.routes.input_routes import router as input_router
from app.routes.plan_routes import router as plan_router


def create_app(use_default_mcp_server: bool = False) -> FastAPI:
    """Construct the FactFusion AI FastAPI application with mounted /mcp Streamable HTTP transport."""
    active_mcp_server = default_mcp_server if use_default_mcp_server else create_mcp_server()
    mcp_http_app = create_mcp_http_app(active_mcp_server)

    @asynccontextmanager
    async def lifespan(_fastapi_app: FastAPI):
        async with active_mcp_server.session_manager.run():
            yield

    application = FastAPI(
        title=settings.app_name,
        description="An Evidence-Based Multimodal Framework for Fake News Detection and Verification",
        version="0.1.0",
        lifespan=lifespan,
    )

    application.state.mcp_server = active_mcp_server

    # Configure CORS for local development
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:8000", "http://localhost:8000", "http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register API routes
    application.include_router(input_router)
    application.include_router(claim_router)
    application.include_router(plan_router)
    application.include_router(evidence_router)

    @application.get(
        "/health",
        tags=["System"],
        summary="Health Check & Configuration Status",
        status_code=status.HTTP_200_OK,
    )
    async def health_check() -> dict:
        """Check backend readiness and configuration status without exposing credentials."""
        safe_config = settings.get_safe_summary()
        return {
            "status": "healthy",
            "app_name": settings.app_name,
            "version": "0.1.0",
            "environment": settings.app_env,
            "configuration": safe_config,
        }

    # Mount official MCP Streamable HTTP endpoint at /mcp
    application.mount("/", mcp_http_app)

    return application


app = create_app(use_default_mcp_server=True)
