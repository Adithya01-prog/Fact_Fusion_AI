"""Official MCP Server and Streamable HTTP transport configuration for FactFusion AI.

Step 4 of 8: Creates and configures the official mcp.server.mcpserver.MCPServer instance
with standard initialization, capability negotiation, tool discovery, and Streamable HTTP ASGI mounting.
"""

from mcp.server.mcpserver import MCPServer
from starlette.applications import Starlette

from app.mcp.tools import register_mcp_tools

MCP_ENDPOINT_PATH = "/mcp"


def create_mcp_server() -> MCPServer:
    """Create a configured official MCPServer exposing FactFusion AI evidence tools."""
    server = MCPServer(
        name="FactFusion AI MCP Server",
        version="0.1.0",
        instructions=(
            "Official Model Context Protocol (MCP) server for FactFusion AI live evidence retrieval. "
            "Provides tavily_search and google_fact_check_search tools."
        ),
    )
    register_mcp_tools(server)
    return server


def create_mcp_http_app(server: MCPServer, streamable_http_path: str = MCP_ENDPOINT_PATH) -> Starlette:
    """Build the official Streamable HTTP ASGI Starlette app for mounting into FastAPI."""
    return server.streamable_http_app(
        streamable_http_path=streamable_http_path,
        json_response=False,
        stateless_http=False,
        host="127.0.0.1",
    )


# Default MCP server instance used by the FastAPI application and in-process MCP client sessions
mcp_server = create_mcp_server()
