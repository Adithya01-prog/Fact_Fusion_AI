"""Official MCP ClientSession lifecycle and protocol adapter for FactFusion AI.

Steps 4 & 5 of 8: Establishes genuine MCP ClientSession connections using the official
Python MCP SDK (over in-memory SDK streams or Streamable HTTP transport), performs capability
negotiation and tool discovery, and adapts standard MCP CallToolResult objects.
"""

from contextlib import AsyncExitStack
import json
from typing import Any, Dict, List, Optional
import anyio
import httpx
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError
from mcp.shared.memory import create_client_server_memory_streams
from mcp.types import CallToolResult, InitializeResult, TextContent, Tool

from app.mcp.server import mcp_server as default_mcp_server
from app.mcp.tools import bind_provider_http_client


def extract_mcp_tool_payload(result: CallToolResult) -> Dict[str, Any]:
    """Extract structured JSON payload from standard MCP CallToolResult."""
    if isinstance(result.structured_content, dict):
        return result.structured_content

    for block in result.content:
        if isinstance(block, TextContent) and block.text:
            try:
                parsed = json.loads(block.text)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    return {}


def extract_mcp_tool_error(result: CallToolResult) -> str:
    """Extract descriptive error text from standard MCP CallToolResult."""
    parts = [
        block.text.strip()
        for block in result.content
        if isinstance(block, TextContent) and block.text and block.text.strip()
    ]
    return "; ".join(parts) if parts else "MCP tool execution failed."


class FactFusionMCPClient:
    """Manages an initialized official MCP ClientSession over memory streams or Streamable HTTP."""

    def __init__(
        self,
        mcp_server_url: Optional[str] = None,
        server: Optional[MCPServer] = None,
        provider_http_client: Optional[httpx.AsyncClient] = None,
        transport_http_client: Optional[Any] = None,
    ) -> None:
        self.mcp_server_url = mcp_server_url
        self.server = server or default_mcp_server
        self.provider_http_client = provider_http_client
        self.transport_http_client = transport_http_client
        self._exit_stack: Optional[AsyncExitStack] = None
        self.session: Optional[ClientSession] = None
        self.initialize_result: Optional[InitializeResult] = None
        self.discovered_tools: Dict[str, Tool] = {}

    async def __aenter__(self) -> "FactFusionMCPClient":
        stack = AsyncExitStack()
        self._exit_stack = stack
        try:
            if self.provider_http_client is not None:
                stack.enter_context(bind_provider_http_client(self.provider_http_client))

            if self.mcp_server_url:
                read_stream, write_stream = await stack.enter_async_context(
                    streamable_http_client(
                        self.mcp_server_url,
                        http_client=self.transport_http_client,
                    )
                )
            else:
                client_streams, server_streams = await stack.enter_async_context(
                    create_client_server_memory_streams()
                )
                read_stream, write_stream = client_streams
                s_read, s_write = server_streams
                tg = await stack.enter_async_context(anyio.create_task_group())
                stack.callback(tg.cancel_scope.cancel)
                ll_server = self.server._lowlevel_server
                tg.start_soon(
                    ll_server.run,
                    s_read,
                    s_write,
                    ll_server.create_initialization_options(),
                )

            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            self.session = session
            self.initialize_result = await session.initialize()
            tools_res = await session.list_tools()
            self.discovered_tools = {tool.name: tool for tool in tools_res.tools}
            return self
        except BaseException:
            await stack.aclose()
            self._exit_stack = None
            self.session = None
            raise

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._exit_stack is not None:
            try:
                await self._exit_stack.aclose()
            finally:
                self._exit_stack = None
                self.session = None

    async def list_tools(self) -> List[Tool]:
        """Query the MCP server via tools/list and refresh cached tool definitions."""
        if self.session is None:
            raise RuntimeError("MCP client session is not initialized.")
        tools_res = await self.session.list_tools()
        self.discovered_tools = {tool.name: tool for tool in tools_res.tools}
        return list(tools_res.tools)

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> CallToolResult:
        """Invoke a tool via the MCP protocol tools/call and fail safely on protocol errors."""
        if self.session is None:
            return CallToolResult(
                content=[TextContent(type="text", text="MCP client session is not initialized.")],
                is_error=True,
            )

        try:
            return await self.session.call_tool(tool_name, arguments)
        except MCPError as exc:
            return CallToolResult(
                content=[TextContent(type="text", text=f"MCP protocol error: {exc.error.message}")],
                is_error=True,
            )
        except Exception as exc:
            return CallToolResult(
                content=[
                    TextContent(
                        type="text",
                        text=f"MCP communication failed calling '{tool_name}': {type(exc).__name__}",
                    )
                ],
                is_error=True,
            )
