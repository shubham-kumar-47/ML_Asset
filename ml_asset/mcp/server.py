"""MCP Server implementation for ML Asset Accelerator.

Supports multiple transports:
- stdio: For Claude Desktop, Claude Code, Cortex Code integration
- HTTP/SSE: For LM Studio, web-based clients, and other platforms

Usage:
    # stdio mode (default for Claude/Cortex):
    ml-asset-mcp
    
    # HTTP mode (for web clients, LM Studio):
    ml-asset-mcp --transport http --port 8080
"""
from __future__ import annotations
import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import (
        Tool, TextContent, Resource, ResourceTemplate,
        GetPromptResult, PromptMessage, PromptArgument
    )
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    logger.warning("MCP package not installed. Install with: pip install ml-asset-accelerator[mcp]")


def create_server() -> "Server":
    """Create and configure the MCP server instance."""
    if not MCP_AVAILABLE:
        raise ImportError("MCP package required. Install with: pip install ml-asset-accelerator[mcp]")
    
    server = Server("ml-asset-accelerator")
    
    from ml_asset.mcp.tools import register_tools
    from ml_asset.mcp.resources import register_resources
    from ml_asset.mcp.prompts import register_prompts
    
    register_tools(server)
    register_resources(server)
    register_prompts(server)
    
    return server


def main():
    """Entry point for the MCP server."""
    parser = argparse.ArgumentParser(description="ML Asset Accelerator MCP Server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio",
                       help="Transport protocol (default: stdio)")
    parser.add_argument("--host", default="0.0.0.0", help="HTTP host (for http transport)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port (for http transport)")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    args = parser.parse_args()
    
    logging.basicConfig(level=getattr(logging, args.log_level.upper()))
    
    if not MCP_AVAILABLE:
        print("ERROR: MCP package not installed. Install with: pip install ml-asset-accelerator[mcp]", file=sys.stderr)
        sys.exit(1)
    
    server = create_server()
    
    if args.transport == "stdio":
        logger.info("Starting MCP server in stdio mode...")
        asyncio.run(run_stdio(server))
    elif args.transport == "http":
        logger.info(f"Starting MCP server in HTTP mode on {args.host}:{args.port}...")
        asyncio.run(run_http(server, args.host, args.port))


async def run_stdio(server: "Server"):
    """Run server with stdio transport (for Claude Desktop, Cortex Code)."""
    from mcp.server.stdio import stdio_server
    
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


async def run_http(server: "Server", host: str, port: int):
    """Run server with HTTP/SSE transport (for LM Studio, web clients)."""
    from mcp.server.sse import SseServerTransport
    from starlette.applications import Starlette
    from starlette.routing import Route, Mount
    from starlette.responses import JSONResponse
    import uvicorn
    
    sse = SseServerTransport("/messages/")
    
    async def handle_sse(request):
        async with sse.connect_sse(request.scope, request.receive, request._send) as streams:
            await server.run(streams[0], streams[1], server.create_initialization_options())
    
    async def handle_messages(request):
        await sse.handle_post_message(request.scope, request.receive, request._send)
    
    async def health(request):
        return JSONResponse({"status": "healthy", "server": "ml-asset-accelerator"})
    
    app = Starlette(
        routes=[
            Route("/health", health),
            Route("/sse", handle_sse),
            Mount("/messages/", routes=[Route("/", handle_messages, methods=["POST"])]),
        ]
    )
    
    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    server_instance = uvicorn.Server(config)
    await server_instance.serve()


if __name__ == "__main__":
    main()
