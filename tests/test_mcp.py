from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("mcp")
# Import for real: a mcp release without FastMCP must fail here, not skip silently.
try:
    from mcp.server import MCPServer  # noqa: E402, F401  (mcp 2.x)
except ImportError:
    from mcp.server.fastmcp import FastMCP  # noqa: E402, F401  (mcp 1.x)

from tileupscale.mcp_server import build_mcp, mcp_tool_catalog  # noqa: E402


def test_mcp_tool_catalog():
    cat = mcp_tool_catalog()
    assert "upscale_image" in cat["tools"]
    assert cat["transport_stdio"] == "tileupscale mcp"


def test_mcp_lists_tools():
    mcp = build_mcp()
    tools = asyncio.run(mcp.list_tools())
    names = {t.name for t in tools}
    assert "get_help" in names
    assert "list_models" in names
    assert "compare_models" in names
    for new in ("inspect_image", "start_upscale", "job_status", "list_jobs", "cancel_job", "doctor"):
        assert new in names
    assert names == set(mcp_tool_catalog()["tools"])


def test_mcp_get_help_tool():
    mcp = build_mcp()
    tools = asyncio.run(mcp.list_tools())
    help_tool = next(t for t in tools if t.name == "get_help")
    assert help_tool.description
    schema = getattr(help_tool, "inputSchema", None) or help_tool.input_schema  # 1.x / 2.x names
    assert "topic" in schema.get("properties", {})
