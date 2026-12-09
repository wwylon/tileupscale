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


def _tools():
    return asyncio.run(build_mcp().list_tools())


def test_every_tool_has_a_useful_description_and_hints():
    for t in _tools():
        assert t.description and len(t.description) > 120, t.name
        assert "Returns" in t.description, t.name
        ann = t.annotations
        assert ann is not None and ann.readOnlyHint is not None, t.name
        assert ann.idempotentHint is not None and ann.openWorldHint is not None, t.name


def test_every_parameter_is_described():
    for t in _tools():
        schema = getattr(t, "inputSchema", None) or t.input_schema
        for pname, prop in schema.get("properties", {}).items():
            assert prop.get("description"), f"{t.name}.{pname} has no description"


def test_read_only_tools_do_not_claim_to_write():
    by = {t.name: t for t in _tools()}
    for name in ("inspect_image", "estimate_upscale", "job_status", "list_jobs", "list_models",
                 "system_info", "doctor", "get_help"):
        assert by[name].annotations.readOnlyHint is True, name
    for name in ("start_upscale", "upscale_image", "batch_upscale", "cancel_job"):
        assert by[name].annotations.readOnlyHint is False, name


def test_doctor_and_system_info_are_told_apart():
    by = {t.name: t.description for t in _tools()}
    assert "Prefer doctor" in by["system_info"] and "system_info" in by["doctor"]


def test_tools_point_to_each_other():
    by = {t.name: t.description for t in _tools()}
    assert "start_upscale" in by["upscale_image"] and "job_status" in by["start_upscale"]
    assert "estimate_upscale" in by["inspect_image"] and "cancel_job" in by["start_upscale"]
