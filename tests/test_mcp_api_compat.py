"""`awnode mcp` must import and serve on whichever mcp generation is installed.

2026-10-14: a sibling aw brick pulled mcp 2.2 into the shared env and `awnode mcp`
died at import (`'Server' object has no attribute 'list_tools'`). The live SSE test
proves list+call end to end; these pin the transport-neutral core both API paths wrap.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from types import SimpleNamespace

import pytest

from awnode import mcp_server as ms

_HAS_MCP = importlib.util.find_spec("mcp") is not None
_SKIP_NO_MCP = pytest.mark.skipif(
    not _HAS_MCP,
    reason="optional 'mcp' SDK not installed",
)


@_SKIP_NO_MCP
def test_module_builds_a_server_on_the_installed_mcp():
    assert ms.server is not None
    # 2.x registers on_list_tools via the constructor; 1.x via decorators. Either
    # way a tools/list handler must exist, or the server answers nothing.
    handlers = getattr(ms.server, "request_handlers", None)
    if handlers is not None:  # mcp 1.x
        assert any("ListTools" in getattr(k, "__name__", "") for k in handlers)
    else:  # mcp 2.x
        assert ms.server.get_request_handler("tools/list") is not None
        assert ms.server.get_request_handler("tools/call") is not None


def test_unknown_tool_is_an_error(monkeypatch):
    monkeypatch.setattr(ms, "_TOOL_REGISTRY", {})
    text, is_error = asyncio.run(ms.dispatch_tool("nope", {}))
    assert is_error is True
    assert "Unknown tool" in json.loads(text)["error"]


@_SKIP_NO_MCP
def test_scope_refusal_is_an_error_and_hidden_from_the_list(monkeypatch):
    def _f():
        return "ran"

    monkeypatch.setattr(ms, "_TOOL_REGISTRY", {"plat": {
        "func": _f, "scope": "platform_only", "module": "x",
        "description": "d", "schema": {"type": "object", "properties": {}},
    }})
    monkeypatch.setattr(ms, "_current_mode", ms.RuntimeMode.STANDALONE)
    assert [t.name for t in ms.visible_tools()] == []
    text, is_error = asyncio.run(ms.dispatch_tool("plat", {}))
    assert is_error is True and json.loads(text)["scope"] == "platform_only"


@_SKIP_NO_MCP
def test_allowed_tool_runs(monkeypatch):
    def _f(x: str = "") -> str:
        return f"got {x}"

    # "filesystem" is a free-plan module, so the subscription gate passes.
    monkeypatch.setattr(ms, "_TOOL_REGISTRY", {"echo": {
        "func": _f, "scope": "shell_local", "module": "filesystem",
        "description": "d", "schema": {"type": "object", "properties": {}},
    }})
    monkeypatch.setattr(ms, "_current_mode", ms.RuntimeMode.STANDALONE)
    assert [t.name for t in ms.visible_tools()] == ["echo"]
    text, is_error = asyncio.run(ms.dispatch_tool("echo", {"x": "hi", "junk": 1}))
    assert (text, is_error) == ("got hi", False)


def test_transport_neutral_dispatch_works_without_mcp(monkeypatch):
    """Tool discovery, scope rules, and dispatch work without the mcp SDK."""
    discovered = ms._discover_tools()
    assert "read_file" in discovered
    assert ms._mode_allows_scope(ms.RuntimeMode.STANDALONE, "shell_local") is True
    assert ms._mode_allows_scope(ms.RuntimeMode.STANDALONE, "platform_only") is False

    def _echo(msg: str = "") -> str:
        return f"ok:{msg}"

    monkeypatch.setattr(
        ms,
        "_TOOL_REGISTRY",
        {
            "plat": {
                "func": _echo,
                "scope": "platform_only",
                "module": "x",
                "description": "d",
                "schema": {"type": "object", "properties": {}},
            },
            "echo": {
                "func": _echo,
                "scope": "shell_local",
                "module": "filesystem",
                "description": "d",
                "schema": {"type": "object", "properties": {}},
            },
        },
    )
    monkeypatch.setattr(ms, "_current_mode", ms.RuntimeMode.STANDALONE)

    refused_text, refused_err = asyncio.run(ms.dispatch_tool("plat", {}))
    assert refused_err is True
    assert json.loads(refused_text)["scope"] == "platform_only"

    ok_text, ok_err = asyncio.run(ms.dispatch_tool("echo", {"msg": "hi", "extra": 1}))
    assert (ok_text, ok_err) == ("ok:hi", False)


def test_missing_mcp_entrypoints_raise_actionable_import_error(monkeypatch):
    """Every MCP-SDK entrypoint fails cleanly with an install hint when mcp is absent."""
    assert ms._MCP_AVAILABLE is _HAS_MCP
    assert (ms.server is not None) is _HAS_MCP

    monkeypatch.setattr(ms, "_MCP_AVAILABLE", False)
    monkeypatch.setattr(ms, "server", None)

    pattern = r"pip install.*mcp"
    with pytest.raises(ImportError, match=pattern):
        ms._build_server()
    with pytest.raises(ImportError, match=pattern):
        ms._get_server()
    with pytest.raises(ImportError, match=pattern):
        ms.visible_tools()
    with pytest.raises(ImportError, match=pattern):
        asyncio.run(ms._on_list_tools(None, None))
    with pytest.raises(ImportError, match=pattern):
        asyncio.run(ms._on_call_tool(None, SimpleNamespace(name="x", arguments={})))
    with pytest.raises(ImportError, match=pattern):
        ms.build_sse_app()
    with pytest.raises(ImportError, match=pattern):
        asyncio.run(ms.run_stdio())

    monkeypatch.setattr(sys, "argv", ["awnode-mcp"])
    with pytest.raises(SystemExit) as exc_info:
        ms.main()
    assert exc_info.value.code == 1
