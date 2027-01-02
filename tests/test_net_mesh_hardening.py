"""Hardening regression tests for awnode: Genesis MCP-host guard, HTTP SSRF/bounds,
git injection, atomic sync state, REA sidecar."""
from __future__ import annotations

import asyncio
import io
import json
import os
import stat
from unittest.mock import patch

import httpx
import pytest
from awnode.tools import _http, http_client
from awnode.tools import git_tools as gt

from awnode import mcp_server as ms
from awnode import rea_sidecar_bridge as rea
from awnode import sync


def test_mcp_detect_mode_ignores_mcp_only_genesis_url(monkeypatch):
    probed: list[str] = []

    async def fake_probe(url: str) -> bool:
        probed.append(url)
        return True

    monkeypatch.setattr(ms, "_probe", fake_probe)
    monkeypatch.setattr(ms, "API_KEY", "")

    for bad_genesis in (
        "https://mcp.aitherium.com",
        "https://gateway.aitherium.com",
        "http://127.0.0.1:8182",
        "http://localhost:8182",
    ):
        probed.clear()
        monkeypatch.setattr(ms, "GENESIS_URL", bad_genesis)
        mode = asyncio.run(ms.detect_mode())
        assert mode is ms.RuntimeMode.STANDALONE
        assert probed == []


def test_tools_http_genesis_helpers_refuse_mcp_gateway(monkeypatch):
    monkeypatch.setattr(_http, "GENESIS_URL", "https://mcp.aitherium.com")
    res_get = asyncio.run(_http.genesis_get("/v1/status"))
    res_post = asyncio.run(_http.genesis_post("/v1/chat", {"message": "hi"}))
    assert "error" in res_get and "MCP-only" in res_get["error"]
    assert "error" in res_post and "MCP-only" in res_post["error"]


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "gopher://127.0.0.1:6379/",
        "http://169.254.169.254/latest/meta-data/",
        "http://169.254.170.2/v2/credentials",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://[fe80::1]/",
        "http://[fd00:ec2::254]/latest/meta-data/",
    ],
)
def test_http_client_blocks_ssrf_metadata_and_bad_schemes(url):
    res = json.loads(asyncio.run(http_client.http_request(url)))
    assert "error" in res


def test_http_client_blocks_redirect_to_metadata_and_truncates_large_body():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/redir":
            return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})
        if request.url.path == "/huge":
            return httpx.Response(
                200, content=b"A" * 300_000, headers={"Content-Type": "text/plain"}
            )
        return httpx.Response(200, json={"ok": True})

    real_client = httpx.AsyncClient

    def _patched_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    with patch("httpx.AsyncClient", side_effect=_patched_client):
        res_redir = json.loads(asyncio.run(http_client.http_request("https://example.invalid/redir")))
        assert "Blocked redirect" in res_redir["error"]

        res_huge = json.loads(asyncio.run(http_client.http_request("https://example.invalid/huge")))
        assert res_huge["status_code"] == 200
        assert res_huge["truncated"] is True
        assert len(res_huge["body"]) == http_client._MAX_RESPONSE_BYTES

    # Non-dict headers JSON rejected cleanly
    res_hdr = json.loads(
        asyncio.run(http_client.http_request("https://example.invalid/", headers="[1,2]"))
    )
    assert "Headers must be a JSON object" in res_hdr["error"]


def test_git_tools_prevent_option_injection(monkeypatch):
    seen_calls: list[tuple[str, ...]] = []

    def fake_run_git(*args, cwd=None):
        seen_calls.append(args)
        return (0, "", "")

    monkeypatch.setattr(gt, "_run_git", fake_run_git)

    # git_add inserts "--" before paths so leading "-" cannot inject flags
    gt.git_add("-f,foo.py")
    assert seen_calls[0] == ("add", "--", "-f", "foo.py")

    # git_branch refuses names starting with "-"
    seen_calls.clear()
    res = json.loads(gt.git_branch("--orphan"))
    assert res["success"] is False
    assert seen_calls == []

    # git_create_branch refuses empty sanitized names
    res_empty = json.loads(gt.git_create_branch("!!!"))
    assert res_empty["success"] is False
    assert seen_calls == []


def test_sync_save_local_state_atomic_and_0600(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "AITHER_HOME", tmp_path)
    monkeypatch.setattr(sync, "SYNC_STATE_FILE", tmp_path / "sync_state.json")

    client = sync.WorkspaceSyncClient()
    client._tenant_scoped_token = "tok_secret_123"
    client.workspace.tenant_id = "t1"
    client._save_local_state()

    saved = tmp_path / "sync_state.json"
    assert saved.is_file()
    if os.name != "nt":
        assert stat.S_IMODE(saved.stat().st_mode) == 0o600
    data = json.loads(saved.read_text(encoding="utf-8"))
    assert data["tenant_scoped_token"] == "tok_secret_123"
    assert not list(tmp_path.glob("*.tmp"))


def test_rea_sidecar_bridge_ignores_non_dict_frames():
    out = io.StringIO()
    stdin = io.StringIO(
        '[1, 2, 3]\n"hello"\nnull\n'
        '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"gdb_console"}}\n'
    )
    rc = rea.serve("https://aitheros-rea:8791/mcp", policy=None, stdin=stdin, stdout=out)
    assert rc == 0
    lines = [json.loads(ln) for ln in out.getvalue().splitlines() if ln.strip()]
    assert len(lines) == 1
    assert lines[0]["id"] == 7
    assert lines[0]["result"]["isError"] is True
