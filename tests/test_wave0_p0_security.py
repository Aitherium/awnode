"""Wave 0 P0-06 security regression tests for awnode.

Verifies:
1. Same-host tunneled callers (127.0.0.1 + proxy forwarding headers) cannot bypass
   auth on /proxy/*, /chat, or /mcp/execute.
2. /chat and /mcp/execute enforce Origin and Sec-Fetch-Site cross-site checks.
3. HostGuardMiddleware blocks DNS-rebinding Host headers across all routes while
   permitting loopback hosts and explicitly configured AITHERNODE_ALLOWED_HOSTS.
4. Direct loopback callers and validly authenticated remote callers still work.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import awnode.proxy as proxy_mod
from awnode import server as srv

_PROXY_HEADER_CASES = [
    {"X-Forwarded-For": "203.0.113.42"},
    {"Forwarded": "for=203.0.113.42"},
    {"X-Real-IP": "203.0.113.42"},
    {"CF-Connecting-IP": "203.0.113.42"},
    {"X-Forwarded-Host": "public-node.example.com"},
    {"True-Client-IP": "203.0.113.42"},
]


@pytest.fixture()
def isolated_node(tmp_path: Path, monkeypatch):
    aither_home = tmp_path / ".aither"
    aither_home.mkdir(parents=True, exist_ok=True)
    shared_dir = tmp_path / "AitherShared"
    shared_dir.mkdir(parents=True, exist_ok=True)
    (shared_dir / "note.txt").write_text("hello shared", encoding="utf-8")

    monkeypatch.setenv("AITHER_HOME", str(aither_home))
    monkeypatch.delenv("AITHERNODE_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("AITHERNODE_PUBLIC_HOST", raising=False)
    monkeypatch.setattr(srv, "AITHERNODE_FS_ROOT", shared_dir)
    monkeypatch.setattr(srv, "TRUSTED_PROXIES", set())
    monkeypatch.setattr(srv._state, "mode", "standalone", raising=False)
    monkeypatch.setattr(srv, "_get_memory", lambda: None)
    monkeypatch.setattr(proxy_mod, "PROXY_TOKEN", "")

    def _enroll(token: str | None = "enrolled-secret-token", created_at: float | None = None):
        sync_file = aither_home / "sync_state.json"
        if token is None:
            sync_file.unlink(missing_ok=True)
            return
        data = {"node_id": "wave0-node", "tenant_scoped_token": token}
        if created_at is not None:
            data["tenant_scoped_token_created_at"] = created_at
        sync_file.write_text(json.dumps(data), encoding="utf-8")

    _enroll()
    return _enroll


def _loopback_client() -> TestClient:
    return TestClient(srv.app, client=("127.0.0.1", 54321), base_url="http://127.0.0.1:8090")


# ── 1. /proxy/* tunnel bypass remediation ────────────────────────────────────


@pytest.mark.parametrize("proxy_hdr", _PROXY_HEADER_CASES)
def test_proxy_rejects_same_host_tunneled_caller_without_token(isolated_node, proxy_hdr):
    client = _loopback_client()
    r = client.get("/proxy/notaservice/health", headers=proxy_hdr)
    assert r.status_code == 403


def test_proxy_allows_tunneled_caller_with_valid_proxy_token(isolated_node, monkeypatch):
    monkeypatch.setattr(proxy_mod, "PROXY_TOKEN", "valid-proxy-secret")
    client = _loopback_client()
    r = client.get(
        "/proxy/notaservice/health",
        headers={
            "X-Forwarded-For": "203.0.113.42",
            "X-AitherNode-Proxy-Token": "valid-proxy-secret",
        },
    )
    # 404 proves auth passed and reached service allowlist check
    assert r.status_code == 404


def test_proxy_allows_direct_loopback_and_blocks_cross_site(isolated_node):
    client = _loopback_client()
    # Direct loopback (no proxy headers) passes auth -> 404 unknown service
    assert client.get("/proxy/notaservice/health").status_code == 404
    # Sec-Fetch-Site: cross-site without Origin is rejected
    assert (
        client.get("/proxy/notaservice/health", headers={"Sec-Fetch-Site": "cross-site"}).status_code
        == 403
    )


# ── 2. /chat tunnel bypass & CSRF/Origin remediation ─────────────────────────


@pytest.mark.parametrize("proxy_hdr", _PROXY_HEADER_CASES)
def test_chat_rejects_same_host_tunneled_caller_without_bearer(isolated_node, proxy_hdr):
    client = _loopback_client()
    r = client.post("/chat", json={"message": "hello"}, headers=proxy_hdr)
    assert r.status_code == 401


def test_chat_allows_tunneled_caller_with_valid_bearer(isolated_node):
    client = _loopback_client()
    r = client.post(
        "/chat",
        json={"message": "hello"},
        headers={
            "CF-Connecting-IP": "203.0.113.42",
            "Authorization": "Bearer enrolled-secret-token",
        },
    )
    # Standalone mode has no LLM backend -> 503 proves auth passed
    assert r.status_code == 503


def test_chat_blocks_cross_origin_and_cross_site_even_from_loopback(isolated_node):
    client = _loopback_client()
    r_origin = client.post(
        "/chat",
        json={"message": "hello"},
        headers={"Origin": "https://evil.example"},
    )
    assert r_origin.status_code == 403

    r_site = client.post(
        "/chat",
        json={"message": "hello"},
        headers={"Sec-Fetch-Site": "cross-site"},
    )
    assert r_site.status_code == 403

    # Direct loopback without proxy or cross-site headers works
    r_ok = client.post("/chat", json={"message": "hello"})
    assert r_ok.status_code == 503


# ── 3. /mcp/execute tunnel bypass & expiry remediation ───────────────────────


@pytest.mark.parametrize("proxy_hdr", _PROXY_HEADER_CASES)
@pytest.mark.parametrize("tool", ["read_file", "list_dir", "web_search"])
def test_mcp_execute_rejects_same_host_tunneled_caller_without_bearer(
    isolated_node, proxy_hdr, tool
):
    client = _loopback_client()
    args = {"path": "note.txt"} if tool == "read_file" else {"path": "."} if tool == "list_dir" else {"query": "hi"}
    r = client.post("/mcp/execute", json={"tool": tool, "arguments": args}, headers=proxy_hdr)
    assert r.status_code == 403


def test_mcp_execute_allows_valid_bearer_rejects_expired_and_allows_direct_loopback(isolated_node):
    client = _loopback_client()

    # Valid bearer over same-host tunnel succeeds
    r_ok = client.post(
        "/mcp/execute",
        json={"tool": "read_file", "arguments": {"path": "note.txt"}},
        headers={
            "X-Forwarded-For": "203.0.113.42",
            "Authorization": "Bearer enrolled-secret-token",
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["success"] is True

    # Direct loopback caller succeeds
    r_local = client.post(
        "/mcp/execute",
        json={"tool": "list_dir", "arguments": {"path": "."}},
    )
    assert r_local.status_code == 200
    assert r_local.json()["success"] is True

    # Sec-Fetch-Site: cross-site from loopback is blocked
    r_site = client.post(
        "/mcp/execute",
        json={"tool": "list_dir", "arguments": {"path": "."}},
        headers={"Sec-Fetch-Site": "cross-site"},
    )
    assert r_site.status_code == 403

    # Expired enrolled bearer is rejected
    isolated_node(token="enrolled-secret-token", created_at=time.time() - (91 * 86400))
    r_exp = client.post(
        "/mcp/execute",
        json={"tool": "read_file", "arguments": {"path": "note.txt"}},
        headers={
            "X-Forwarded-For": "203.0.113.42",
            "Authorization": "Bearer enrolled-secret-token",
        },
    )
    assert r_exp.status_code == 403


# ── 4. Host header DNS-rebinding middleware ──────────────────────────────────


@pytest.mark.parametrize(
    "bad_host",
    [
        "attacker.example:8090",
        "attacker.example",
        "127.0.0.1.evil.example:8090",
        "localhost.evil.example",
        "localhost@evil.example:8090",
        "127.0.0.1:notaport",
        "testserver",  # must be rejected for real socket peer 127.0.0.1
    ],
)
def test_dns_rebinding_host_header_blocked_across_routes(isolated_node, bad_host):
    client = _loopback_client()
    headers = {"Host": bad_host, "Sec-Fetch-Site": "same-origin"}
    assert client.get("/health", headers=headers).status_code == 403
    assert client.get("/packs/installed", headers=headers).status_code == 403
    assert client.get("/proxy/notaservice/health", headers=headers).status_code == 403
    assert client.post("/chat", json={"message": "hi"}, headers=headers).status_code == 403
    assert (
        client.post("/mcp/execute", json={"tool": "list_dir", "arguments": {"path": "."}}, headers=headers).status_code
        == 403
    )


@pytest.mark.parametrize("good_host", ["127.0.0.1:8090", "127.0.0.1", "localhost:8090", "localhost", "[::1]:8090"])
def test_loopback_host_headers_allowed(isolated_node, good_host):
    client = _loopback_client()
    r = client.get("/health", headers={"Host": good_host})
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_configured_allowed_hosts_admitted_and_wildcard_ignored(isolated_node, monkeypatch):
    monkeypatch.setenv("AITHERNODE_ALLOWED_HOSTS", "*, tunnel.example.com:443")
    client = _loopback_client()
    assert client.get("/health", headers={"Host": "tunnel.example.com"}).status_code == 200
    assert client.get("/health", headers={"Host": "tunnel.example.com:8090"}).status_code == 200
    assert client.get("/health", headers={"Host": "other.example.com"}).status_code == 403
