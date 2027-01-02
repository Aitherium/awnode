"""Regression tests for Second Wave audit findings in awnode 0.3.8:

1. A10: Default port is 8088 (no clash with `adk bonsai-local` on :8090), and
   awnode auto-discovers a live local Bonsai server on 127.0.0.1:8090 before :8092.
2. B6: `POST /v1/chat/completions` with model="bonsai-local" or "bonsai2-4b" honors
   `--llamacpp-url` (returns 200 OK instead of 503 when :8092 is down).
3. Security: `PUT /config` requires a valid bearer token (local ~/.aither/node_token,
   enrolled token, or AWNODE_API_KEY) — unauthenticated loopback/remote writes get 401.
4. A11: `awnode mcp-config --format hermes` and `awnode sandbox --help` succeed cleanly.
"""
from __future__ import annotations

import importlib
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yaml
from fastapi.testclient import TestClient


def _start_fake_bonsai(model_id: str = "bonsai-local"):
    captured: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({
                    "object": "list",
                    "data": [{"id": model_id, "object": "model", "owned_by": "llamacpp"}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path == "/v1/chat/completions":
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                captured.append(req)
                body = json.dumps({
                    "id": "chatcmpl-bonsai-ok",
                    "object": "chat.completion",
                    "model": req.get("model") or model_id,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": f"pong:{req.get('model')}"},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}", captured


def test_default_port_is_8088_no_bonsai_local_clash(monkeypatch):
    """A10: awnode defaults to 8088 (matching docs), never colliding with bonsai-local (:8090)."""
    monkeypatch.delenv("AITHERNODE_PORT", raising=False)
    import awnode.server as srv

    importlib.reload(srv)
    assert srv.NODE_PORT == 8088
    assert srv.BONSAI_LOCAL_URL == "http://127.0.0.1:8090"


def test_bonsai_model_honors_llamacpp_url_instead_of_503(monkeypatch, tmp_path):
    """B6: POST /v1/chat/completions for bonsai-local / bonsai2-4b routes to --llamacpp-url."""
    fake_srv, fake_url, captured = _start_fake_bonsai("bonsai-local")
    try:
        monkeypatch.setenv("AITHER_HOME", str(tmp_path))
        monkeypatch.setenv("AITHERNODE_MODE", "local")
        monkeypatch.setenv("LLAMACPP_URL", fake_url)
        monkeypatch.setenv("AITHER_BONSAI_URL", "http://127.0.0.1:1")  # :8092 dead
        monkeypatch.setenv("AITHER_AWZEAL_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_VLLM_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHERNODE_LMSTUDIO_URL", "http://127.0.0.1:1")
        monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_URL", raising=False)

        import awnode.server as srv
        importlib.reload(srv)

        with TestClient(srv.app) as client:
            for model_name in ("bonsai-local", "bonsai2-4b"):
                r = client.post(
                    "/v1/chat/completions",
                    json={"model": model_name, "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r.status_code == 200, (model_name, r.status_code, r.text)
                assert r.json()["choices"][0]["message"]["content"] == f"pong:{model_name}"
        assert len(captured) == 2
    finally:
        fake_srv.shutdown()
        fake_srv.server_close()


@pytest.mark.asyncio
async def test_bonsai_auto_probes_8090_before_8092(monkeypatch, tmp_path):
    """A10: Without AITHER_BONSAI_URL, BackendState.refresh probes 127.0.0.1:8090 first."""
    fake_srv, fake_url, _ = _start_fake_bonsai("bonsai-local")
    try:
        monkeypatch.setenv("AITHER_HOME", str(tmp_path))
        monkeypatch.delenv("AITHER_BONSAI_URL", raising=False)
        monkeypatch.delenv("LLAMACPP_URL", raising=False)
        monkeypatch.setenv("AITHER_AWZEAL_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_VLLM_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHERNODE_LMSTUDIO_URL", "http://127.0.0.1:1")
        monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_URL", raising=False)

        import awnode.server as srv
        importlib.reload(srv)
        monkeypatch.setattr(srv, "BONSAI_LOCAL_URL", fake_url)
        monkeypatch.setattr(srv, "LLAMACPP_URL", "http://127.0.0.1:1")

        await srv._state.refresh()
        assert srv._state.bonsai is True
        assert srv._active_bonsai_url() == fake_url
        assert srv._openai_backend_for("bonsai-local") == fake_url
    finally:
        fake_srv.shutdown()
        fake_srv.server_close()


def test_put_config_rejects_unauthenticated_mutation(monkeypatch, tmp_path):
    """Security: PUT /config must reject unauthenticated callers (401), even on loopback."""
    monkeypatch.setenv("AITHER_HOME", str(tmp_path))
    monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_URL", raising=False)
    monkeypatch.delenv("AWNODE_API_KEY", raising=False)
    monkeypatch.delenv("AITHER_MCP_KEY", raising=False)

    import awnode.sync as sync_mod
    importlib.reload(sync_mod)
    import awnode.server as srv
    importlib.reload(srv)

    async def _no(*_a, **_kw):
        return False

    monkeypatch.setattr(srv, "_probe", _no)
    monkeypatch.setattr(srv, "_probe_openai", _no)

    with TestClient(srv.app, client=("127.0.0.1", 51234)) as client:
        # Unauthenticated loopback write -> 401
        r_unauth = client.put("/config", json={"inference_contribution": True})
        assert r_unauth.status_code == 401, r_unauth.text

        # Wrong token -> 401
        r_bad = client.put(
            "/config",
            headers={"Authorization": "Bearer wrong-token"},
            json={"inference_contribution": True},
        )
        assert r_bad.status_code == 401, r_bad.text

        # Valid local ~/.aither/node_token -> 200
        tok = srv._get_or_create_node_token()
        assert tok
        r_ok = client.put(
            "/config",
            headers={"Authorization": f"Bearer {tok}"},
            json={"inference_contribution": True},
        )
        assert r_ok.status_code == 200, r_ok.text
        assert r_ok.json()["status"] == "updated"


def test_cli_mcp_config_hermes_and_sandbox_help():
    """A11: `awnode mcp-config --format hermes` and `awnode sandbox --help` exit 0."""
    r_hermes = subprocess.run(
        [sys.executable, "-m", "awnode", "mcp-config", "--format", "hermes"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert r_hermes.returncode == 0, r_hermes.stderr
    # YAML block precedes the trailing instruction line
    yaml_part = r_hermes.stdout.split("\n\nAdd the block")[0]
    parsed = yaml.safe_load(yaml_part)
    assert "mcp_servers" in parsed and "awnode" in parsed["mcp_servers"]

    r_sandbox = subprocess.run(
        [sys.executable, "-m", "awnode", "sandbox", "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert r_sandbox.returncode == 0, r_sandbox.stderr
    assert "sandbox" in r_sandbox.stdout.lower()


def test_n23_config_rejects_foreign_host_header_dns_rebinding(monkeypatch, tmp_path):
    """N23: Foreign Host header on GET/PUT /config is rejected with HTTP 403."""
    monkeypatch.setenv("AITHER_HOME", str(tmp_path))
    monkeypatch.delenv("AITHERNODE_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_URL", raising=False)

    import awnode.sync as sync_mod
    importlib.reload(sync_mod)
    import awnode.server as srv
    importlib.reload(srv)

    async def _no(*_a, **_kw):
        return False

    monkeypatch.setattr(srv, "_probe", _no)
    monkeypatch.setattr(srv, "_probe_openai", _no)

    with TestClient(srv.app, client=("127.0.0.1", 51235)) as client:
        # Foreign Host on GET /config -> 403 DNS-rebinding rejection
        r_evil_get = client.get("/config", headers={"Host": "evil.example:8088"})
        assert r_evil_get.status_code == 403, r_evil_get.text

        # Foreign Host on PUT /config -> 403 even with a valid bearer token
        tok = srv._get_or_create_node_token()
        r_evil_put = client.put(
            "/config",
            headers={"Host": "evil.example", "Authorization": f"Bearer {tok}"},
            json={"inference_contribution": True},
        )
        assert r_evil_put.status_code == 403, r_evil_put.text

        # Loopback Host on GET /config -> 200
        r_local_get = client.get("/config", headers={"Host": "127.0.0.1:8088"})
        assert r_local_get.status_code == 200, r_local_get.text

        # Loopback Host + bearer on PUT /config -> 200
        r_local_put = client.put(
            "/config",
            headers={"Host": "localhost:8088", "Authorization": f"Bearer {tok}"},
            json={"inference_contribution": True},
        )
        assert r_local_put.status_code == 200, r_local_put.text


def test_llamacpp_discovery_urls_include_8209_and_8111_and_version_bumped():
    """awnode 0.3.10 includes :8209 (quickstart-local) and :8111 (awzeal-core CPU) in discovery."""
    import awnode
    from awnode import cli, server, sync

    assert awnode.__version__ == "0.3.10"
    for mod in (server, cli, sync):
        urls = mod.LLAMACPP_DISCOVERY_URLS
        assert "http://127.0.0.1:8209" in urls, f"{mod.__name__} missing :8209"
        assert "http://127.0.0.1:8111" in urls, f"{mod.__name__} missing :8111"
        assert "http://localhost:8200" in urls, f"{mod.__name__} missing :8200"
        assert "http://127.0.0.1:8090" in urls, f"{mod.__name__} missing :8090"
        assert "http://127.0.0.1:8080" in urls, f"{mod.__name__} missing :8080"


@pytest.mark.asyncio
async def test_auto_discovers_8209_quickstart_local_without_llamacpp_url(monkeypatch, tmp_path):
    """Without LLAMACPP_URL, awnode auto-discovers quickstart-local (:8209)."""
    fake_srv, fake_url, captured = _start_fake_bonsai("aither-orchestrator")
    try:
        monkeypatch.setenv("AITHER_HOME", str(tmp_path))
        monkeypatch.setenv("AITHERNODE_MODE", "local")
        monkeypatch.delenv("LLAMACPP_URL", raising=False)
        monkeypatch.setenv("AITHER_BONSAI_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_AWZEAL_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_VLLM_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHERNODE_LMSTUDIO_URL", "http://127.0.0.1:1")
        monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_URL", raising=False)

        from awnode import cli
        from awnode import server as srv
        from awnode import sync as sync_mod

        importlib.reload(srv)
        # Substitute the :8209 slot with our live fake orchestrator server.
        patched_candidates = tuple(
            fake_url if u == "http://127.0.0.1:8209" else "http://127.0.0.1:1"
            for u in srv.LLAMACPP_DISCOVERY_URLS
        )
        monkeypatch.setattr(srv, "LLAMACPP_DISCOVERY_URLS", patched_candidates)
        monkeypatch.setattr(sync_mod, "LLAMACPP_DISCOVERY_URLS", patched_candidates)
        monkeypatch.setattr(cli, "LLAMACPP_DISCOVERY_URLS", patched_candidates)

        await srv._state.refresh()
        assert srv._state.llamacpp is True
        assert srv._state.mode == "llamacpp"
        assert srv._active_llamacpp_url() == fake_url
        assert srv._openai_backend_for("aither-orchestrator") == fake_url

        with TestClient(srv.app) as client:
            mresp = client.get("/v1/models")
            assert mresp.status_code == 200
            mids = [m["id"] for m in mresp.json()["data"]]
            assert "aither-orchestrator" in mids

            cresp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "aither-orchestrator",
                    "messages": [{"role": "user", "content": "ping"}],
                },
            )
            assert cresp.status_code == 200, cresp.text
            assert cresp.json()["choices"][0]["message"]["content"] == "pong:aither-orchestrator"

        assert len(captured) == 1

        # sync.EndpointInfo.detect_backends() also discovers :8209
        ep = sync_mod.EndpointInfo()
        await ep.detect_backends()
        assert ep.llamacpp_available is True
        assert ep.inference_ready is True
        assert "aither-orchestrator" in ep.available_models

        # cli._doctor() discovers :8209 as ok
        monkeypatch.setenv("AITHER_CLOUD_URL", "http://127.0.0.1:1")
        rc = await cli._doctor(emit_json=True, timeout=1.0)
        assert rc in (0, 1)
    finally:
        fake_srv.shutdown()
        fake_srv.server_close()


@pytest.mark.asyncio
async def test_auto_discovers_8111_awzeal_core_cpu_without_llamacpp_url(monkeypatch, tmp_path):
    """Without LLAMACPP_URL, awnode auto-discovers awzeal-core CPU (:8111)."""
    fake_srv, fake_url, captured = _start_fake_bonsai("aithercore-8b-mixed")
    try:
        monkeypatch.setenv("AITHER_HOME", str(tmp_path))
        monkeypatch.setenv("AITHERNODE_MODE", "local")
        monkeypatch.delenv("LLAMACPP_URL", raising=False)
        monkeypatch.setenv("AITHER_BONSAI_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_AWZEAL_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_VLLM_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHERNODE_LMSTUDIO_URL", "http://127.0.0.1:1")
        monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_URL", raising=False)

        import awnode.server as srv
        import awnode.sync as sync_mod

        importlib.reload(srv)
        # :8209 dead, :8111 live -> must discover :8111
        patched_candidates = tuple(
            fake_url if u == "http://127.0.0.1:8111" else "http://127.0.0.1:1"
            for u in srv.LLAMACPP_DISCOVERY_URLS
        )
        monkeypatch.setattr(srv, "LLAMACPP_DISCOVERY_URLS", patched_candidates)
        monkeypatch.setattr(sync_mod, "LLAMACPP_DISCOVERY_URLS", patched_candidates)

        await srv._state.refresh()
        assert srv._state.llamacpp is True
        assert srv._state.mode == "llamacpp"
        assert srv._active_llamacpp_url() == fake_url

        with TestClient(srv.app) as client:
            cresp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "aithercore-8b-mixed",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert cresp.status_code == 200, cresp.text
            assert cresp.json()["choices"][0]["message"]["content"] == "pong:aithercore-8b-mixed"

        assert len(captured) == 1

        ep = sync_mod.EndpointInfo()
        await ep.detect_backends()
        assert ep.llamacpp_available is True
        assert "aithercore-8b-mixed" in ep.available_models
    finally:
        fake_srv.shutdown()
        fake_srv.server_close()


@pytest.mark.asyncio
async def test_explicit_llamacpp_url_takes_precedence_over_autodiscovery(monkeypatch, tmp_path):
    """Explicit --llamacpp-url / LLAMACPP_URL takes precedence over :8209/:8111 discovery."""
    auto_srv, auto_url, auto_captured = _start_fake_bonsai("aither-orchestrator")
    explicit_srv, explicit_url, explicit_captured = _start_fake_bonsai("custom-explicit-model")
    try:
        monkeypatch.setenv("AITHER_HOME", str(tmp_path))
        monkeypatch.setenv("AITHERNODE_MODE", "local")
        monkeypatch.setenv("LLAMACPP_URL", explicit_url)
        monkeypatch.setenv("AITHER_BONSAI_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_AWZEAL_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_VLLM_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHERNODE_LMSTUDIO_URL", "http://127.0.0.1:1")
        monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_URL", raising=False)

        import awnode.server as srv
        import awnode.sync as sync_mod

        importlib.reload(srv)
        # Even when :8209 auto-discovery candidate is live, explicit LLAMACPP_URL must win.
        patched_candidates = tuple(
            auto_url if u == "http://127.0.0.1:8209" else "http://127.0.0.1:1"
            for u in srv.LLAMACPP_DISCOVERY_URLS
        )
        monkeypatch.setattr(srv, "LLAMACPP_DISCOVERY_URLS", patched_candidates)
        monkeypatch.setattr(sync_mod, "LLAMACPP_DISCOVERY_URLS", patched_candidates)

        await srv._state.refresh()
        assert srv._LLAMACPP_EXPLICIT is True
        assert srv._state.llamacpp is True
        assert srv._active_llamacpp_url() == explicit_url
        assert srv._openai_backend_for("auto") == explicit_url

        with TestClient(srv.app) as client:
            cresp = client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "check"}]},
            )
            assert cresp.status_code == 200, cresp.text
            assert cresp.json()["choices"][0]["message"]["content"] == "pong:custom-explicit-model"

        assert len(explicit_captured) == 1
        assert len(auto_captured) == 0

        # sync.EndpointInfo.detect_backends() must also honor explicit LLAMACPP_URL only
        ep = sync_mod.EndpointInfo()
        await ep.detect_backends()
        assert ep.llamacpp_available is True
        assert ep.available_models == ["custom-explicit-model"]

        # And if explicit LLAMACPP_URL points at a dead port, do NOT silently fall back to :8209
        monkeypatch.setenv("LLAMACPP_URL", "http://127.0.0.1:1")
        importlib.reload(srv)
        monkeypatch.setattr(srv, "LLAMACPP_DISCOVERY_URLS", patched_candidates)
        await srv._state.refresh()
        assert srv._state.llamacpp is False
        assert srv._active_llamacpp_url() == "http://127.0.0.1:1"
    finally:
        auto_srv.shutdown()
        auto_srv.server_close()
        explicit_srv.shutdown()
        explicit_srv.server_close()
