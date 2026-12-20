"""Focused unit tests for awnode 0.3.8 local gateway onboarding fixes:

1. Local backend auto-probe (AitherCore :8000 + ~/.aither/config.json inference_url)
   and port-8090 self-probe coordination.
2. Anonymous free-tier Elysium fallback (--cloud and auto mode without AITHER_API_KEY),
   without relaxing MCP tool scope / entitlement security boundaries.
3. Configurable 300s upstream read timeout (AITHERNODE_BACKEND_TIMEOUT) across /chat
   and /v1/chat/completions.
4. Stale `aithershell login` reference replaced with `awnode login` in `awnode doctor`.
5. Package and pyproject.toml version bump to 0.3.8.
"""

from __future__ import annotations

import json
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient


def _start_stub_server(
    *,
    models=None,
    reply_text: str = "ok-from-stub",
    reject_auth_header: bool = False,
    require_bearer: str = "",
    health_ok: bool = True,
):
    """Spin up a lightweight local OpenAI-compatible HTTP server on an ephemeral port."""
    models = models if models is not None else [{"id": "aitherbits-4b-v3-omni", "object": "model"}]
    captured = {"requests": [], "auth": [], "payloads": []}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, code: int, body: dict):
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802
            auth = self.headers.get("Authorization", "")
            captured["requests"].append(("GET", self.path))
            captured["auth"].append(auth)
            if self.path == "/health":
                if health_ok:
                    self._send_json(200, {"status": "healthy"})
                else:
                    self._send_json(503, {"status": "down"})
                return
            if self.path == "/v1/models":
                if require_bearer and auth != f"Bearer {require_bearer}":
                    self._send_json(401, {"error": "unauthorized"})
                    return
                self._send_json(200, {"object": "list", "data": models})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            auth = self.headers.get("Authorization", "")
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            body = json.loads(raw)
            captured["requests"].append(("POST", self.path))
            captured["auth"].append(auth)
            captured["payloads"].append(body)

            if reject_auth_header and auth:
                self._send_json(401, {"error": "unexpected authorization header"})
                return

            if require_bearer and auth != f"Bearer {require_bearer}":
                self._send_json(401, {"error": "unauthorized"})
                return

            if self.path == "/api/chat":
                if not auth:
                    self._send_json(401, {"error": "Missing bearer token"})
                    return
                self._send_json(200, {"response": f"api-chat:{reply_text}", "model_used": "cloud"})
                return

            if self.path == "/v1/chat/completions":
                if body.get("stream"):
                    chunk = json.dumps(
                        {
                            "id": "chatcmpl-stream",
                            "model": body.get("model", "stub-model"),
                            "choices": [{"index": 0, "delta": {"content": reply_text}}],
                        }
                    )
                    sse = f"data: {chunk}\n\ndata: [DONE]\n\n".encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    return
                self._send_json(
                    200,
                    {
                        "id": "chatcmpl-stub",
                        "model": body.get("model", "stub-model"),
                        "choices": [
                            {"index": 0, "message": {"role": "assistant", "content": reply_text}}
                        ],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                    },
                )
                return

            self._send_json(404, {"error": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", captured


@pytest.fixture()
def isolated_server(monkeypatch, tmp_path):
    """Freshly configured `awnode.server` isolated from real ~/.aither and network."""
    monkeypatch.setenv("AITHER_HOME", str(tmp_path))
    monkeypatch.setenv("AWNODE_NO_UPDATE_CHECK", "1")
    monkeypatch.delenv("AITHERNODE_PORT", raising=False)
    monkeypatch.delenv("AITHERNODE_BACKEND_TIMEOUT", raising=False)
    monkeypatch.delenv("AITHER_API_KEY", raising=False)
    monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_URL", raising=False)
    monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_MODEL", raising=False)
    monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_API_KEY", raising=False)
    monkeypatch.delenv("AITHER_LOCAL_BRIDGE_URL", raising=False)
    monkeypatch.delenv("AITHER_LOCAL_BRIDGE_PORT", raising=False)

    import awnode.sync as sync_mod
    import awnode.server as srv

    monkeypatch.setattr(sync_mod, "AITHER_HOME", tmp_path)
    monkeypatch.setattr(sync_mod, "SYNC_STATE_FILE", tmp_path / "sync_state.json")
    monkeypatch.setattr(sync_mod, "_sync_client", None)
    monkeypatch.setattr(srv, "_probe", srv._DEFAULT_PROBE)

    # Point every backend at closed port 1 so tests are deterministic and offline.
    for attr in (
        "GENESIS_URL",
        "VLLM_URL",
        "AITHERCORE_URL",
        "LLAMACPP_URL",
        "BONSAI_URL",
        "LMSTUDIO_URL",
        "LOCAL_BRIDGE_URL",
        "ELYSIUM_URL",
    ):
        monkeypatch.setattr(srv, attr, "http://127.0.0.1:1")
    monkeypatch.setattr(srv, "API_KEY", "")
    monkeypatch.setattr(srv, "MODE", "auto")
    monkeypatch.setattr(srv, "NODE_PORT", 8090)
    monkeypatch.setattr(srv, "BACKEND_TIMEOUT", 300.0)
    monkeypatch.setattr(srv, "_get_memory", lambda: None)

    async def _no_mem():
        return None

    monkeypatch.setattr(srv, "_memory_summary", _no_mem)
    monkeypatch.setitem(srv._CUSTOM, "base_url", "")
    monkeypatch.setitem(srv._CUSTOM, "model", "")
    monkeypatch.setitem(srv._CUSTOM, "api_key", "")
    for flag in (
        "genesis",
        "vllm",
        "aithercore",
        "llamacpp",
        "bonsai",
        "lmstudio",
        "local_bridge",
        "config_inference",
        "cloud",
        "custom",
    ):
        monkeypatch.setattr(srv._state, flag, False)
    monkeypatch.setattr(srv._state, "config_inference_url", "")
    monkeypatch.setattr(srv._state, "mode", "standalone")

    return srv


# ── 1. Local backend auto-probe & port-8090 coordination ──────────────────────


def test_aithercore_default_url_is_port_8000():
    from awnode._backends import DEFAULT_AITHERCORE_URL

    assert DEFAULT_AITHERCORE_URL == "http://127.0.0.1:8000"


def test_aithercore_auto_detected_and_serves_chat_and_v1(isolated_server, monkeypatch):
    srv, base, captured = _start_stub_server(
        models=[{"id": "aitherbits-4b-v3-omni", "object": "model"}],
        reply_text="hello-from-aithercore",
    )
    try:
        monkeypatch.setattr(isolated_server, "AITHERCORE_URL", base)
        with TestClient(isolated_server.app, client=("127.0.0.1", 50000)) as client:
            st = client.get("/status")
            assert st.status_code == 200
            body = st.json()
            assert body["aithercore"] is True
            assert body["mode"] == "aithercore"

            models = client.get("/v1/models")
            assert models.status_code == 200
            assert any(
                m["id"] == "aitherbits-4b-v3-omni" and m["owned_by"] == "aithercore"
                for m in models.json()["data"]
            )

            comp = client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert comp.status_code == 200, comp.text
            assert comp.json()["choices"][0]["message"]["content"] == "hello-from-aithercore"
            assert comp.json()["model"] == "aitherbits-4b-v3-omni"

            chat = client.post("/chat", json={"message": "hi"})
            assert chat.status_code == 200, chat.text
            assert chat.json()["response"] == "hello-from-aithercore"
            assert chat.json()["metadata"]["via"] == "aithercore-direct"
    finally:
        srv.shutdown()
        srv.server_close()


def test_config_json_inference_url_probed_when_distinct_port(
    isolated_server, tmp_path, monkeypatch
):
    srv, base, captured = _start_stub_server(
        models=[{"id": "bonsai-local-2b", "object": "model"}],
        reply_text="hello-from-config-url",
    )
    try:
        (tmp_path / "config.json").write_text(
            json.dumps({"inference_url": f"{base}/v1", "default_backend": "bonsai-local"}),
            encoding="utf-8",
        )
        with TestClient(isolated_server.app, client=("127.0.0.1", 50000)) as client:
            st = client.get("/status").json()
            assert st["config_inference"] is True
            assert st["mode"] == "config_inference"

            models = client.get("/v1/models").json()["data"]
            assert any(m["id"] == "bonsai-local-2b" for m in models)

            comp = client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "ping"}]},
            )
            assert comp.status_code == 200
            assert comp.json()["choices"][0]["message"]["content"] == "hello-from-config-url"

            chat = client.post("/chat", json={"message": "ping"})
            assert chat.status_code == 200
            assert chat.json()["response"] == "hello-from-config-url"
            assert chat.json()["metadata"]["via"] == "config-direct"

        # Ensure /v1 suffix in config.json was never doubled to /v1/v1.
        assert all("/v1/v1" not in p for _, p in captured["requests"]), captured["requests"]
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize(
    "self_url",
    [
        "http://127.0.0.1:8090/v1",
        "http://localhost:8090/v1",
        "http://[::1]:8090/v1",
        "http://0.0.0.0:8090",
    ],
)
@pytest.mark.asyncio
async def test_config_json_never_self_probes_own_listening_port(
    isolated_server, tmp_path, monkeypatch, self_url
):
    (tmp_path / "config.json").write_text(
        json.dumps({"inference_url": self_url}), encoding="utf-8"
    )
    probed = []

    async def spy_probe(url, path="/health"):
        probed.append((url, path))
        return False

    async def spy_probe_openai(url):
        probed.append((url, "/v1/models"))
        return False

    monkeypatch.setattr(isolated_server, "_probe", spy_probe)
    monkeypatch.setattr(isolated_server, "_probe_openai", spy_probe_openai)
    monkeypatch.setattr(isolated_server, "NODE_PORT", 8090)

    await isolated_server._state.refresh()

    assert isolated_server._state.config_inference is False
    assert isolated_server._state.config_inference_url == ""
    assert not any(":8090" in u for u, _ in probed), probed


@pytest.mark.asyncio
async def test_config_json_port_8090_is_probed_when_awnode_runs_on_9090(
    isolated_server, tmp_path, monkeypatch
):
    """When awnode listens on 9090, adk bonsai-local on 8090 IS a valid upstream."""
    (tmp_path / "config.json").write_text(
        json.dumps({"inference_url": "http://127.0.0.1:8090/v1"}), encoding="utf-8"
    )

    async def fake_probe(url, path="/health"):
        return False

    async def fake_probe_openai(url):
        return url.rstrip("/") == "http://127.0.0.1:8090/v1"

    monkeypatch.setattr(isolated_server, "_probe", fake_probe)
    monkeypatch.setattr(isolated_server, "_probe_openai", fake_probe_openai)
    monkeypatch.setenv("AITHERNODE_PORT", "9090")

    await isolated_server._state.refresh()

    assert isolated_server._state.config_inference is True
    assert isolated_server._state.config_inference_url == "http://127.0.0.1:8090/v1"
    assert isolated_server._state.mode == "config_inference"
    assert isolated_server._openai_backend_for("auto") == "http://127.0.0.1:8090/v1"


@pytest.mark.asyncio
async def test_config_json_cloud_url_not_treated_as_local(isolated_server, tmp_path, monkeypatch):
    """`adk login` writes https://mcp.aitherium.com/v1; --local must ignore it."""
    (tmp_path / "config.json").write_text(
        json.dumps({"inference_url": "https://mcp.aitherium.com/v1"}), encoding="utf-8"
    )
    probed = []

    async def spy_probe(url, path="/health"):
        probed.append(url)
        return "mcp.aitherium.com" in url

    async def spy_probe_openai(url):
        probed.append(url)
        return "mcp.aitherium.com" in url

    monkeypatch.setattr(isolated_server, "_probe", spy_probe)
    monkeypatch.setattr(isolated_server, "_probe_openai", spy_probe_openai)
    monkeypatch.setattr(isolated_server, "MODE", "local")

    await isolated_server._state.refresh()

    assert isolated_server._state.config_inference is False
    assert isolated_server._state.cloud is False
    assert isolated_server._state.mode == "standalone"
    assert not any("mcp.aitherium.com" in u for u in probed), probed


@pytest.mark.asyncio
async def test_cli_status_shows_aithercore_models_and_skips_self_port(
    monkeypatch, tmp_path, capsys
):
    from awnode.cli import _status

    ac_srv, ac_base, _ = _start_stub_server(
        models=[{"id": "aitherbits-4b-v3-omni", "object": "model"}]
    )
    cfg_srv, cfg_base, _ = _start_stub_server(
        models=[{"id": "custom-local-7b", "object": "model"}]
    )
    try:
        monkeypatch.setenv("AITHER_HOME", str(tmp_path))
        monkeypatch.setenv("AITHERCORE_URL", ac_base)
        monkeypatch.setenv("AITHER_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_VLLM_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("LLAMACPP_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_BONSAI_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHERNODE_LMSTUDIO_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_LOCAL_BRIDGE_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_CLOUD_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHERNODE_PORT", "1")
        monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_URL", raising=False)

        # Case 1: config.json points at awnode's own port -> SKIPPED, never probed.
        (tmp_path / "config.json").write_text(
            json.dumps({"inference_url": "http://127.0.0.1:1/v1"}), encoding="utf-8"
        )
        await _status()
        out1 = capsys.readouterr().out
        assert "[+] AitherCore" in out1
        assert "UP (aitherbits-4b-v3-omni)" in out1
        assert "SKIPPED (awnode port 1)" in out1

        # Case 2: config.json points at a distinct running backend -> UP with model id.
        (tmp_path / "config.json").write_text(
            json.dumps({"inference_url": f"{cfg_base}/v1"}), encoding="utf-8"
        )
        await _status()
        out2 = capsys.readouterr().out
        assert "[+] Config" in out2
        assert "UP (custom-local-7b)" in out2
    finally:
        ac_srv.shutdown()
        ac_srv.server_close()
        cfg_srv.shutdown()
        cfg_srv.server_close()


# ── 2. Anonymous Elysium fallback ─────────────────────────────────────────────


def test_anonymous_elysium_auto_fallback_routes_without_api_key(isolated_server, monkeypatch):
    elysium_models = [
        {"id": "aither-reasoning", "tier_required": "starter", "accessible": False},
        {"id": "aitherbits-4b-v2", "tier_required": "free", "accessible": True},
        {"id": "aitherzeal-35b", "tier_required": "free", "accessible": True},
    ]
    srv, base, captured = _start_stub_server(
        models=elysium_models,
        reply_text="hello-from-free-elysium",
        reject_auth_header=True,
    )
    try:
        monkeypatch.setattr(isolated_server, "ELYSIUM_URL", base)
        monkeypatch.setattr(isolated_server, "API_KEY", "")
        monkeypatch.setattr(isolated_server, "MODE", "auto")

        with TestClient(isolated_server.app, client=("127.0.0.1", 50000)) as client:
            st = client.get("/status").json()
            assert st["cloud"] is True
            assert st["mode"] == "cloud"

            # /v1/models hides starter-only inaccessible models when anonymous.
            mids = [m["id"] for m in client.get("/v1/models").json()["data"]]
            assert "aitherbits-4b-v2" in mids
            assert "aitherzeal-35b" in mids
            assert "aither-reasoning" not in mids

            # /v1/chat/completions with model="auto" picks accessible free-tier model, no Bearer.
            comp = client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert comp.status_code == 200, comp.text
            assert comp.json()["model"] == "aitherbits-4b-v2"
            assert comp.json()["choices"][0]["message"]["content"] == "hello-from-free-elysium"

            # /chat anonymously routes to /v1/chat/completions (NOT /api/chat which 401s).
            chat = client.post("/chat", json={"message": "hi"})
            assert chat.status_code == 200, chat.text
            assert chat.json()["response"] == "hello-from-free-elysium"
            assert chat.json()["metadata"]["via"] == "cloud-proxy"

        assert all(a == "" for a in captured["auth"]), captured["auth"]
        assert not any(p == "/api/chat" for _, p in captured["requests"]), captured["requests"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_anonymous_elysium_cloud_mode_flag_overrides_local(isolated_server, monkeypatch):
    """`awnode start --cloud` without AITHER_API_KEY routes to Elysium even if local is UP."""
    cloud_srv, cloud_base, cloud_cap = _start_stub_server(
        models=[{"id": "aitherzeal-35b", "tier_required": "free", "accessible": True}],
        reply_text="forced-cloud-ok",
        reject_auth_header=True,
    )
    local_srv, local_base, _ = _start_stub_server(
        models=[{"id": "local-model", "object": "model"}],
        reply_text="should-not-use-local",
    )
    try:
        monkeypatch.setattr(isolated_server, "ELYSIUM_URL", cloud_base)
        monkeypatch.setattr(isolated_server, "AITHERCORE_URL", local_base)
        monkeypatch.setattr(isolated_server, "API_KEY", "")
        monkeypatch.setattr(isolated_server, "MODE", "cloud")

        with TestClient(isolated_server.app, client=("127.0.0.1", 50000)) as client:
            st = client.get("/status").json()
            assert st["mode"] == "cloud"
            assert st["cloud"] is True

            comp = client.post(
                "/v1/chat/completions",
                json={"model": "aitherzeal-35b", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert comp.status_code == 200, comp.text
            assert comp.json()["choices"][0]["message"]["content"] == "forced-cloud-ok"
            assert all(a == "" for a in cloud_cap["auth"])
    finally:
        cloud_srv.shutdown()
        cloud_srv.server_close()
        local_srv.shutdown()
        local_srv.server_close()


def test_anonymous_elysium_does_not_unlock_cloud_mcp_tool_scope(isolated_server, monkeypatch):
    """Anonymous free-tier inference must NOT advertise API-key-gated SHELL_CLOUD MCP tools."""
    from awnode.mcp_server import RuntimeMode

    monkeypatch.setattr(isolated_server._state, "cloud", True)
    monkeypatch.setattr(isolated_server, "API_KEY", "")
    assert isolated_server._node_mcp_mode() is RuntimeMode.STANDALONE

    monkeypatch.setattr(isolated_server, "API_KEY", "test-key")
    assert isolated_server._node_mcp_mode() is RuntimeMode.CLOUD


def test_upstream_auth_headers_scoped_correctly(isolated_server, monkeypatch):
    monkeypatch.setattr(isolated_server, "ELYSIUM_URL", "https://mcp.aitherium.com")
    monkeypatch.setattr(isolated_server, "API_KEY", "cloud-secret-xyz")
    assert isolated_server._upstream_auth_headers("https://mcp.aitherium.com") == {
        "Authorization": "Bearer cloud-secret-xyz"
    }
    assert isolated_server._upstream_auth_headers("https://mcp.aitherium.com/v1") == {
        "Authorization": "Bearer cloud-secret-xyz"
    }
    # Never leaks cloud API key to local backends.
    assert isolated_server._upstream_auth_headers("http://127.0.0.1:8000") == {}
    assert isolated_server._upstream_auth_headers("http://localhost:8200") == {}

    monkeypatch.setattr(isolated_server, "API_KEY", "")
    assert isolated_server._upstream_auth_headers("https://mcp.aitherium.com") == {}


# ── 3. Upstream CPU timeout (300s default, AITHERNODE_BACKEND_TIMEOUT) ────────


def test_backend_timeout_default_and_env_override(isolated_server, monkeypatch):
    assert isolated_server.BACKEND_TIMEOUT == 300.0
    assert isolated_server._backend_timeout() == 300.0

    monkeypatch.setenv("AITHERNODE_BACKEND_TIMEOUT", "450")
    assert isolated_server._backend_timeout() == 450.0

    # Invalid / non-positive env values fall back safely.
    for bad in ("not-a-number", "0", "-10"):
        monkeypatch.setenv("AITHERNODE_BACKEND_TIMEOUT", bad)
        assert isolated_server._backend_timeout() == 300.0


def test_chat_and_v1_completions_use_configured_backend_timeout(isolated_server, monkeypatch):
    srv, base, _ = _start_stub_server(
        models=[{"id": "aitherbits-4b-v3-omni", "object": "model"}],
        reply_text="slow-cpu-turn-ok",
    )
    recorded_timeouts = []
    real_async_client = httpx.AsyncClient

    class _SpyAsyncClient(real_async_client):
        def __init__(self, *args, **kwargs):
            if "timeout" in kwargs:
                recorded_timeouts.append(kwargs["timeout"])
            super().__init__(*args, **kwargs)

    try:
        monkeypatch.setattr(isolated_server, "AITHERCORE_URL", base)
        monkeypatch.setenv("AITHERNODE_BACKEND_TIMEOUT", "420")
        with TestClient(isolated_server.app, client=("127.0.0.1", 50000)) as client:
            recorded_timeouts.clear()
            monkeypatch.setattr(httpx, "AsyncClient", _SpyAsyncClient)

            r_chat = client.post("/chat", json={"message": "hi"})
            assert r_chat.status_code == 200
            assert 420.0 in recorded_timeouts

            recorded_timeouts.clear()
            r_comp = client.post(
                "/v1/chat/completions",
                json={"model": "aitherbits-4b-v3-omni", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_comp.status_code == 200
            assert 420.0 in recorded_timeouts

            recorded_timeouts.clear()
            r_stream = client.post(
                "/v1/chat/completions",
                json={
                    "model": "aitherbits-4b-v3-omni",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r_stream.status_code == 200
            assert any(
                isinstance(t, httpx.Timeout) and t.read == 420.0 for t in recorded_timeouts
            ), recorded_timeouts
    finally:
        srv.shutdown()
        srv.server_close()


# ── 4. Stale CLI reference (`aithershell login` -> `awnode login`) ────────────


@pytest.mark.asyncio
async def test_doctor_recommends_awnode_login_not_aithershell(monkeypatch, tmp_path, capsys):
    from awnode.cli import _doctor

    monkeypatch.setenv("AITHER_HOME", str(tmp_path))
    monkeypatch.setenv("AITHER_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("AITHERCORE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("AITHER_VLLM_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("LLAMACPP_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("AITHERNODE_LMSTUDIO_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("AITHER_LOCAL_BRIDGE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("AITHER_CLOUD_URL", "http://127.0.0.1:1")
    monkeypatch.delenv("AITHER_API_KEY", raising=False)
    monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_URL", raising=False)

    await _doctor(emit_json=True, timeout=0.2)
    raw = capsys.readouterr().out
    report = json.loads(raw)
    detail = report["checks"]["portal_token"]["detail"]
    assert "awnode login" in detail
    assert "aithershell" not in raw


# ── 5. Version bump to 0.3.8 ──────────────────────────────────────────────────


def test_version_is_0_3_8_in_package_pyproject_and_server():
    import awnode
    import awnode.server as srv

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["version"] == "0.3.8"
    assert awnode.__version__ == "0.3.8"
    assert srv.app.version == "0.3.8"
    assert srv.NodeStatus().version == "0.3.8"


# ── 6. Bridge/OAuth (:8287) & custom cloud API Authorization pass-through ─────


def test_local_bridge_default_url_is_port_8287(monkeypatch):
    from awnode._backends import DEFAULT_LOCAL_BRIDGE_URL, default_local_bridge_url

    monkeypatch.delenv("AITHER_LOCAL_BRIDGE_URL", raising=False)
    monkeypatch.delenv("AITHERNODE_LOCAL_BRIDGE_URL", raising=False)
    monkeypatch.delenv("AITHER_LOCAL_BRIDGE_PORT", raising=False)
    monkeypatch.delenv("AITHER_LOCAL_BRIDGE_HOST", raising=False)
    assert DEFAULT_LOCAL_BRIDGE_URL == "http://127.0.0.1:8287"
    assert default_local_bridge_url() == "http://127.0.0.1:8287"

    monkeypatch.setenv("AITHER_LOCAL_BRIDGE_PORT", "8299")
    assert default_local_bridge_url() == "http://127.0.0.1:8299"


def test_local_bridge_auto_detected_and_routes_chat_and_v1(isolated_server, monkeypatch):
    srv, base, _ = _start_stub_server(
        models=[{"id": "gemini-2.5-pro", "object": "model"}],
        reply_text="hello-from-local-bridge",
    )
    try:
        monkeypatch.setattr(isolated_server, "LOCAL_BRIDGE_URL", base)
        with TestClient(isolated_server.app, client=("127.0.0.1", 50000)) as client:
            st = client.get("/status").json()
            assert st["local_bridge"] is True
            assert st["mode"] == "local_bridge"

            models = client.get("/v1/models").json()["data"]
            assert any(
                m["id"] == "gemini-2.5-pro" and m["owned_by"] == "local-bridge"
                for m in models
            )

            comp = client.post(
                "/v1/chat/completions",
                json={"model": "gemini-2.5-pro", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert comp.status_code == 200, comp.text
            assert comp.json()["choices"][0]["message"]["content"] == "hello-from-local-bridge"

            chat = client.post("/chat", json={"message": "hi"})
            assert chat.status_code == 200, chat.text
            assert chat.json()["response"] == "hello-from-local-bridge"
            assert chat.json()["metadata"]["via"] == "local-bridge"
    finally:
        srv.shutdown()
        srv.server_close()


def test_bridge_models_route_to_local_bridge_alongside_aithercore(isolated_server, monkeypatch):
    """When AitherCore (:8000) and local-bridge (:8287) are BOTH up, local models hit :8000
    and Gemini/Claude/Antigravity/OpenAI models hit :8287."""
    ac_srv, ac_base, _ = _start_stub_server(
        models=[{"id": "aitherbits-4b-v3-omni", "object": "model"}],
        reply_text="from-aithercore",
    )
    br_srv, br_base, _ = _start_stub_server(
        models=[
            {"id": "gemini-2.5-pro", "object": "model"},
            {"id": "antigravity/claude-sonnet-4", "object": "model"},
        ],
        reply_text="from-local-bridge",
    )
    try:
        monkeypatch.setattr(isolated_server, "AITHERCORE_URL", ac_base)
        monkeypatch.setattr(isolated_server, "LOCAL_BRIDGE_URL", br_base)
        with TestClient(isolated_server.app, client=("127.0.0.1", 50000)) as client:
            st = client.get("/status").json()
            assert st["aithercore"] is True
            assert st["local_bridge"] is True
            assert st["mode"] == "aithercore"

            mids = {m["id"] for m in client.get("/v1/models").json()["data"]}
            assert {"aitherbits-4b-v3-omni", "gemini-2.5-pro", "antigravity/claude-sonnet-4"} <= mids

            r_local = client.post(
                "/v1/chat/completions",
                json={"model": "aitherbits-4b-v3-omni", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_local.status_code == 200
            assert r_local.json()["choices"][0]["message"]["content"] == "from-aithercore"

            for bridge_model in ("gemini-2.5-pro", "antigravity/claude-sonnet-4", "openai/gpt-4o"):
                r_br = client.post(
                    "/v1/chat/completions",
                    json={"model": bridge_model, "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r_br.status_code == 200
                assert r_br.json()["choices"][0]["message"]["content"] == "from-local-bridge"
    finally:
        ac_srv.shutdown()
        ac_srv.server_close()
        br_srv.shutdown()
        br_srv.server_close()


def test_custom_cloud_backend_preserves_caller_authorization_when_key_unset(
    isolated_server, monkeypatch
):
    """An auth-gated custom OpenAI endpoint (401 without key) probes reachable when
    AITHERNODE_CUSTOM_BACKEND_API_KEY is unset and forwards the caller's cloud/OAuth Bearer."""
    caller_key = "caller-cloud-or-oauth-token-sentinel"
    srv, base, captured = _start_stub_server(
        models=[{"id": "gemini-2.5-pro", "object": "model"}],
        reply_text="cloud-api-ok",
        require_bearer=caller_key,
    )
    try:
        monkeypatch.setitem(isolated_server._CUSTOM, "base_url", f"{base}/v1")
        monkeypatch.setitem(isolated_server._CUSTOM, "model", "")
        monkeypatch.setitem(isolated_server._CUSTOM, "api_key", "")

        with TestClient(isolated_server.app, client=("127.0.0.1", 50000)) as client:
            st = client.get("/status").json()
            assert st["custom"] is True
            assert st["mode"] == "custom"

            hdrs = {"Authorization": f"Bearer {caller_key}"}
            models = client.get("/v1/models", headers=hdrs)
            assert models.status_code == 200
            assert any(m["id"] == "gemini-2.5-pro" for m in models.json()["data"])

            comp = client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
                headers=hdrs,
            )
            assert comp.status_code == 200, comp.text
            assert comp.json()["choices"][0]["message"]["content"] == "cloud-api-ok"
            assert comp.json()["model"] == "gemini-2.5-pro"

            chat = client.post("/chat", json={"message": "hi"}, headers=hdrs)
            assert chat.status_code == 200, chat.text
            assert chat.json()["response"] == "cloud-api-ok"
            assert chat.json()["metadata"]["via"] == "custom-direct"

        assert f"Bearer {caller_key}" in captured["auth"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_node_auth_tokens_never_forwarded_to_custom_cloud_backend(
    isolated_server, tmp_path, monkeypatch
):
    """Enrolled node bearer, AWNODE_API_KEY, and AITHER_MCP_KEY must NEVER be forwarded upstream."""
    enrolled = "enrolled-node-secret-never-leak"
    (tmp_path / "sync_state.json").write_text(
        json.dumps({"tenant_scoped_token": enrolled, "node_id": "n1"}), encoding="utf-8"
    )
    monkeypatch.setenv("AWNODE_API_KEY", "node-env-secret-never-leak")
    monkeypatch.setenv("AITHER_MCP_KEY", "mcp-secret-never-leak")
    monkeypatch.setitem(isolated_server._CUSTOM, "base_url", "https://api.openai.com/v1")
    monkeypatch.setitem(isolated_server._CUSTOM, "api_key", "")

    for node_secret in (enrolled, "node-env-secret-never-leak", "mcp-secret-never-leak"):
        assert (
            isolated_server._upstream_auth_headers(
                "https://api.openai.com/v1", caller_authorization=f"Bearer {node_secret}"
            )
            == {}
        )

    # Non-node cloud API key / OAuth bearer IS preserved for the configured https custom backend...
    assert isolated_server._upstream_auth_headers(
        "https://api.openai.com/v1", caller_authorization="Bearer sk-caller-real-key"
    ) == {"Authorization": "Bearer sk-caller-real-key"}

    # ...never sent to unrelated local or Elysium backends...
    assert (
        isolated_server._upstream_auth_headers(
            "http://127.0.0.1:8000", caller_authorization="Bearer sk-caller-real-key"
        )
        == {}
    )
    assert (
        isolated_server._upstream_auth_headers(
            "https://mcp.aitherium.com", caller_authorization="Bearer sk-caller-real-key"
        )
        == {}
    )

    # ...and never sent over plain HTTP to a non-loopback LAN address.
    monkeypatch.setitem(isolated_server._CUSTOM, "base_url", "http://192.168.1.50:8000/v1")
    assert (
        isolated_server._upstream_auth_headers(
            "http://192.168.1.50:8000/v1", caller_authorization="Bearer sk-caller-real-key"
        )
        == {}
    )


@pytest.mark.asyncio
async def test_cli_status_and_doctor_display_local_bridge_oauth_and_cloud_lanes(
    monkeypatch, tmp_path, capsys
):
    from awnode.cli import _doctor, _status

    br_srv, br_base, _ = _start_stub_server(
        models=[{"id": "gemini-2.5-pro", "object": "model"}]
    )
    cloud_custom_srv, custom_base, _ = _start_stub_server(
        models=[{"id": "gpt-4o", "object": "model"}],
        require_bearer="caller-supplied-key",
    )
    try:
        monkeypatch.setenv("AITHER_HOME", str(tmp_path))
        monkeypatch.setenv("AITHER_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHERCORE_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_VLLM_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("LLAMACPP_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_BONSAI_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHERNODE_LMSTUDIO_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_LOCAL_BRIDGE_URL", br_base)
        monkeypatch.setenv("AITHER_CLOUD_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHERNODE_CUSTOM_BACKEND_URL", f"{custom_base}/v1")
        monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_API_KEY", raising=False)
        monkeypatch.delenv("AITHER_API_KEY", raising=False)
        monkeypatch.setenv("AITHERNODE_PORT", "1")

        # Presence of Google AI Plan OAuth credential file is surfaced in Bridge / OAuth lane.
        (tmp_path / "google_ai_plan_auth.json").write_text('{"provider":"google-ai-plan"}', encoding="utf-8")

        await _status()
        status_out = capsys.readouterr().out
        assert "Local:" in status_out
        assert "Bridge / OAuth:" in status_out
        assert "[+] LocalBridge" in status_out
        assert "UP (gemini-2.5-pro)" in status_out
        assert "[+] Google OAuth" in status_out
        assert "CONFIGURED" in status_out
        assert "Cloud:" in status_out
        assert "[+] Custom" in status_out
        assert "auth required" in status_out

        await _doctor(emit_json=True, timeout=0.5)
        doc_json = json.loads(capsys.readouterr().out)
        assert doc_json["checks"]["local_bridge"]["status"] == "ok"
        assert doc_json["checks"]["local_bridge"]["lane"] == "bridge"
        assert doc_json["checks"]["google_oauth"]["status"] == "ok"
        assert doc_json["checks"]["google_oauth"]["lane"] == "bridge"
        assert doc_json["checks"]["custom_backend"]["status"] == "ok"
        assert doc_json["checks"]["custom_backend"]["lane"] == "cloud"
        assert "caller Authorization" in doc_json["checks"]["custom_backend"]["detail"]

        await _doctor(emit_json=False, timeout=0.5)
        doc_text = capsys.readouterr().out
        assert "Local Inference Lane:" in doc_text
        assert "Bridge / OAuth Lane" in doc_text
        assert "Cloud API & Elysium Lane:" in doc_text
    finally:
        br_srv.shutdown()
        br_srv.server_close()
        cloud_custom_srv.shutdown()
        cloud_custom_srv.server_close()


def test_v1_models_preserves_upstream_model_metadata(isolated_server, monkeypatch):
    """Clients like awsh rely on max_model_len / context_length / meta.n_ctx from /v1/models
    to engage small-context compact prompt mode when routed through awnode (:8090 -> :8000)."""
    aithercore_entry = {
        "id": "aitherbits-4b-v3-omni",
        "object": "model",
        "owned_by": "aitherium-awzeal",
        "max_model_len": 4096,
        "context_length": 4096,
        "context_window": 4096,
        "input_modalities": ["text", "image"],
        "capabilities": {"vision": True, "audio": False},
        "meta": {"n_ctx": 4096, "gguf": "AitherBits-4B-v3-Hadamard-PTQ2_A32.gguf"},
        "unrelated_internal_field": "dropped",
    }
    srv, base, _ = _start_stub_server(models=[aithercore_entry])
    try:
        monkeypatch.setattr(isolated_server, "AITHERCORE_URL", base)
        with TestClient(isolated_server.app, client=("127.0.0.1", 50000)) as client:
            r = client.get("/v1/models")
            assert r.status_code == 200
            data = r.json()["data"]
            assert len(data) == 1
            entry = data[0]
            assert entry["id"] == "aitherbits-4b-v3-omni"
            assert entry["owned_by"] == "aithercore"
            assert entry["max_model_len"] == 4096
            assert entry["context_length"] == 4096
            assert entry["context_window"] == 4096
            assert entry["input_modalities"] == ["text", "image"]
            assert entry["capabilities"] == {"vision": True, "audio": False}
            assert entry["meta"] == {"n_ctx": 4096, "gguf": "AitherBits-4B-v3-Hadamard-PTQ2_A32.gguf"}
            assert "unrelated_internal_field" not in entry
    finally:
        srv.shutdown()
        srv.server_close()


