"""Tests for `awnode start --cloud` routing and `awnode doctor` canonical login hints.

Covers:
1. `--cloud` (`AITHERNODE_MODE=cloud`) without `AITHER_API_KEY` (zero-auth free lane):
   - `/health` and `/status` report `mode == "cloud"` and `cloud is True` (even when a
     local backend like llama.cpp is also reachable).
   - `/v1/models` and `/v1/chat/completions` (streaming & non-streaming, explicit model &
     `model="auto"` preferring `accessible=True`) route to the cloud upstream without
     `/v1/v1` doubling and without an `Authorization` header.
   - `/chat` routes through cloud `/v1/chat/completions` cleanly without an API key.
2. `--cloud` with `AITHER_API_KEY` sends `Authorization: Bearer <key>` strictly to the
   active cloud upstream and never leaks the key to local backends or `/status`.
3. Zero-auth free-lane fallback: `gateway.aitherium.com` without `AITHER_API_KEY` falls
   back to `https://mcp.aitherium.com`; with `AITHER_API_KEY` it keeps the configured URL.
4. `--cloud` when cloud is unreachable reports `cloud: false`, `mode: "standalone"`, and
   returns `503` rather than silently routing to a local backend.
5. `--local` never probes or routes to cloud.
6. `awnode doctor` has zero `aithershell` references, suggests `awnode login` / `adk login`,
   recognizes `~/.aither/auth.json`, and no `awnode/awnode/**/*.py` file retains `aithershell`.
"""

import importlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

CLOUD_KEY = "sentinel-cloud-key-0000"


def _start_cloud_stub(
    models,
    *,
    require_bearer: str = "",
    reply_text: str = "cloud-ok",
):
    """Spin up a local OpenAI-compatible stub imitating Elysium (`/v1/models` + `/v1/chat/completions`)."""
    captured = {"requests": [], "auth": [], "models_sent": []}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _authorized(self) -> bool:
            auth = self.headers.get("Authorization", "")
            captured["auth"].append(auth)
            if require_bearer and auth != f"Bearer {require_bearer}":
                body = json.dumps({"error": "unauthorized"}).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return False
            return True

        def do_GET(self):  # noqa: N802
            captured["requests"].append(("GET", self.path))
            if not self._authorized():
                return
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": models}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):  # noqa: N802
            captured["requests"].append(("POST", self.path))
            if not self._authorized():
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/v1/chat/completions":
                model = raw.get("model", "")
                captured["models_sent"].append(model)
                if model == "auto":
                    body = json.dumps({"error": "Unknown model: auto"}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if raw.get("stream"):
                    chunk = json.dumps(
                        {
                            "id": "chatcmpl-cloud-stream",
                            "object": "chat.completion.chunk",
                            "model": model,
                            "choices": [{"index": 0, "delta": {"content": reply_text}}],
                        }
                    )
                    payload = f"data: {chunk}\n\ndata: [DONE]\n\n".encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                body = json.dumps(
                    {
                        "id": "chatcmpl-cloud",
                        "object": "chat.completion",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": reply_text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", captured


@pytest.fixture(autouse=True)
def _restore_server_module(monkeypatch):
    """Ensure tests that reload `awnode.server` never leak module globals to other test files."""
    yield
    monkeypatch.undo()
    import awnode.sync as sync_mod
    importlib.reload(sync_mod)
    import awnode.server as server_mod
    importlib.reload(server_mod)


def _reload_server(monkeypatch, tmp_path, *, mode="auto", cloud_url="", api_key="", llamacpp_url="http://127.0.0.1:1"):
    monkeypatch.setenv("AITHER_HOME", str(tmp_path))
    monkeypatch.setenv("AITHERNODE_MODE", mode)
    if cloud_url:
        monkeypatch.setenv("AITHER_CLOUD_URL", cloud_url)
    else:
        monkeypatch.delenv("AITHER_CLOUD_URL", raising=False)
    if api_key:
        monkeypatch.setenv("AITHER_API_KEY", api_key)
    else:
        monkeypatch.delenv("AITHER_API_KEY", raising=False)
    monkeypatch.setenv("AITHER_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("AITHER_VLLM_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("LLAMACPP_URL", llamacpp_url)
    monkeypatch.setenv("AITHER_AWZEAL_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("AITHER_BONSAI_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("AITHERNODE_LMSTUDIO_URL", "http://127.0.0.1:1")
    monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_URL", raising=False)
    monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_MODEL", raising=False)
    monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_API_KEY", raising=False)

    import awnode.sync as sync_mod
    importlib.reload(sync_mod)
    import awnode.server as server_mod
    importlib.reload(server_mod)
    monkeypatch.setattr(server_mod, "_get_memory", lambda: None)
    monkeypatch.setattr(server_mod, "SYNC_API_KEY", "")
    return server_mod


def test_cloud_mode_zero_auth_status_models_and_completions(monkeypatch, tmp_path):
    """`--cloud` without AITHER_API_KEY probes Elysium, sets cloud=True, and routes /v1/* + /chat."""
    cloud_models = [
        {"id": "paid-only-model", "object": "model", "tier_required": "starter", "accessible": False},
        {"id": "aitherzeal-35b", "object": "model", "tier_required": "free", "accessible": True},
        {"id": "aitherbits-4b-v2", "object": "model", "tier_required": "free", "accessible": True},
    ]
    cloud_srv, cloud_base, cloud_cap = _start_cloud_stub(cloud_models, reply_text="elysium-free-ok")
    local_srv, local_base, local_cap = _start_cloud_stub(
        [{"id": "local-llama", "object": "model"}], reply_text="local-wrong"
    )
    try:
        # Use /v1-suffixed cloud URL to verify no /v1/v1 doubling too.
        server = _reload_server(
            monkeypatch,
            tmp_path,
            mode="cloud",
            cloud_url=f"{cloud_base}/v1",
            api_key="",
            llamacpp_url=local_base,
        )
        with TestClient(server.app, client=("127.0.0.1", 50010)) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["mode"] == "cloud"

            st = client.get("/status")
            assert st.status_code == 200
            st_body = st.json()
            assert st_body["mode"] == "cloud"
            assert st_body["cloud"] is True
            # Even with local llama.cpp running, --cloud must keep mode == "cloud".
            assert st_body["llamacpp"] is True

            models = client.get("/v1/models")
            assert models.status_code == 200
            data = models.json()["data"]
            ids = [m["id"] for m in data]
            assert "aitherzeal-35b" in ids
            assert "aitherbits-4b-v2" in ids
            assert "local-llama" not in ids
            assert all(m["owned_by"] == "cloud" for m in data)

            # model="auto" must resolve to the first accessible=True model, skipping starter-only.
            comp = client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert comp.status_code == 200, comp.text
            assert comp.json()["choices"][0]["message"]["content"] == "elysium-free-ok"
            assert cloud_cap["models_sent"][-1] == "aitherzeal-35b"

            # Explicit model + streaming passthrough
            stream = client.post(
                "/v1/chat/completions",
                json={
                    "model": "aitherbits-4b-v2",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert stream.status_code == 200, stream.text
            assert "elysium-free-ok" in stream.text
            assert cloud_cap["models_sent"][-1] == "aitherbits-4b-v2"

            # Stateful /chat also routes through cloud OpenAI endpoint with zero auth
            chat = client.post("/chat", json={"message": "hello cloud"})
            assert chat.status_code == 200, chat.text
            assert chat.json()["response"] == "elysium-free-ok"
            assert chat.json()["metadata"]["via"] == "cloud-proxy"

        assert all("/v1/v1" not in p for _, p in cloud_cap["requests"]), cloud_cap["requests"]
        assert all(a == "" for a in cloud_cap["auth"]), cloud_cap["auth"]
        # Local llama.cpp must NOT receive any chat completions when --cloud is active.
        assert not any(m == "POST" for m, _ in local_cap["requests"]), local_cap["requests"]
    finally:
        cloud_srv.shutdown()
        cloud_srv.server_close()
        local_srv.shutdown()
        local_srv.server_close()


def test_cloud_mode_with_api_key_scopes_bearer_strictly_to_cloud(monkeypatch, tmp_path):
    """With AITHER_API_KEY, Bearer auth is sent to cloud upstream only and never leaked."""
    cloud_srv, cloud_base, cloud_cap = _start_cloud_stub(
        [{"id": "aither-reasoning", "object": "model", "accessible": True}],
        require_bearer=CLOUD_KEY,
        reply_text="paid-cloud-ok",
    )
    local_srv, local_base, local_cap = _start_cloud_stub(
        [{"id": "local-llama", "object": "model"}],
        reply_text="local-ok",
    )
    try:
        server = _reload_server(
            monkeypatch,
            tmp_path,
            mode="cloud",
            cloud_url=cloud_base,
            api_key=CLOUD_KEY,
            llamacpp_url=local_base,
        )
        with TestClient(server.app, client=("127.0.0.1", 50011)) as client:
            st = client.get("/status")
            assert st.status_code == 200
            assert st.json()["mode"] == "cloud" and st.json()["cloud"] is True
            assert CLOUD_KEY not in st.text

            comp = client.post(
                "/v1/chat/completions",
                json={"model": "aither-reasoning", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert comp.status_code == 200, comp.text
            assert comp.json()["choices"][0]["message"]["content"] == "paid-cloud-ok"

        assert cloud_cap["auth"] and all(a == f"Bearer {CLOUD_KEY}" for a in cloud_cap["auth"])
        assert all(a == "" for a in local_cap["auth"]), "cloud key must never leak to local backends"
    finally:
        cloud_srv.shutdown()
        cloud_srv.server_close()
        local_srv.shutdown()
        local_srv.server_close()


def test_cloud_free_lane_fallback_for_gateway_host_without_api_key(monkeypatch, tmp_path):
    """gateway.aitherium.com requires auth for completions; without a key, fall back to mcp.aitherium.com."""
    server = _reload_server(
        monkeypatch,
        tmp_path,
        mode="cloud",
        cloud_url="https://gateway.aitherium.com",
        api_key="",
    )
    assert server._cloud_base_url() == "https://mcp.aitherium.com"

    server_paid = _reload_server(
        monkeypatch,
        tmp_path,
        mode="cloud",
        cloud_url="https://gateway.aitherium.com",
        api_key=CLOUD_KEY,
    )
    assert server_paid._cloud_base_url() == "https://gateway.aitherium.com"


def test_cloud_mode_unreachable_returns_503_and_does_not_fallback_to_local(monkeypatch, tmp_path):
    """Forced `--cloud` with an unreachable cloud upstream must report cloud=False and 503."""
    local_srv, local_base, local_cap = _start_cloud_stub(
        [{"id": "local-llama", "object": "model"}], reply_text="local-wrong"
    )
    try:
        server = _reload_server(
            monkeypatch,
            tmp_path,
            mode="cloud",
            cloud_url="http://127.0.0.1:1",
            api_key="",
            llamacpp_url=local_base,
        )
        with TestClient(server.app, client=("127.0.0.1", 50012)) as client:
            st = client.get("/status")
            assert st.status_code == 200
            assert st.json()["cloud"] is False
            assert st.json()["mode"] == "standalone"

            models = client.get("/v1/models")
            assert models.status_code == 200
            assert models.json()["data"] == []

            comp = client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert comp.status_code == 503
        assert not any(m == "POST" for m, _ in local_cap["requests"])
    finally:
        local_srv.shutdown()
        local_srv.server_close()


def test_local_mode_never_probes_or_routes_cloud(monkeypatch, tmp_path):
    """`--local` (`AITHERNODE_MODE=local`) must not probe or route to cloud."""
    cloud_srv, cloud_base, cloud_cap = _start_cloud_stub(
        [{"id": "aitherzeal-35b", "object": "model", "accessible": True}]
    )
    try:
        server = _reload_server(
            monkeypatch,
            tmp_path,
            mode="local",
            cloud_url=cloud_base,
            api_key=CLOUD_KEY,
        )
        with TestClient(server.app, client=("127.0.0.1", 50013)) as client:
            st = client.get("/status")
            assert st.status_code == 200
            assert st.json()["cloud"] is False
            assert st.json()["mode"] == "standalone"
            assert client.get("/v1/models").json()["data"] == []
            assert client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            ).status_code == 503
        assert cloud_cap["requests"] == []
    finally:
        cloud_srv.shutdown()
        cloud_srv.server_close()


@pytest.mark.asyncio
async def test_doctor_uses_canonical_login_hint_and_reads_auth_json(monkeypatch, tmp_path, capsys):
    """`awnode doctor` never mentions `aithershell`, hints `awnode login`/`adk login`, and honors auth.json."""
    from awnode import cli

    aither_home = tmp_path / ".aither"
    aither_home.mkdir()
    monkeypatch.setenv("AITHER_HOME", str(aither_home))
    monkeypatch.delenv("AITHER_API_KEY", raising=False)
    for env_var in ("AITHER_URL", "AITHER_VLLM_URL", "LLAMACPP_URL", "AITHERNODE_LMSTUDIO_URL", "AITHER_CLOUD_URL"):
        monkeypatch.setenv(env_var, "http://127.0.0.1:1")

    await cli._doctor(emit_json=False, timeout=0.2)
    out = capsys.readouterr().out
    assert "aithershell" not in out.lower()
    assert "awnode login" in out
    assert "adk login" in out

    await cli._doctor(emit_json=True, timeout=0.2)
    doc = json.loads(capsys.readouterr().out)
    assert "aithershell" not in json.dumps(doc).lower()
    assert doc["checks"]["portal_token"]["status"] == "warn"
    assert "awnode login" in doc["checks"]["portal_token"]["detail"]

    # After `awnode login` / `adk login` writes auth.json, doctor should report portal_token ok.
    cli._save_auth_json("https://idp.aitherium.com", {"access_token": "tok-123", "token_type": "bearer"})
    await cli._doctor(emit_json=True, timeout=0.2)
    doc2 = json.loads(capsys.readouterr().out)
    assert doc2["checks"]["portal_token"]["status"] == "ok"


def test_no_stale_aithershell_references_in_awnode_package():
    """Guard against stale `aithershell` CLI references anywhere in `awnode/awnode/`."""
    pkg_dir = Path(__file__).resolve().parent.parent / "awnode"
    hits = []
    for py_file in sorted(pkg_dir.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8", errors="replace")
        if "aithershell" in text.lower():
            hits.append(str(py_file.relative_to(pkg_dir)))
    assert hits == [], f"stale 'aithershell' references remain in: {hits}"
