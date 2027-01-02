"""The operator's own OpenAI-compatible backend (`custom_backend`).

Three properties, and the third is the one that needs a test rather than a review:

 1. A configured backend that PROBES OK becomes the mode and wins the routing. A
    configured one that does not probe must NOT — awnode's own rule is that only a 200
    on `/v1/models` proves an OpenAI-compatible server, and the measured cost of the
    looser `/health` rule was media-forge on :8200 being picked as "llama.cpp" and
    404'ing every chat.
 2. The user's key is sent to the user's host and to NOTHING else. Keyed on an exact
    base match, so a turn that fell through to vLLM or llama.cpp cannot pick it up.
 3. The key never appears in a log record, a response body, or the startup banner.
    Asserted by capturing logging and scanning every emitted surface for the value —
    a review can miss a `%s` of a dict; this cannot.

No real credential is used anywhere in this file: the sentinel below is a fixed string
chosen so a grep for it finds only this test.
"""

import importlib
import json
import logging

import pytest
from fastapi.testclient import TestClient

SENTINEL = "sentinel-not-a-real-key-0000"


def _stub_probe(server, ok_urls):
    """Replace the network probe with a set-membership test."""
    async def fake_probe(url, path="/health"):
        return url.rstrip("/") in {u.rstrip("/") for u in ok_urls}
    server._probe = fake_probe

    async def fake_probe_openai(url):
        return await fake_probe(url, "/v1/models")
    server._probe_openai = fake_probe_openai


@pytest.fixture()
def server(monkeypatch, tmp_path):
    """A fresh `awnode.server` with an isolated AITHER_HOME and no env seed."""
    monkeypatch.setenv("AITHER_HOME", str(tmp_path))
    monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_URL", raising=False)
    monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_MODEL", raising=False)
    monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_API_KEY", raising=False)
    import awnode.sync as sync_mod
    importlib.reload(sync_mod)
    import awnode.server as server_mod
    importlib.reload(server_mod)
    # NO NETWORK, BY DEFAULT. `TestClient(app)` runs the lifespan, which calls
    # `_state.refresh()`, which probes six URLs — one of them `https://mcp.aitherium.com`.
    # Left real, this suite took 140 s and its result depended on whether the box had
    # internet. A test that is slow AND environment-dependent gets marked skip rather
    # than fixed, so the default here is "nothing answers" and each test opts in.
    _stub_probe(server_mod, [])
    yield server_mod
    server_mod._CUSTOM.update({"base_url": "", "model": "", "api_key": ""})


# ── 1. probe decides ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_probe_ok_makes_custom_the_mode_and_the_route(server):
    server._CUSTOM.update({"base_url": "https://api.example.invalid", "model": "m1",
                           "api_key": SENTINEL})
    _stub_probe(server, ["https://api.example.invalid", server.LLAMACPP_URL])
    await server._state.refresh()

    assert server._state.custom is True
    assert server._state.mode == "custom"
    assert server._openai_backend_for("anything") == "https://api.example.invalid"
    # ...including a model name it does not serve: the id is rewritten, never 404'd.
    assert await server._resolve_backend_model(
        "https://api.example.invalid", "bonsai-27b") == "m1"


@pytest.mark.asyncio
async def test_probe_fails_so_the_ladder_falls_to_the_next_rung(server):
    server._CUSTOM.update({"base_url": "https://api.example.invalid", "model": "m1",
                           "api_key": SENTINEL})
    # The custom URL is configured and does NOT answer /v1/models; llama.cpp does.
    _stub_probe(server, [server.LLAMACPP_URL])
    await server._state.refresh()

    assert server._state.custom is False
    assert server._state.mode == "llamacpp"
    assert server._openai_backend_for("anything") == server.LLAMACPP_URL


@pytest.mark.asyncio
async def test_no_custom_configured_changes_nothing(server):
    _stub_probe(server, [server.LLAMACPP_URL])
    await server._state.refresh()
    assert server._state.custom is False
    assert server._state.mode == "llamacpp"


# ── 2. the key goes to exactly one host ─────────────────────────────────────

def test_auth_header_only_for_the_configured_base(server):
    server._CUSTOM.update({"base_url": "https://api.example.invalid", "model": "",
                           "api_key": SENTINEL})
    assert server._custom_auth_headers("https://api.example.invalid") == {
        "Authorization": f"Bearer {SENTINEL}"
    }
    # trailing-slash variants are the same host
    assert server._custom_auth_headers("https://api.example.invalid/")["Authorization"]
    # every other backend gets NOTHING
    for other in (server.LLAMACPP_URL, server.VLLM_URL, server.BONSAI_URL,
                  "https://api.example.invalid.evil", ""):
        assert server._custom_auth_headers(other) == {}


def test_no_key_configured_means_no_header(server):
    server._CUSTOM.update({"base_url": "https://api.example.invalid", "model": "",
                           "api_key": ""})
    assert server._custom_auth_headers("https://api.example.invalid") == {}


# ── 3. origin guard ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("url,ok", [
    ("https://api.openai.com", True),
    ("https://llm.example.invalid:8443/v1", True),
    ("http://127.0.0.1:1234", True),
    ("http://127.5.0.9:1234", True),
    ("http://localhost:8080/v1", True),
    ("http://[::1]:8080", True),
    ("http://192.168.1.5:8000", False),
    ("http://10.0.0.4/v1", False),
    ("http://api.openai.com", False),
    ("file:///models", False),
    ("", False),
])
def test_is_safe_custom_base(server, url, ok):
    assert server._is_safe_custom_base(url) is ok


def _auth_headers(server) -> dict:
    """Return Bearer headers using the node's local 0600 owner token."""
    return {"Authorization": f"Bearer {server._get_or_create_node_token()}"}


def test_put_config_refuses_a_plain_http_lan_backend(server):
    with TestClient(server.app) as client:
        r = client.put("/config", headers=_auth_headers(server), json={"custom_backend": {
            "base_url": "http://192.168.1.5:8000", "api_key": SENTINEL}})
    assert r.status_code == 400
    assert "unencrypted" in r.text
    # And it was refused BEFORE storage: nothing was kept.
    assert server._CUSTOM["api_key"] == ""


# ── 4. the key is never echoed, logged, or persisted world-readably ─────────

def test_put_config_never_echoes_the_key(server, caplog):
    caplog.set_level(logging.DEBUG)
    with TestClient(server.app) as client:
        r = client.put("/config", headers=_auth_headers(server), json={"custom_backend": {
            "base_url": "https://api.example.invalid",
            "model": "m1",
            "api_key": SENTINEL,
        }})
        assert r.status_code == 200, r.text
        assert SENTINEL not in r.text
        summary = r.json()["config"]["custom_backend"]
        assert summary == {"base_url": "https://api.example.invalid",
                           "model": "m1", "has_api_key": True}

        got = client.get("/config")
        assert SENTINEL not in got.text
        assert got.json()["workspace"]["custom_backend"]["has_api_key"] is True

    # NOT ONE log record may carry it — including the "custom backend updated" line.
    for rec in caplog.records:
        assert SENTINEL not in rec.getMessage()


def test_a_model_only_update_does_not_wipe_the_key(server):
    with TestClient(server.app) as client:
        client.put("/config", headers=_auth_headers(server), json={"custom_backend": {
            "base_url": "https://api.example.invalid", "api_key": SENTINEL}})
        assert server._CUSTOM["api_key"] == SENTINEL
        # `api_key: None` means "leave it alone" — a settings form saving the model
        # must not silently log you out of your own backend.
        client.put("/config", headers=_auth_headers(server), json={"custom_backend": {
            "base_url": "https://api.example.invalid", "model": "m2"}})
        assert server._CUSTOM["api_key"] == SENTINEL
        assert server._CUSTOM["model"] == "m2"


def test_clearing_the_url_forgets_the_key(server):
    with TestClient(server.app) as client:
        client.put("/config", headers=_auth_headers(server), json={"custom_backend": {
            "base_url": "https://api.example.invalid", "api_key": SENTINEL}})
        client.put(
            "/config",
            headers=_auth_headers(server),
            json={"custom_backend": {"base_url": ""}},
        )
    assert server._CUSTOM == {"base_url": "", "model": "", "api_key": ""}


def test_state_file_holds_the_key_only_at_mode_0600(server, tmp_path):
    import os
    import stat
    with TestClient(server.app) as client:
        client.put("/config", headers=_auth_headers(server), json={"custom_backend": {
            "base_url": "https://api.example.invalid", "api_key": SENTINEL}})

    state = tmp_path / "sync_state.json"
    assert state.exists()
    data = json.loads(state.read_text())
    assert data["custom_backend"]["api_key"] == SENTINEL
    if os.name != "nt":
        # The same file has ALWAYS held `tenant_scoped_token`; it was world-readable
        # until this change. Windows ignores POSIX modes, so the assertion is scoped.
        assert stat.S_IMODE(state.stat().st_mode) == 0o600


def test_a_restart_restores_the_backend_from_disk(server, monkeypatch, tmp_path):
    with TestClient(server.app) as client:
        client.put("/config", headers=_auth_headers(server), json={"custom_backend": {
            "base_url": "https://api.example.invalid", "model": "m1",
            "api_key": SENTINEL}})

    server._CUSTOM.update({"base_url": "", "model": "", "api_key": ""})
    server._seed_custom_from_disk()
    assert server._CUSTOM["base_url"] == "https://api.example.invalid"
    assert server._CUSTOM["model"] == "m1"
    assert server._CUSTOM["api_key"] == SENTINEL


def _start_openai_stub(model_ids, reply_text="hello-from-custom", chat_status=200):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    captured = {"auth": [], "paths": []}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):  # noqa: N802
            captured["paths"].append(("GET", self.path))
            captured["auth"].append(self.headers.get("Authorization", ""))
            if self.path == "/v1/models":
                body = json.dumps(
                    {"object": "list", "data": [{"id": m, "object": "model"} for m in model_ids]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            captured["paths"].append(("POST", self.path, json.loads(raw)))
            captured["auth"].append(self.headers.get("Authorization", ""))
            if chat_status >= 400:
                body = json.dumps({"error": "upstream boom"}).encode("utf-8")
                self.send_response(chat_status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            req_data = json.loads(raw)
            body = json.dumps(
                {
                    "id": "chatcmpl-custom",
                    "model": req_data.get("model", "custom-model"),
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": reply_text}}
                    ],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", captured


def test_custom_mode_post_chat_and_v1_models(server, monkeypatch, caplog):
    """In mode='custom', POST /chat routes to _CUSTOM['base_url'] and /v1/models lists it."""
    import httpx

    caplog.set_level(logging.DEBUG)
    srv, base, captured = _start_openai_stub(["my-custom-70b"])
    try:
        async def _real_probe_openai(url):
            if url.rstrip("/") != base:
                return False
            async with httpx.AsyncClient(timeout=2.0) as c:
                r = await c.get(f"{base}/v1/models")
                return r.status_code == 200

        async def _no_health(url, path="/health"):
            return False

        monkeypatch.setattr(server, "_probe", _no_health)
        monkeypatch.setattr(server, "_probe_openai", _real_probe_openai)
        monkeypatch.setattr(server, "_get_memory", lambda: None)

        with TestClient(server.app, client=("127.0.0.1", 50000)) as client:
            put = client.put(
                "/config",
                headers=_auth_headers(server),
                json={
                    "custom_backend": {
                        "base_url": base,
                        "model": "my-custom-70b",
                        "api_key": SENTINEL,
                    }
                },
            )
            assert put.status_code == 200, put.text
            assert put.json()["backend_mode"] == "custom"

            st = client.get("/status")
            assert st.status_code == 200
            assert st.json()["mode"] == "custom" and st.json()["custom"] is True

            chat = client.post("/chat", json={"message": "hello custom"})
            assert chat.status_code == 200, chat.text
            body = chat.json()
            assert body["response"] == "hello-from-custom"
            assert body["model_used"] == "my-custom-70b"
            assert body["metadata"]["via"] == "custom-direct"
            assert SENTINEL not in chat.text

            models = client.get("/v1/models")
            assert models.status_code == 200, models.text
            ids = [m["id"] for m in models.json()["data"]]
            assert "my-custom-70b" in ids
            assert any(
                m["id"] == "my-custom-70b" and m["owned_by"] == "custom"
                for m in models.json()["data"]
            )
            assert f"Bearer {SENTINEL}" in captured["auth"]
            for rec in caplog.records:
                assert SENTINEL not in rec.getMessage()
    finally:
        srv.shutdown()
        srv.server_close()


def test_custom_mode_post_chat_upstream_error_and_models_fallback(server, monkeypatch):
    """Custom HTTP errors return 502 (not 500); empty /v1/models falls back to config model."""
    import httpx

    srv, base, _ = _start_openai_stub([], chat_status=503)
    try:
        async def _real_probe_openai(url):
            if url.rstrip("/") != base:
                return False
            async with httpx.AsyncClient(timeout=2.0) as c:
                r = await c.get(f"{base}/v1/models")
                return r.status_code == 200

        async def _no_health(url, path="/health"):
            return False

        monkeypatch.setattr(server, "_probe", _no_health)
        monkeypatch.setattr(server, "_probe_openai", _real_probe_openai)
        monkeypatch.setattr(server, "_get_memory", lambda: None)

        with TestClient(server.app, client=("127.0.0.1", 50000)) as client:
            put = client.put(
                "/config",
                headers=_auth_headers(server),
                json={
                    "custom_backend": {
                        "base_url": base,
                        "model": "fallback-custom-model",
                        "api_key": SENTINEL,
                    }
                },
            )
            assert put.status_code == 200

            models = client.get("/v1/models")
            assert models.status_code == 200
            assert models.json()["data"] == [
                {"id": "fallback-custom-model", "object": "model", "owned_by": "custom"}
            ]

            chat = client.post("/chat", json={"message": "hi"})
            assert chat.status_code == 502
            assert SENTINEL not in chat.text
    finally:
        srv.shutdown()
        srv.server_close()


def test_custom_auth_headers_with_v1_suffix(server):
    """_custom_auth_headers matches cleanly when base_url ends with /v1 (and /v1/)."""
    v1_base = "https://api.example.invalid/v1"
    server._CUSTOM.update({"base_url": v1_base, "model": "m1", "api_key": SENTINEL})
    assert server._custom_auth_headers(v1_base) == {"Authorization": f"Bearer {SENTINEL}"}
    assert server._custom_auth_headers(v1_base + "/") == {"Authorization": f"Bearer {SENTINEL}"}
    assert server._custom_auth_headers("https://api.example.invalid.evil/v1") == {}
    assert server._custom_auth_headers(server.LLAMACPP_URL) == {}


def test_custom_backend_v1_suffix_and_auth_gated_probe(server, monkeypatch):
    """GAP-14-1 & GAP-14-2: /v1-suffixed base_url + 401 /v1/models work with real _probe_openai."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    captured = {"paths": [], "auth": []}

    class _AuthOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _check_auth(self) -> bool:
            auth = self.headers.get("Authorization", "")
            captured["auth"].append(auth)
            if auth != f"Bearer {SENTINEL}":
                body = json.dumps({"error": "unauthorized"}).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return False
            return True

        def do_GET(self):  # noqa: N802
            captured["paths"].append(("GET", self.path))
            if not self._check_auth():
                return
            if self.path == "/v1/models":
                body = json.dumps(
                    {"object": "list", "data": [{"id": "priv-v1-model", "object": "model"}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):  # noqa: N802
            captured["paths"].append(("POST", self.path))
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/v1/chat/completions":
                if raw.get("stream"):
                    chunk = json.dumps(
                        {
                            "id": "chatcmpl-stream",
                            "model": raw.get("model", "priv-v1-model"),
                            "choices": [{"index": 0, "delta": {"content": "stream-ok"}}],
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
                        "id": "chatcmpl-auth",
                        "model": raw.get("model", "priv-v1-model"),
                        "choices": [
                            {"index": 0, "message": {"role": "assistant", "content": "auth-v1-ok"}}
                        ],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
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

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _AuthOpenAIHandler)
    base_v1 = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        # Restore real _probe / _probe_openai, but point other local backends at unused port 1
        # so refresh() never hits external network.
        importlib.reload(server)
        for attr in ("GENESIS_URL", "AWZEAL_URL", "VLLM_URL", "LLAMACPP_URL", "BONSAI_URL", "LMSTUDIO_URL"):
            monkeypatch.setattr(server, attr, "http://127.0.0.1:1")
        monkeypatch.setattr(server, "API_KEY", "")
        monkeypatch.setattr(server, "_get_memory", lambda: None)

        with TestClient(server.app, client=("127.0.0.1", 50001)) as client:
            put = client.put(
                "/config",
                headers=_auth_headers(server),
                json={
                    "custom_backend": {
                        "base_url": base_v1,
                        "model": "priv-v1-model",
                        "api_key": SENTINEL,
                    }
                },
            )
            assert put.status_code == 200, put.text
            assert put.json()["backend_mode"] == "custom", put.json()
            assert SENTINEL not in put.text

            st = client.get("/status")
            assert st.status_code == 200
            assert st.json()["mode"] == "custom" and st.json()["custom"] is True

            models = client.get("/v1/models")
            assert models.status_code == 200
            assert any(m["id"] == "priv-v1-model" for m in models.json()["data"])

            chat = client.post("/chat", json={"message": "hi"})
            assert chat.status_code == 200, chat.text
            assert chat.json()["response"] == "auth-v1-ok"
            assert chat.json()["metadata"]["via"] == "custom-direct"

            comp = client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert comp.status_code == 200, comp.text
            assert comp.json()["choices"][0]["message"]["content"] == "auth-v1-ok"

            comp_stream = client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert comp_stream.status_code == 200, comp_stream.text
            assert "stream-ok" in comp_stream.text

        assert captured["paths"], "expected upstream requests"
        assert all("/v1/v1" not in p for _, p in captured["paths"]), captured["paths"]
        assert all(p in ("/v1/models", "/v1/chat/completions") for _, p in captured["paths"])
        assert all(a == f"Bearer {SENTINEL}" for a in captured["auth"]), captured["auth"]
    finally:
        srv.shutdown()
        srv.server_close()
