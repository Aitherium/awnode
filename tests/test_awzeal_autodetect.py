"""Tests for awnode auto-detection of local awzeal-d (:10000) and OpenAI tool-call proxying."""
from __future__ import annotations

import importlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient


def _start_fake_awzeal(model_id: str = "aithercore-8b-mixed"):
    captured: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({
                    "object": "list",
                    "data": [{"id": model_id, "object": "model", "owned_by": "awzeal"}],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path == "/v1/chat/completions":
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode() or "{}")
                captured.append(req)
                if req.get("tools"):
                    msg = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call_awzeal_1",
                            "type": "function",
                            "function": {
                                "name": req["tools"][0]["function"]["name"],
                                "arguments": json.dumps({"city": "Tokyo"}),
                            },
                        }],
                    }
                    finish = "tool_calls"
                else:
                    msg = {"role": "assistant", "content": "Hello from local awzeal :10000"}
                    finish = "stop"
                body = json.dumps({
                    "id": "chatcmpl-awzeal-test",
                    "object": "chat.completion",
                    "model": req.get("model") or model_id,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 24, "completion_tokens": 11, "total_tokens": 35},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}", captured


def test_awnode_autodetects_awzeal_default_port_no_collision(monkeypatch):
    """Default AWZEAL_URL (:10000) and NODE_PORT (:8088) never collide with bonsai-local (:8090)."""
    monkeypatch.delenv("AITHER_AWZEAL_URL", raising=False)
    monkeypatch.delenv("AWZEAL_URL", raising=False)
    monkeypatch.delenv("AITHERNODE_PORT", raising=False)
    import awnode.server as srv

    importlib.reload(srv)
    assert srv.AWZEAL_URL.endswith(":10000")
    assert srv.NODE_PORT == 8088
    assert str(srv.NODE_PORT) not in srv.AWZEAL_URL


def test_awnode_autodetects_live_awzeal_and_proxies_chat_and_tools(monkeypatch):
    """Live local awzeal is auto-detected as mode='awzeal' and proxies /chat + /v1/chat/completions tools."""
    fake_srv, fake_url, captured = _start_fake_awzeal("aithercore-8b-mixed")
    try:
        monkeypatch.setenv("AITHERNODE_MODE", "auto")
        monkeypatch.setenv("AITHER_AWZEAL_URL", fake_url)
        monkeypatch.setenv("AITHER_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_VLLM_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("LLAMACPP_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHER_BONSAI_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("AITHERNODE_LMSTUDIO_URL", "http://127.0.0.1:1")
        monkeypatch.delenv("AITHERNODE_CUSTOM_BACKEND_URL", raising=False)
        monkeypatch.delenv("AITHER_API_KEY", raising=False)

        import awnode.server as srv

        importlib.reload(srv)
        client = TestClient(srv.app)

        st = client.get("/status")
        assert st.status_code == 200
        sdata = st.json()
        assert sdata["mode"] == "awzeal"
        assert sdata["awzeal"] is True

        mresp = client.get("/v1/models")
        assert mresp.status_code == 200
        mids = [m["id"] for m in mresp.json()["data"]]
        assert "aithercore-8b-mixed" in mids

        cresp = client.post("/chat", json={"message": "Hello"})
        assert cresp.status_code == 200
        cdata = cresp.json()
        assert cdata["metadata"]["via"] == "awzeal-direct"
        assert "Hello from local awzeal" in cdata["response"]

        tresp = client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    },
                }],
            },
        )
        assert tresp.status_code == 200
        tdata = tresp.json()
        choice = tdata["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert captured[-1]["model"] == "aithercore-8b-mixed"
        assert captured[-1]["tools"][0]["function"]["name"] == "get_weather"
    finally:
        fake_srv.shutdown()
        fake_srv.server_close()
