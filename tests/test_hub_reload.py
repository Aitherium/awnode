"""Unit tests for awnode.hub F52 runtime toolpacks brick and POST /reload."""

from __future__ import annotations

import json
import socket
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

import awnode.hub as hub_mod

REPO_ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_post(url: str, headers: dict[str, str], body: dict | None = None) -> tuple[int, str]:
    data = json.dumps(body or {}).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8")


def test_hub_runtime_local_bricks_registers_toolpacks() -> None:
    """RUNTIME_LOCAL_BRICKS includes toolpacks mapped to adk.pack_mcp."""
    names = [b["name"] for b in hub_mod.RUNTIME_LOCAL_BRICKS]
    assert "toolpacks" in names
    tp = next(b for b in hub_mod.RUNTIME_LOCAL_BRICKS if b["name"] == "toolpacks")
    assert tp["module"] == "adk.pack_mcp"


def test_hub_reload_endpoint_auth_and_success(tmp_path: Path, monkeypatch) -> None:
    """POST /reload enforces X-Aw-Hub-Token + rejects Origin and reloads toolpacks."""
    monkeypatch.setattr(hub_mod, "STATE_DIR", tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT / "awdk"))
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "bricks": {
                    "awdk": {"disabled": True},
                    "awsh": {"disabled": True},
                    "awgit": {"disabled": True},
                    "awnode": {"disabled": True},
                    "awm": {"disabled": True},
                    "awrise": {"disabled": True},
                }
            }
        ),
        encoding="utf-8",
    )

    class _FakeToolpacksChild:
        def __init__(self, name, argv, cwd, env, log_dir, start_timeout=90.0):
            self.name = name
            self.tools: list[dict] = []
            self.on_tools_changed = None
            self.last_used = 0.0
            self._alive = True

        def alive(self) -> bool:
            return self._alive

        def start(self) -> None:
            self.tools = []

        def stop(self) -> None:
            self._alive = False

    token = hub_mod.read_or_create_token(tmp_path)
    specs = hub_mod.brick_specs(hub_mod.load_config(cfg_path))
    hub = hub_mod.Hub(specs, tmp_path, child_factory=_FakeToolpacksChild)
    port = _free_port()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), hub_mod.make_handler(hub, token, port))
    thr = threading.Thread(target=httpd.serve_forever, daemon=True)
    thr.start()
    try:
        url = f"http://127.0.0.1:{port}/reload"

        code_unauth, _ = _http_post(url, {"Content-Type": "application/json"})
        assert code_unauth == 401

        code_origin, _ = _http_post(
            url,
            {
                "Content-Type": "application/json",
                "X-Aw-Hub-Token": token,
                "Origin": "https://evil.example",
            },
        )
        assert code_origin == 403

        code_ok, raw = _http_post(
            url,
            {
                "Content-Type": "application/json",
                "X-Aw-Hub-Token": token,
            },
            {"brick": "toolpacks"},
        )
        assert code_ok == 200, raw
        payload = json.loads(raw)
        assert payload["ok"] is True
        assert payload["reloaded"] == ["toolpacks"]
    finally:
        hub.shutdown()
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shebang script resolution")
def test_brick_argv_toolpacks_resolves_external_adk_when_in_venv_lacks_pack_mcp(
    tmp_path: Path, monkeypatch
) -> None:
    """When in-venv `adk` lacks `adk.pack_mcp`, brick_argv delegates via _resolve_adk_python."""
    fake_py = tmp_path / "python3.13"
    fake_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_py.chmod(0o755)
    fake_adk = tmp_path / "adk"
    fake_adk.write_text(f"#!{fake_py}\n", encoding="utf-8")
    fake_adk.chmod(0o755)

    orig_find_spec = hub_mod.importlib.util.find_spec

    def _fake_find_spec(name: str, package: str | None = None):
        if name == "adk":
            return object()
        if name == "adk.pack_mcp":
            return None
        return orig_find_spec(name, package)

    monkeypatch.setattr(hub_mod.importlib.util, "find_spec", _fake_find_spec)
    monkeypatch.setattr(
        hub_mod.shutil, "which", lambda cmd: str(fake_adk) if cmd == "adk" else None
    )

    tp = next(b for b in hub_mod.RUNTIME_LOCAL_BRICKS if b["name"] == "toolpacks")
    argv = hub_mod.brick_argv(tp)
    assert argv == [str(fake_py), "-m", "adk.pack_mcp"]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shebang script resolution")
def test_resolve_adk_python_handles_env_shebangs_and_flags(tmp_path: Path, monkeypatch) -> None:
    """_resolve_adk_python resolves target interpreter past #!/usr/bin/env and flags."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_py = bin_dir / "python3.13"
    fake_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_py.chmod(0o755)
    fake_adk = bin_dir / "adk"

    orig_find_spec = hub_mod.importlib.util.find_spec

    def _no_adk_find_spec(name: str, package: str | None = None):
        if name in ("adk", "adk.pack_mcp"):
            return None
        return orig_find_spec(name, package)

    def _fake_which(cmd: str) -> str | None:
        if cmd == "adk":
            return str(fake_adk)
        if cmd == "python3.13":
            return str(fake_py)
        return None

    monkeypatch.setattr(hub_mod.importlib.util, "find_spec", _no_adk_find_spec)
    monkeypatch.setattr(hub_mod.shutil, "which", _fake_which)

    for shebang in (
        "#!/usr/bin/env python3.13\n",
        "#!/usr/bin/env -S python3.13 -u\n",
        "#!/usr/bin/env -i -u HOME --chdir /tmp FOO=1 -- python3.13 -B\n",
    ):
        fake_adk.write_text(shebang, encoding="utf-8")
        fake_adk.chmod(0o755)
        resolved = hub_mod._resolve_adk_python()
        assert resolved == str(fake_py), (shebang, resolved)
        assert Path(resolved).name != "env"

    fake_adk.write_text("#!/usr/bin/env missing_nonexistent_py_999\n", encoding="utf-8")
    fake_adk.chmod(0o755)
    assert hub_mod._resolve_adk_python() is None

    fake_adk.write_text("#!/usr/bin/env\n", encoding="utf-8")
    fake_adk.chmod(0o755)
    assert hub_mod._resolve_adk_python() is None


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX ~/.local/bin shebang shadow resolution")
def test_resolve_adk_python_prefers_system_adk_over_user_local_shadow(
    tmp_path: Path, monkeypatch
) -> None:
    """GAP-12-1: ~/.local/bin/adk shadow is skipped; child env isolates PYTHONUSERBASE."""
    fake_home = tmp_path / "home"
    user_bin = fake_home / ".local" / "bin"
    sys_bin = tmp_path / "sys_bin"
    user_bin.mkdir(parents=True)
    sys_bin.mkdir(parents=True)

    user_py = tmp_path / "user_py"
    user_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    user_py.chmod(0o755)
    sys_py = tmp_path / "sys_py"
    sys_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    sys_py.chmod(0o755)

    user_adk = user_bin / "adk"
    user_adk.write_text(f"#!{user_py}\n", encoding="utf-8")
    user_adk.chmod(0o755)
    sys_adk = sys_bin / "adk"
    sys_adk.write_text(f"#!{sys_py}\n", encoding="utf-8")
    sys_adk.chmod(0o755)

    orig_find_spec = hub_mod.importlib.util.find_spec

    def _no_adk_find_spec(name: str, package: str | None = None):
        if name in ("adk", "adk.pack_mcp"):
            return None
        return orig_find_spec(name, package)

    monkeypatch.setattr(hub_mod.importlib.util, "find_spec", _no_adk_find_spec)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("PATH", f"{user_bin}:{sys_bin}")

    resolved = hub_mod._resolve_adk_python()
    assert resolved == str(sys_py), resolved

    hub = hub_mod.Hub(
        [{"name": "toolpacks", "module": "adk.pack_mcp", "args": []}],
        tmp_path / "hub",
    )
    child_env = hub._env_for({"name": "toolpacks", "module": "adk.pack_mcp"}, str(tmp_path))
    assert child_env.get("PYTHONUSERBASE") == "/nonexistent"


def test_hub_readiness_marks_zero_tool_brick_initialized(tmp_path: Path) -> None:
    """GAP-12-1: a brick returning 0 tools (like toolpacks with no packs) is marked initialized."""

    class _ZeroToolChild:
        def __init__(self, name, argv, cwd, env, log_dir, start_timeout=90.0):
            self.name = name
            self.tools: list[dict] = []
            self.on_tools_changed = None
            self.last_used = 0.0
            self._alive = True

        def alive(self) -> bool:
            return self._alive

        def start(self) -> None:
            self.tools = []

        def stop(self) -> None:
            self._alive = False

    hub = hub_mod.Hub(
        [{"name": "toolpacks", "command": "python3", "args": ["-V"]}],
        tmp_path,
        child_factory=_ZeroToolChild,
    )
    res = hub.reload("toolpacks")
    assert res["ok"] is True, res
    rd = hub.readiness()["toolpacks"]
    assert rd["initialized"] is True, rd
    assert rd["why"] == "", rd


def test_hub_mcp_rejects_non_dict_params_with_invalid_params_32602(
    tmp_path: Path, monkeypatch
) -> None:
    """GAP-12-2: awnode.hub returns JSON-RPC -32602 (not -32603) on non-dict params."""
    monkeypatch.setattr(hub_mod, "STATE_DIR", tmp_path)
    token = hub_mod.read_or_create_token(tmp_path)
    hub = hub_mod.Hub([], tmp_path)
    port = _free_port()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), hub_mod.make_handler(hub, token, port))
    thr = threading.Thread(target=httpd.serve_forever, daemon=True)
    thr.start()
    try:
        url = f"http://127.0.0.1:{port}/mcp"
        headers = {
            "Content-Type": "application/json",
            "X-Aw-Hub-Token": token,
        }
        for method in ("initialize", "tools/call", "ping"):
            for bad_params in ([1, 2], "bad", 123, True):
                code, raw = _http_post(
                    url,
                    headers,
                    {"jsonrpc": "2.0", "id": 11, "method": method, "params": bad_params},
                )
                assert code == 200, (method, bad_params, code, raw)
                resp = json.loads(raw)
                assert resp["error"]["code"] == -32602, (method, bad_params, resp)

        code_bad_name, raw_bad_name = _http_post(
            url,
            headers,
            {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": ["bad"]}},
        )
        assert code_bad_name == 200
        assert json.loads(raw_bad_name)["error"]["code"] == -32602

        code_null, raw_null = _http_post(
            url,
            headers,
            {"jsonrpc": "2.0", "id": 13, "method": "initialize", "params": None},
        )
        assert code_null == 200
        assert "result" in json.loads(raw_null)
    finally:
        hub.shutdown()
        httpd.shutdown()
        httpd.server_close()
