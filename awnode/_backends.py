"""Pure-stdlib helpers for backend URL resolution, self-probe guards, and timeouts.

Kept free of FastAPI/server imports so `awnode status` and other lightweight CLI
commands can inspect local backend configuration without triggering server-module
import side effects (such as creating ~/AitherShared).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urlparse

DEFAULT_AITHERCORE_URL = "http://127.0.0.1:8000"
DEFAULT_LOCAL_BRIDGE_URL = "http://127.0.0.1:8287"
DEFAULT_ELYSIUM_URL = "https://mcp.aitherium.com"
DEFAULT_NODE_PORT = 8090
DEFAULT_BACKEND_TIMEOUT = 300.0

_CLOUD_HOSTS = frozenset({
    "mcp.aitherium.com",
    "gateway.aitherium.com",
    "api.aitherium.com",
})

_BRIDGE_MODEL_PREFIXES = (
    "gemini",
    "google/",
    "google-ai-plan/",
    "antigravity/",
    "claude",
    "anthropic/",
    "openai/",
    "gpt-",
    "o1",
    "o3",
    "o4",
    "deepseek",
    "openrouter/",
)


def openai_endpoint(base: str, suffix: str) -> str:
    """Join an OpenAI-compatible base URL with a '/v1/...' suffix without doubling '/v1'."""
    clean = (base or "").strip().rstrip("/")
    sfx = suffix if suffix.startswith("/") else f"/{suffix}"
    if clean.endswith("/v1") and sfx.startswith("/v1/"):
        return f"{clean}{sfx[3:]}"
    if clean.endswith("/v1") and sfx == "/v1":
        return clean
    return f"{clean}{sfx}"


def strip_v1_suffix(url: str) -> str:
    """Strip a trailing '/v1' segment when probing a service's root '/health'."""
    clean = (url or "").strip().rstrip("/")
    return clean[:-3] if clean.endswith("/v1") else clean


def is_loopback_host(host: str) -> bool:
    """True for loopback and wildcard local bind hosts."""
    h = (host or "").strip().lower().strip("[]")
    if h in ("localhost", "::1", "0.0.0.0", "::"):
        return True
    return bool(re.match(r"^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$", h))


def endpoint_key(url: str) -> Optional[Tuple[str, str, int]]:
    """Canonical ``(scheme, host, port)`` tuple for endpoint deduplication.

    Loopback hosts (127.x.x.x, localhost, ::1, 0.0.0.0, ::) normalize to
    ``127.0.0.1`` so ``http://localhost:8000`` and ``http://127.0.0.1:8000/v1``
    deduplicate cleanly.
    """
    clean = (url or "").strip()
    if not clean:
        return None
    try:
        parsed = urlparse(clean)
    except ValueError:
        return None
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    if not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    canon_host = "127.0.0.1" if is_loopback_host(host) else host
    return (scheme, canon_host, port)


def same_endpoint(url_a: str, url_b: str) -> bool:
    """True when two URLs refer to the same ``(scheme, canonical_host, port)``."""
    ka = endpoint_key(url_a)
    kb = endpoint_key(url_b)
    return ka is not None and ka == kb


def is_self_url(url: str, listen_port: int) -> bool:
    """True when ``url`` points to a local/loopback host on ``listen_port``.

    Prevents awnode from probing or proxying to its own listening port (for
    example when ``~/.aither/config.json`` contains ``http://127.0.0.1:8090/v1``
    from ``adk bonsai-local`` while awnode itself listens on 8090).
    """
    clean = (url or "").strip()
    if not clean:
        return False
    try:
        parsed = urlparse(clean)
    except ValueError:
        return False
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if not is_loopback_host(host):
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is None:
        port = 443 if scheme == "https" else 80
    return port == int(listen_port)


def is_cloud_url(url: str, elysium_url: str = DEFAULT_ELYSIUM_URL) -> bool:
    """True when ``url`` points at Aitherium cloud / Elysium rather than a local server."""
    try:
        host = (urlparse((url or "").strip()).hostname or "").lower()
    except ValueError:
        return False
    if not host:
        return False
    if host in _CLOUD_HOSTS:
        return True
    return bool(elysium_url) and same_endpoint(url, elysium_url)


def read_config_inference_url(aither_home: Optional[Path] = None) -> str:
    """Read ``inference_url`` from ``~/.aither/config.json`` (respecting ``AITHER_HOME``)."""
    home = aither_home or Path(os.environ.get("AITHER_HOME", str(Path.home() / ".aither")))
    cfg_path = home / "config.json"
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    raw = str(data.get("inference_url") or "").strip().rstrip("/")
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
    except ValueError:
        return ""
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return ""
    return raw


def parse_timeout(raw: str, default: float = DEFAULT_BACKEND_TIMEOUT) -> float:
    """Parse a positive float timeout from an env string, falling back to ``default``."""
    text = (raw or "").strip()
    if text:
        try:
            val = float(text)
            if val > 0:
                return val
        except ValueError:
            pass
    return default


def parse_port(raw: str, default: int = DEFAULT_NODE_PORT) -> int:
    """Parse a valid TCP port from an env string, falling back to ``default``."""
    text = (raw or "").strip()
    if text:
        try:
            val = int(text)
            if 1 <= val <= 65535:
                return val
        except ValueError:
            pass
    return default


def default_local_bridge_url() -> str:
    """Resolve local-bridge (:8287) base URL from env or default."""
    raw = (
        os.environ.get("AITHER_LOCAL_BRIDGE_URL", "").strip()
        or os.environ.get("AITHERNODE_LOCAL_BRIDGE_URL", "").strip()
    )
    if raw:
        return raw.rstrip("/")
    port = parse_port(os.environ.get("AITHER_LOCAL_BRIDGE_PORT", ""), 8287)
    host = os.environ.get("AITHER_LOCAL_BRIDGE_HOST", "127.0.0.1").strip() or "127.0.0.1"
    return f"http://{host}:{port}"


def is_bridge_model(model: str) -> bool:
    """True for cloud/OAuth/Antigravity model ids routed to local-bridge (:8287) when up."""
    m = (model or "").strip().lower()
    return bool(m) and m.startswith(_BRIDGE_MODEL_PREFIXES)


def is_safe_custom_base(url: str) -> bool:
    """True for https:// anywhere, or plain http:// on loopback only."""
    try:
        parsed = urlparse((url or "").strip())
    except ValueError:
        return False
    if parsed.scheme == "https":
        return bool(parsed.hostname)
    if parsed.scheme != "http":
        return False
    host = (parsed.hostname or "").lower()
    if host in ("localhost", "::1"):
        return True
    return bool(re.match(r"^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$", host))


