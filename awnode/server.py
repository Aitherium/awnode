"""
awnode Standalone Server
=============================

Lightweight FastAPI server that provides:
1. Chat proxy (Genesis, or a local OpenAI-compatible llama.cpp/vLLM backend)
2. MCP tools (filesystem, git, code search — local only)
3. Health/status endpoint
4. Cloud registration (optional)

This is the STANDALONE version — runs without Docker, without Genesis.
When Genesis is available, it proxies. When not, it falls back to local.
"""

import asyncio
import inspect
import json
import os
import re
import logging
import uuid
from typing import Any, Dict, List, Optional
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from awnode import __version__
from awnode import aithernet_presence
from awnode._backends import (
    DEFAULT_AITHERCORE_URL,
    DEFAULT_BACKEND_TIMEOUT,
    default_local_bridge_url as _default_local_bridge_url,
    is_bridge_model as _is_bridge_model,
    is_cloud_url as _is_cloud_url,
    is_self_url as _is_self_url_on_port,
    openai_endpoint as _openai_endpoint,
    parse_port as _parse_port,
    parse_timeout as _parse_backend_timeout,
    read_config_inference_url as _read_config_inference_url,
    same_endpoint as _same_endpoint,
    strip_v1_suffix as _strip_v1_suffix,
)
from awnode.sync import get_sync_client, API_KEY as SYNC_API_KEY
from awnode.license import get_license_manager
from awnode.proxy import router as proxy_router

logger = logging.getLogger("awnode")

# ── Configuration ───────────────────────────────────────────────────

GENESIS_URL = os.environ.get("AITHER_URL", "http://localhost:8001")
VLLM_URL = os.environ.get("AITHER_VLLM_URL", os.environ.get("VLLM_URL", "http://localhost:8120"))
# AitherCore / AitherBits local container (`ghcr.io/aitherium/aithercore:cpu` or
# `:latest`) exposes OpenAI-compatible `/v1/models` and `/v1/chat/completions` on :8000.
AITHERCORE_URL = os.environ.get(
    "AITHERCORE_URL",
    os.environ.get("AITHERNODE_AITHERCORE_URL", DEFAULT_AITHERCORE_URL),
)
LLAMACPP_URL = os.environ.get("LLAMACPP_URL", "http://localhost:8200")
# Bonsai-27B llama.cpp server (PrismML fork). Host-published port of the
# in-fleet Bonsai serving container is 8092; standalone installs can point this
# anywhere an OpenAI-compatible llama.cpp server listens.
BONSAI_URL = os.environ.get("AITHER_BONSAI_URL", "http://localhost:8092")
BONSAI_MODEL = os.environ.get("AITHER_BONSAI_MODEL", "bonsai-27b")
# LM Studio's local server is OpenAI-compatible (`/v1/models`, `/v1/chat/completions`)
# and listens on :1234 by default. Probed by the same `/v1/models == 200` rule as
# vLLM/llama.cpp, so an unrelated service on :1234 is never mistaken for it.
LMSTUDIO_URL = os.environ.get("AITHERNODE_LMSTUDIO_URL", os.environ.get("LMSTUDIO_URL", "http://127.0.0.1:1234"))
# Local Antigravity / Google AI Ultra OAuth multi-protocol bridge (:8287).
LOCAL_BRIDGE_URL = _default_local_bridge_url()
# ── BRING YOUR OWN BACKEND ───────────────────────────────────────────
# Any OpenAI-compatible server the OPERATOR configured: their OpenAI account, a
# Together/Fireworks endpoint, a vLLM on another box. Until now awnode's backend
# ladder was a closed enum of six things we ship, so a node owner who already pays
# for inference had no way to make this node use it — and the browser's `local`
# rung, which is just this node, inherited that limitation.
#
# Seeded from the environment and overridable at runtime by `PUT /config`
# (`custom_backend`), which is how the browser's backend picker pushes the same
# choice down here. The API KEY IS NEVER LOGGED: `_custom_summary()` is the only
# thing allowed near a log line or an HTTP response, and it emits a shape, not a value.
CUSTOM_BACKEND_URL = os.environ.get("AITHERNODE_CUSTOM_BACKEND_URL", "")
CUSTOM_BACKEND_MODEL = os.environ.get("AITHERNODE_CUSTOM_BACKEND_MODEL", "")
CUSTOM_BACKEND_API_KEY = os.environ.get("AITHERNODE_CUSTOM_BACKEND_API_KEY", "")
ELYSIUM_URL = os.environ.get("AITHER_CLOUD_URL", "https://mcp.aitherium.com")
NODE_PORT = int(os.environ.get("AITHERNODE_PORT", "8090"))
NODE_BIND_HOST = os.environ.get("AITHERNODE_BIND_HOST", "127.0.0.1")
API_KEY = os.environ.get("AITHER_API_KEY", "")
MODE = os.environ.get("AITHERNODE_MODE", "auto")  # auto, local, cloud, standalone
VLLM_MODEL = os.environ.get("VLLM_SERVED_MODEL", os.environ.get("AITHER_DEFAULT_MODEL", ""))
# Upstream chat/inference read timeout (seconds). 4-vCPU local CPU models regularly
# take >120s on agent turns; align with proxy.py and /v1/chat/completions (300s default).
BACKEND_TIMEOUT = _parse_backend_timeout(
    os.environ.get("AITHERNODE_BACKEND_TIMEOUT", ""), DEFAULT_BACKEND_TIMEOUT
)

# Trusted proxies for /chat remote-auth: only consult X-Forwarded-For when the
# DIRECT peer is one of these IPs (default empty = never trust XFF). Prevents a
# non-browser client from spoofing a loopback IP to bypass the Bearer gate.
TRUSTED_PROXIES = {
    ip.strip()
    for ip in os.environ.get("AITHERNODE_TRUSTED_PROXIES", "").split(",")
    if ip.strip()
}

# ── Filesystem root for read-only MCP tools ──────────────────────────────
# Default to a dedicated shared folder that does NOT contain sensitive files.
# Users can override with AITHERNODE_FS_ROOT environment variable.
def _get_default_fs_root() -> Path:
    """Determine the default filesystem root for MCP tools.

    Default: ~/AitherShared (created if absent)
    Never defaults to home, /, or dirs with typical secrets.
    """
    aither_shared = Path.home() / "AitherShared"
    if not aither_shared.exists():
        try:
            aither_shared.mkdir(parents=True, exist_ok=True)
            # Create a README explaining the purpose of this folder
            readme = aither_shared / "README.txt"
            if not readme.exists():
                readme.write_text(
                    "AitherShared\n"
                    "============\n\n"
                    "Files in this directory are readable by agents connected from aitherium.com.\n"
                    "This is a dedicated shared folder intended for non-sensitive data.\n"
                    "Do NOT place secrets (.ssh, .aws, credentials, etc.) here.\n"
                )
        except Exception as e:
            logger.warning(f"Failed to create default AitherShared directory: {e}")
    return aither_shared

AITHERNODE_FS_ROOT = Path(os.environ.get("AITHERNODE_FS_ROOT", str(_get_default_fs_root())))


# ── Backend detection ───────────────────────────────────────────────

def _effective_node_port() -> int:
    """Active listening port for self-probe avoidance."""
    raw = os.environ.get("AITHERNODE_PORT", "").strip()
    if raw:
        return _parse_port(raw, NODE_PORT)
    return NODE_PORT


def _is_self_url(url: str) -> bool:
    """True if `url` points to awnode's own listening port on loopback."""
    return _is_self_url_on_port(url, _effective_node_port())


def _backend_timeout() -> float:
    """Effective upstream inference timeout (seconds); reads AITHERNODE_BACKEND_TIMEOUT dynamically."""
    raw = os.environ.get("AITHERNODE_BACKEND_TIMEOUT", "").strip()
    if raw:
        return _parse_backend_timeout(raw, BACKEND_TIMEOUT)
    return BACKEND_TIMEOUT


def _configured_inference_url() -> str:
    """Return `~/.aither/config.json`'s `inference_url` when distinct, non-self, and non-cloud."""
    raw = _read_config_inference_url()
    if not raw:
        return ""
    if _is_self_url(raw) or _is_cloud_url(raw, ELYSIUM_URL):
        return ""
    if _CUSTOM["base_url"] and _same_endpoint(raw, _CUSTOM["base_url"]):
        return ""
    for builtin in (
        VLLM_URL,
        AITHERCORE_URL,
        LLAMACPP_URL,
        BONSAI_URL,
        LMSTUDIO_URL,
        LOCAL_BRIDGE_URL,
    ):
        if _same_endpoint(raw, builtin):
            return ""
    return raw


async def _probe(
    url: str, path: str = "/health", headers: Optional[Dict[str, str]] = None
) -> bool:
    """Quick health probe."""
    try:
        import httpx
        async with httpx.AsyncClient(timeout=3.0) as c:
            r = await c.get(f"{url.rstrip('/')}{path}", headers=headers or None)
            return r.status_code == 200
    except Exception:
        return False


_DEFAULT_PROBE = _probe


async def _probe_accepts_auth_challenge(url: str, path: str) -> bool:
    """True when an auth-gated OpenAI-compatible cloud endpoint answers 200/401/403.

    Used ONLY for an operator-configured custom backend (`AITHERNODE_CUSTOM_BACKEND_URL`
    or `PUT /config`) when no server-stored API key is configured, so callers can
    forward their own cloud API key or Google AI Ultra OAuth bearer per request.
    """
    try:
        import httpx
        async with httpx.AsyncClient(timeout=3.0) as c:
            r = await c.get(f"{url.rstrip('/')}{path}")
            return r.status_code in (200, 401, 403)
    except Exception:
        return False


async def _probe_openai(url: str) -> bool:
    """Probe an inference backend via /v1/models — NOT /health.

    A bare /health check misclassifies arbitrary co-resident services as
    LLM backends (live-found: media-forge on :8200 answered /health and got
    picked as 'llama.cpp', then 404'd every chat). Only a 200 on /v1/models
    proves an OpenAI-compatible server.
    """
    clean = (url or "").strip().rstrip("/")
    if not clean:
        return False
    target = _openai_endpoint(clean, "/v1/models")
    path = target[len(clean):] if target.startswith(clean) else "/v1/models"
    hdrs = _custom_auth_headers(clean)
    if hdrs and "headers" in inspect.signature(_probe).parameters:
        return await _probe(clean, path, headers=hdrs)
    if await _probe(clean, path):
        return True
    if (
        _CUSTOM["base_url"]
        and clean == _CUSTOM["base_url"].rstrip("/")
        and not _CUSTOM["api_key"]
        and _probe is _DEFAULT_PROBE
    ):
        return await _probe_accepts_auth_challenge(clean, path)
    return False


async def _probe_local_openai(url: str) -> bool:
    """Probe a local OpenAI-compatible backend while refusing to self-probe awnode's port."""
    if not url or _is_self_url(url):
        return False
    return await _probe_openai(url)


# The live custom-backend config. A module-level dict rather than a BackendState
# attribute because it holds a SECRET: keeping it in one named place makes "what can
# reach the key" a question with a grep-able answer.
_CUSTOM: Dict[str, str] = {
    "base_url": CUSTOM_BACKEND_URL.rstrip("/"),
    "model": CUSTOM_BACKEND_MODEL,
    "api_key": CUSTOM_BACKEND_API_KEY,
}


def _custom_summary() -> Dict[str, Any]:
    """The ONLY representation of the custom backend allowed into a log or a response.

    Never the key. `has_api_key` is the whole truth a caller needs — "is one set" is
    actionable, the value is not, and a key in a log is a key in a backup, a support
    bundle and a screenshot. Same rule the platform applies to every other secret.
    """
    return {
        "base_url": _CUSTOM["base_url"],
        "model": _CUSTOM["model"],
        "has_api_key": bool(_CUSTOM["api_key"]),
    }


def _is_safe_custom_base(url: str) -> bool:
    """https anywhere, plain http only to this machine.

    The mirror of `isAllowedCustomOrigin` in AitherVeil's `resolve-node-endpoint.ts`,
    and asserted by the same reasoning: the credential travelling to this URL belongs to
    the node's owner, so the question is not "is this host ours" but "can this key be
    read off the wire". A LAN IP is the trap — it feels local and is not encrypted.
    """
    try:
        parsed = urlparse(url)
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


def _custom_auth_headers(base: str) -> Dict[str, str]:
    """The user's key, and ONLY for the user's own host.

    Keyed on an exact base match rather than "is a custom backend configured", so a
    turn that routed to vLLM or llama.cpp can never pick up the key on its way out. That
    is the same failure shape as sending a platform bearer to a non-allowlisted origin,
    one direction over.
    """
    if not base or not _CUSTOM["base_url"]:
        return {}
    if base.rstrip("/") != _CUSTOM["base_url"].rstrip("/"):
        return {}
    key = _CUSTOM["api_key"]
    return {"Authorization": f"Bearer {key}"} if key else {}


def _is_node_auth_token(auth_header: str) -> bool:
    """True when `auth_header` carries one of THIS node's own auth secrets.

    Those credentials authenticate a caller TO awnode (enrolled bearer token,
    AWNODE_API_KEY, AITHER_MCP_KEY) and must NEVER be forwarded upstream to a
    third-party cloud API.
    """
    import hmac

    raw = (auth_header or "").strip()
    token = raw[7:].strip() if raw.lower().startswith("bearer ") else raw
    if not token:
        return False
    for secret in (
        _get_enrolled_bearer_token(),
        os.environ.get("AWNODE_API_KEY", "").strip(),
        os.environ.get("AITHER_MCP_KEY", "").strip(),
    ):
        if secret and hmac.compare_digest(token.encode(), secret.encode()):
            return True
    return False


def _upstream_auth_headers(
    base: str, caller_authorization: Optional[str] = None
) -> Dict[str, str]:
    """Auth headers for an upstream inference call.

    - Operator's custom backend (`_CUSTOM['base_url']`):
      * Uses `_CUSTOM['api_key']` when configured on the node (never sent elsewhere).
      * When `_CUSTOM['api_key']` is unset, preserves the caller's `Authorization`
        header (cloud API key or Google AI Ultra OAuth bearer) ONLY if `base` passes
        `_is_safe_custom_base` and the token is not one of this node's own secrets.
    - Elysium cloud backend: sends `API_KEY` when set, and omits `Authorization`
      entirely for anonymous free-tier requests.
    - All local backends: no auth headers.
    """
    hdrs = _custom_auth_headers(base)
    if hdrs:
        return hdrs
    if (
        base
        and _CUSTOM["base_url"]
        and base.rstrip("/") == _CUSTOM["base_url"].rstrip("/")
        and not _CUSTOM["api_key"]
        and _is_safe_custom_base(base)
    ):
        auth = (caller_authorization or "").strip()
        if auth and not _is_node_auth_token(auth):
            return {"Authorization": auth}
    if base and ELYSIUM_URL and _strip_v1_suffix(base) == _strip_v1_suffix(ELYSIUM_URL):
        return {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
    return {}


class BackendState:
    """Tracks which backends are available."""
    genesis: bool = False
    vllm: bool = False
    aithercore: bool = False
    llamacpp: bool = False
    bonsai: bool = False
    lmstudio: bool = False
    local_bridge: bool = False
    config_inference: bool = False
    config_inference_url: str = ""
    cloud: bool = False
    custom: bool = False
    mode: str = "standalone"

    async def refresh(self):
        # The custom backend is probed by the SAME rule as every other OpenAI-compatible
        # one (`/v1/models == 200`, never `/health`) — a configured URL that does not
        # answer must not be reported as a backend, or the node advertises a rung that
        # 503s every turn.
        self.custom = (
            bool(_CUSTOM["base_url"])
            and not _is_self_url(_CUSTOM["base_url"])
            and await _probe_openai(_CUSTOM["base_url"])
        )
        self.genesis = (not _is_self_url(GENESIS_URL)) and await _probe(GENESIS_URL)
        self.vllm = await _probe_local_openai(VLLM_URL)
        self.aithercore = await _probe_local_openai(AITHERCORE_URL)
        self.llamacpp = await _probe_local_openai(LLAMACPP_URL)
        self.bonsai = await _probe_local_openai(BONSAI_URL)
        self.lmstudio = await _probe_local_openai(LMSTUDIO_URL)
        self.local_bridge = await _probe_local_openai(LOCAL_BRIDGE_URL)
        cfg_url = _configured_inference_url()
        self.config_inference_url = cfg_url
        self.config_inference = bool(cfg_url) and await _probe_local_openai(cfg_url)

        has_local_or_custom = (
            self.custom
            or self.genesis
            or self.vllm
            or self.aithercore
            or self.llamacpp
            or self.bonsai
            or self.lmstudio
            or self.local_bridge
            or self.config_inference
        )
        # Elysium serves anonymous free-tier inference at /v1 even without AITHER_API_KEY.
        # Probe it when cloud is explicitly requested, when an API key is configured,
        # or as an auto-fallback when no local/custom backend answered (never in --local).
        if MODE == "local":
            self.cloud = False
        elif MODE == "cloud" or API_KEY or not has_local_or_custom:
            self.cloud = await _probe(_strip_v1_suffix(ELYSIUM_URL))
        else:
            self.cloud = False

        # A backend the OPERATOR configured outranks everything we auto-detect, in
        # every mode that is not explicitly "cloud". Anything else is a silent
        # fallback: they named a backend, and quietly preferring a co-resident local server
        # because it happens to be running is us overriding an explicit choice.
        if MODE != "cloud" and self.custom:
            self.mode = "custom"
        elif MODE == "cloud":
            self.mode = "cloud" if self.cloud else "standalone"
        elif MODE == "local":
            if self.genesis:
                self.mode = "genesis"
            elif self.vllm:
                self.mode = "vllm"
            elif self.aithercore:
                self.mode = "aithercore"
            elif self.llamacpp:
                self.mode = "llamacpp"
            elif self.bonsai:
                self.mode = "bonsai"
            elif self.lmstudio:
                self.mode = "lmstudio"
            elif self.local_bridge:
                self.mode = "local_bridge"
            elif self.config_inference:
                self.mode = "config_inference"
            else:
                self.mode = "standalone"
        else:  # auto — prefer genesis > vllm > aithercore > llamacpp > bonsai > lmstudio > local_bridge > config_inference > cloud
            if self.genesis:
                self.mode = "genesis"
            elif self.vllm:
                self.mode = "vllm"
            elif self.aithercore:
                self.mode = "aithercore"
            elif self.llamacpp:
                self.mode = "llamacpp"
            elif self.bonsai:
                self.mode = "bonsai"
            elif self.lmstudio:
                # The owner started LM Studio's server on purpose; it outranks the
                # cloud fallback like every other local OpenAI-compatible rung.
                self.mode = "lmstudio"
            elif self.local_bridge:
                self.mode = "local_bridge"
            elif self.config_inference:
                self.mode = "config_inference"
            elif self.cloud:
                self.mode = "cloud"
            else:
                self.mode = "standalone"


_state = BackendState()

# ── Memory state ────────────────────────────────────────────────────
# Internal conversation-history store (node-only, NOT exposed to the browser —
# there is no /memory/* endpoint). Persists to SQLite under ~/.aither/memory/.
_memory = None


def _get_memory():
    """Lazy-init the node's conversation memory store (adk). Returns None if
    adk memory is unavailable, so /chat degrades to stateless with a warning."""
    global _memory
    if _memory is None:
        try:
            from adk.memory import Memory
            _memory = Memory(agent_name="awnode")
            logger.info("awnode memory initialized at %s", _memory._db_path)
        except Exception as e:
            logger.warning(
                "Memory initialization failed (non-fatal): %s. Chat will be stateless.", e
            )
            _memory = False  # Mark as tried-and-failed so we don't retry every call
    return _memory if _memory is not False else None


# ── Lifespan ────────────────────────────────────────────────────────

def _seed_custom_from_disk() -> None:
    """Restore a `PUT /config` custom backend across a restart.

    ENV WINS WHEN SET, because that is the operator configuring the PROCESS and it must
    not be silently overridden by something a browser pushed months ago. With no env,
    the persisted value is restored — otherwise "save" in the picker would survive
    exactly until the next node restart, which is the shape of a setting that appears
    to work and does not.
    """
    if CUSTOM_BACKEND_URL:
        return
    try:
        sync = get_sync_client()
        sync._load_local_state()
        stored = sync.workspace.custom_backend or {}
    except Exception as exc:  # noqa: BLE001 — a bad state file must not stop the node
        logger.warning("could not restore custom backend from sync state: %s", exc)
        return
    base = str(stored.get("base_url") or "").rstrip("/")
    if not base or not _is_safe_custom_base(base):
        return
    _CUSTOM["base_url"] = base
    _CUSTOM["model"] = str(stored.get("model") or "")
    _CUSTOM["api_key"] = str(stored.get("api_key") or "")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _seed_custom_from_disk()
    await _state.refresh()
    logger.info(f"awnode started -- mode: {_state.mode}")
    logger.info(f"  Genesis:     {'UP' if _state.genesis else 'DOWN'}")
    logger.info(f"  AitherCore:  {'UP' if _state.aithercore else 'DOWN'} ({AITHERCORE_URL})")
    logger.info(f"  vLLM:        {'UP' if _state.vllm else 'DOWN'} ({VLLM_URL})")
    logger.info(f"  llama.cpp:   {'UP' if _state.llamacpp else 'DOWN'} ({LLAMACPP_URL})")
    logger.info(f"  Bonsai:      {'UP' if _state.bonsai else 'DOWN'} ({BONSAI_URL})")
    logger.info(f"  LM Studio:   {'UP' if _state.lmstudio else 'DOWN'} ({LMSTUDIO_URL})")
    logger.info(f"  LocalBridge: {'UP' if _state.local_bridge else 'DOWN'} ({LOCAL_BRIDGE_URL})")
    if _state.config_inference_url:
        logger.info(
            f"  Config:      {'UP' if _state.config_inference else 'DOWN'} ({_state.config_inference_url})"
        )
    logger.info(
        f"  Cloud:       {'UP' if _state.cloud else 'DOWN'} ({ELYSIUM_URL}"
        f"{'' if API_KEY else ', anonymous free-tier'})"
    )
    if _CUSTOM["base_url"]:
        # Shape, never the key -- `_custom_summary()` is the only thing allowed here.
        logger.info(
            f"  Custom:      {'UP' if _state.custom else 'DOWN'} ({_custom_summary()})"
        )
    logger.info(f"  MCP FS Root: {AITHERNODE_FS_ROOT.resolve()} (override with AITHERNODE_FS_ROOT)")

    # Warn if bound to all interfaces without proper authentication
    if NODE_BIND_HOST in ("0.0.0.0", "::", "[::]:"):
        logger.warning(
            "WARNING: awnode is binding to all interfaces (%s). "
            "File access is protected by bearer token for non-loopback clients, but prefer "
            "AITHERNODE_BIND_HOST=127.0.0.1 for local-only access unless a tunnel/gateway is in place.",
            NODE_BIND_HOST
        )

    # Validate subscription license
    lic = get_license_manager()
    try:
        lic_result = await lic.validate()
        logger.info("  License: %s (plan=%s)", lic_result.get("status"), lic_result.get("plan"))
    except Exception as e:
        logger.warning("  License: FAILED (%s)", e)

    # Start workspace sync if API key is configured
    sync = get_sync_client()
    if SYNC_API_KEY:
        try:
            await sync.start_background_sync()
            logger.info("  Sync:    ACTIVE (tenant: %s)", sync.workspace.tenant_id or "pending")
        except Exception as e:
            logger.warning("  Sync:    FAILED (%s)", e)
    else:
        logger.info("  Sync:    DISABLED (no API key)")

    yield

    # Stop background sync
    await sync.stop()
    logger.info("awnode stopped")


# ── App ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="awnode",
    description="Lightweight local gateway for AitherOS",
    version=__version__,
    lifespan=lifespan,
)

# Lock CORS to EXACT first-party origins over https + loopback. A wildcard ("*")
# lets ANY website the user visits call this loopback node cross-origin — and since
# every browser request arrives from 127.0.0.1, the loopback owner gate cannot tell
# aitherium.com from a drive-by site. A `*.aitherium.com` regex was not enough either:
# tenant apps are hosted under that wildcard and plain http was admitted, so any such
# page could preflight PUT /config. Only the pinned first-party hosts below (plus
# AITHERNODE_ALLOWED_ORIGINS, comma-separated exact origins) pass; everything else
# fails the preflight AND the Origin check in the owner gate.
FIRST_PARTY_ORIGINS = frozenset({
    "https://aitherium.com",
    "https://www.aitherium.com",
    "https://portal.aitherium.com",
    "https://desktop.aitherium.com",
    "https://api.aitherium.com",
    # The ONE live page host (hostname consolidation, 2026-10-04): the Aither PWA and the
    # Android app serve the Living OS from here, and it probes this node like desktop. did.
    "https://app.aitherium.com",
    "https://veil.aitherium.com",
    "https://elysium.aitherium.com",
})
# Loopback dev servers (any port). Mirrors _check_origin().
ALLOWED_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"


def _allowed_origins() -> frozenset:
    extra = {
        o.strip().rstrip("/").lower()
        for o in os.environ.get("AITHERNODE_ALLOWED_ORIGINS", "").split(",")
        if o.strip()
    }
    return FIRST_PARTY_ORIGINS | frozenset(extra)


def _origin_allowed(origin: str) -> bool:
    """Exact first-party https origin, or a loopback origin. Fail-closed on anything else."""
    origin = (origin or "").strip().rstrip("/").lower()
    if not origin:
        return False
    if origin in _allowed_origins():
        return True
    return re.match(ALLOWED_ORIGIN_REGEX, origin) is not None


# The awconnect extension's PUBLISHED ids: the Chrome Web Store listing and the
# unlisted/enterprise build. The Living OS overlay's service worker calls this node
# with `Origin: chrome-extension://<id>` (cross-surface contract C1: GET /health,
# GET /v1/models, POST /v1/chat/completions, POST /mcp). A web page cannot forge an
# extension origin, but ANOTHER installed extension has one too, so these routes
# admit only pinned ids -- these two plus AWNODE_EXTENSION_IDS for dev/unpacked builds.
# Admitting the origin is not admitting the caller: the loopback-or-enrolled-bearer
# gate behind it is unchanged, and the bind address is untouched.
PINNED_EXTENSION_IDS = frozenset({
    "hlmfknhcfhjjngckfpacgleffckpmphe",
    "peeojgjhjficedkncdejbfnacooodbak",
})
_EXTENSION_ID_RE = re.compile(r"[a-z0-9-]{1,64}")


def _env_extension_ids() -> frozenset:
    return frozenset(
        x.strip().lower()
        for x in os.environ.get("AWNODE_EXTENSION_IDS", "").split(",")
        if x.strip() and _EXTENSION_ID_RE.fullmatch(x.strip().lower())
    )


def _pinned_extension_origin(origin: str) -> bool:
    """True only for <extension-scheme>://<pinned id> (built-in pins + AWNODE_EXTENSION_IDS).

    Unlike `_is_allowed_extension_origin` (GET /mcp/tools discovery), an unset
    AWNODE_EXTENSION_IDS does NOT widen this to every extension id: these routes
    spend the owner's inference and run tools.
    """
    origin = (origin or "").strip().rstrip("/").lower()
    parsed = urlparse(origin)
    if parsed.scheme not in ("chrome-extension", "moz-extension", "safari-web-extension"):
        return False
    ext_id = parsed.netloc
    if not ext_id or not _EXTENSION_ID_RE.fullmatch(ext_id):
        return False
    return ext_id in PINNED_EXTENSION_IDS or ext_id in _env_extension_ids()


# Routes the pinned extension origin is admitted on (contract C1). Every other
# route still refuses an extension origin in `_install_gate`.
EXTENSION_ROUTES = frozenset({
    ("GET", "/health"),
    ("GET", "/v1/models"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/mcp"),
})


def _cors_origin_regex() -> str:
    # Loopback dev servers OR a pinned extension id. CORS is configured once at
    # import, so the env ids are read here once; the server-side gate
    # (`_pinned_extension_origin`) re-reads them per request. CORS only decides
    # whether the browser may READ a response -- every spending/mutating route is
    # still gated server-side by `_install_gate`, which admits the extension origin
    # on EXTENSION_ROUTES only.
    ids = sorted(PINNED_EXTENSION_IDS | _env_extension_ids())
    loopback = ALLOWED_ORIGIN_REGEX[1:-1]  # strip the ^...$ anchors
    ext = r"(?:chrome|moz|safari-web)-extension://(?:" + "|".join(re.escape(i) for i in ids) + r")"
    return r"^(?:" + loopback + r"|" + ext + r")$"


app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(_allowed_origins()),
    allow_origin_regex=_cors_origin_regex(),
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=False,
)

# Private Network Access (PNA) support for Chrome.
# When an HTTPS page (e.g., https://portal.aitherium.com) probes a private/loopback
# HTTP endpoint (e.g., http://127.0.0.1:8090/health), Chrome requires a preflight
# OPTIONS response with 'Access-Control-Allow-Private-Network: true' to allow the
# health check. This middleware adds that header ONLY for /health route,
# and ONLY when the Origin is in the CORS allowlist.
#
# Scope: Narrowly applied only to health route + allowlisted origins.
# This prevents any cross-site from requesting PNA access via this server.
_EXTENSION_PATHS = frozenset(p for _, p in EXTENSION_ROUTES)


@app.middleware("http")
async def add_private_network_access(request, call_next):
    origin = request.headers.get("origin", "")
    # Only add PNA header for health route when Origin is in allowlist, plus the C1
    # extension routes when the Origin is a PINNED awconnect extension id.
    path = request.url.path
    if origin and (
        (path == "/health" and (_origin_allowed(origin) or _pinned_extension_origin(origin)))
        or (path in _EXTENSION_PATHS and _pinned_extension_origin(origin))
    ):
        response = await call_next(request)
        # Add PNA header to allow Chrome to proceed with cross-origin private requests
        response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response
    return await call_next(request)


# ── Models ──────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    model: Optional[str] = None
    stream: bool = False


class NodeStatus(BaseModel):
    status: str = "ok"
    mode: str = ""
    genesis: bool = False
    vllm: bool = False
    aithercore: bool = False
    llamacpp: bool = False
    bonsai: bool = False
    lmstudio: bool = False
    local_bridge: bool = False
    config_inference: bool = False
    cloud: bool = False
    custom: bool = False
    version: str = __version__
    port: int = NODE_PORT
    # The awnix fleet host this node sits on, when it is one (Awconnect's node tier
    # shows it). Read from the cache AitherOS/dev/tools/fleet_host.py writes on every
    # `status`, so /status never runs wsl.exe. None = not a fleet host / no fresh read.
    fleet_host: Optional[Dict[str, Any]] = None
    # Newer awnode on PyPI? From awnode/update_check.py's once-a-day cache, so
    # /status never waits on pypi.org. {"enabled": False} when opted out.
    update: Optional[Dict[str, Any]] = None
    # What this node's memory holds, MEASURED here (awnode/memory_probe.py): per-GPU
    # VRAM from nvidia-smi and host RAM from the OS. On a unified-memory part (GB10)
    # nvidia-smi answers [N/A], so `system` IS the GPU's working memory and `unified`
    # says so. A measurement, not a capability: what a node can LEND is a different
    # field with its own vocabulary (config/node_capabilities.yaml).
    memory: Optional[Dict[str, Any]] = None


#: A fleet-host summary older than this is not reported (it would read as current).
FLEET_HOST_CACHE_MAX_AGE_S = 900


def _fleet_host_summary(now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """The cached fleet-host summary, or None when absent, unreadable or stale."""
    import time

    home = Path(os.environ.get("AITHER_HOME", str(Path.home() / ".aither")))
    try:
        doc = json.loads((home / "fleet-host-status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict):
        return None
    age = (now or time.time()) - float(doc.get("checked_epoch") or 0)
    if age > FLEET_HOST_CACHE_MAX_AGE_S:
        return None
    keep = ("distro", "distro_source", "verdict", "state", "systemd", "containers_running",
            "problems", "warnings", "checked_at")
    return {k: doc.get(k) for k in keep}


# ── Endpoints ───────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "awnode", "mode": _state.mode}


@app.get("/status")
async def status():
    await _state.refresh()
    return NodeStatus(
        mode=_state.mode,
        genesis=_state.genesis,
        vllm=_state.vllm,
        aithercore=_state.aithercore,
        llamacpp=_state.llamacpp,
        bonsai=_state.bonsai,
        lmstudio=_state.lmstudio,
        local_bridge=_state.local_bridge,
        config_inference=_state.config_inference,
        cloud=_state.cloud,
        custom=_state.custom,
        fleet_host=_fleet_host_summary(),
        update=_update_summary(),
        memory=await _memory_summary(),
    )


async def _memory_summary() -> Optional[Dict[str, Any]]:
    """This node's measured memory, or None when it cannot be read.

    nvidia-smi is a subprocess with its own timeout, so it runs off the event
    loop: a stalled driver must not stall /status for every other caller.
    """
    try:
        from awnode import memory_probe
        return await asyncio.to_thread(memory_probe.measure)
    except Exception:
        return None


def _update_summary() -> Optional[Dict[str, Any]]:
    """Cached update state; kicks a background PyPI refresh when the cache is stale."""
    try:
        from awnode import update_check
        update_check.refresh_async()
        return update_check.status()
    except Exception:
        return None


# ── /chat remote-auth helpers ────────────────────────────────────────────
# Local callers (loopback) chat anonymously for backward compat; REMOTE callers
# (reaching the node through the authenticated tunnel/gateway) must present the
# enrolled account Bearer token. Client IP is derived from the DIRECT peer and
# only overridden by X-Forwarded-For when the direct peer is a configured
# trusted proxy — the same non-spoofable rule the file-read surface uses.


def _get_client_ip(request: Request, x_forwarded_for: Optional[str]) -> str:
    """Direct-peer IP, overridden by X-Forwarded-For only from a trusted proxy."""
    direct_ip = request.client.host if request.client else "unknown"
    if x_forwarded_for and direct_ip in TRUSTED_PROXIES:
        # XFF may carry multiple hops; the first is the origin client.
        xff_ip = x_forwarded_for.split(",")[0].strip()
        logger.debug("Trusting X-Forwarded-For %s from trusted proxy %s", xff_ip, direct_ip)
        return xff_ip
    return direct_ip


def _is_local_client(client_ip: str) -> bool:
    """Loopback peer (plus 'testclient' for FastAPI TestClient)."""
    return client_ip in ("127.0.0.1", "localhost", "::1", "testclient")


def _require_node_owner(
    request: Request, authorization: Optional[str] = Header(None),
) -> None:
    """Depends() gate for owner-only surfaces: loopback, or the enrolled bearer.

    The container CMD binds 0.0.0.0, so any published port hands these routes to
    non-loopback callers. PUT /config writes the custom backend (base_url + api_key)
    that is rung 0 for every /v1 call; /v1/chat/completions spends the owner's
    backend; /sync/*, /connect, /deploy and /license/validate act on the owner's
    cloud identity. Same contract as /chat and /packs/install. Fail-closed.
    """
    _install_gate(request, authorization)


def _require_node_owner_or_extension(
    request: Request, authorization: Optional[str] = Header(None),
) -> None:
    """`_require_node_owner`, plus the pinned awconnect extension origin (C1 routes only)."""
    _install_gate(request, authorization, allow_extension=True)


def _get_enrolled_token_created_at() -> Optional[float]:
    """Read the enrolled token's creation epoch from sync_state.json (for expiry)."""
    try:
        aither_home = Path(os.environ.get("AITHER_HOME", str(Path.home() / ".aither")))
        sync_state_file = aither_home / "sync_state.json"
        if not sync_state_file.exists():
            return None
        data = json.loads(sync_state_file.read_text(encoding="utf-8"))
        return data.get("tenant_scoped_token_created_at")
    except Exception as e:
        logger.debug("Failed to read token created_at: %s", e)
        return None


def _enrolled_token_past_expiry() -> bool:
    """True once the server-issued expiry recorded at enrollment has passed.

    The 90-day age gate below never fired in practice: nothing ever wrote
    tenant_scoped_token_created_at, and a missing value counts as not expired. The
    enroll path now records the exchange's own expires_at, which this reads."""
    from datetime import datetime, timezone
    try:
        aither_home = Path(os.environ.get("AITHER_HOME", str(Path.home() / ".aither")))
        data = json.loads((aither_home / "sync_state.json").read_text(encoding="utf-8"))
        raw = data.get("tenant_scoped_token_expires_at")
        if not raw:
            return False
        exp = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) >= exp
    except Exception as e:
        logger.debug("Failed to read token expires_at: %s", e)
        return False


def _is_token_expired(created_at: Optional[float]) -> bool:
    """True if the enrolled token is older than 90 days. Missing timestamp is
    treated as not-expired (fail-open on age only — the token must still match)."""
    import time
    if created_at is None:
        return False
    return (time.time() - created_at) > (90 * 24 * 60 * 60)


@app.post("/chat")
async def chat(
    req: ChatRequest,
    request: Request,
    authorization: Optional[str] = Header(None),
    x_forwarded_for: Optional[str] = Header(None),
):
    """Stateful chat proxy with remote-auth gating and internal conversation memory.

    Auth:
      - Local (loopback) callers: anonymous (backward compat).
      - Remote callers: require a valid, non-expired Authorization: Bearer <enrolled_token>
        (compared in constant time; X-Forwarded-For trusted only from a configured proxy).
    Memory:
      - History is recalled before inference and the turn persisted after, keyed by
        conversation_id (generated if absent). Internal to the node — no browser surface.
      - Degrades to stateless if adk memory is unavailable.
    """
    import httpx
    import hmac

    # ── Browser CSRF / cross-origin guard (applied before loopback pass) ──
    origin = (request.headers.get("origin") or "").strip()
    if origin and not _check_origin(request):
        raise HTTPException(403, "cross-origin browser request not permitted")
    if not origin and (request.headers.get("sec-fetch-site") or "").strip().lower() == "cross-site":
        raise HTTPException(403, "cross-site browser request not permitted")

    # ── Auth gate (outside the try below so 401/403 are never masked as 500) ──
    client_ip = _get_client_ip(request, x_forwarded_for)
    if not _is_local_client(client_ip) or _is_proxied(request):
        if not authorization or not authorization.startswith("Bearer "):
            logger.warning("Unauthorized chat attempt from %s (no bearer token)", client_ip)
            raise HTTPException(status_code=401, detail="Bearer token required for remote access")
        provided_token = authorization[7:].strip()
        enrolled_token = _get_enrolled_bearer_token()
        env_key = os.environ.get("AWNODE_API_KEY", "").strip()
        matched_enrolled = bool(
            enrolled_token and hmac.compare_digest(provided_token, enrolled_token)
        )
        matched_env_key = bool(env_key and hmac.compare_digest(provided_token, env_key))
        if not (matched_enrolled or matched_env_key):
            logger.warning("Invalid bearer token from %s", client_ip)
            raise HTTPException(status_code=403, detail="Invalid or expired bearer token")
        if matched_enrolled and (
            _is_token_expired(_get_enrolled_token_created_at()) or _enrolled_token_past_expiry()
        ):
            logger.warning("Expired bearer token from %s (>90 days)", client_ip)
            raise HTTPException(
                status_code=403,
                detail="Bearer token expired (>90 days); re-enroll with 'adk enroll'",
            )
        logger.info("Remote chat request from %s (authenticated)", client_ip)
    else:
        logger.debug("Local chat request from %s", client_ip)

    # ── Blank prompt: refuse, do not run the pipeline on nothing ──
    # AFTER the auth gate, so an anonymous remote caller still gets 401 rather than a
    # 400 that tells them the endpoint exists. Measured on the platform's own agentic
    # path 2026-08-30: an empty message ran 7 turns and 7 tools for 133.8s and answered
    # with a first-contact greeting. There is nothing to answer; say so in 1ms.
    if not (req.message or "").strip():
        raise HTTPException(
            status_code=400,
            detail={"error": "Empty message", "empty_message": True},
        )

    # ── Memory recall ──
    conversation_id = req.conversation_id or str(uuid.uuid4())
    history = []
    memory = _get_memory()
    if memory:
        try:
            history = await memory.get_history(conversation_id, limit=20)
            if history:
                logger.debug("Recalled %d messages for conversation %s", len(history), conversation_id)
        except Exception as e:
            logger.warning("Memory recall failed (stateless fallback): %s", e)
            history = []

    # Full message list for OpenAI-style backends: prior turns + the new user turn.
    messages = [{"role": h["role"], "content": h["content"]} for h in history]
    messages.append({"role": "user", "content": req.message})

    response_text = ""
    model_used = ""
    tokens_info = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    via = "unknown"

    try:
        upstream_timeout = _backend_timeout()
        if _state.mode == "genesis":
            async with httpx.AsyncClient(timeout=upstream_timeout) as c:
                headers = {}
                if API_KEY:
                    headers["Authorization"] = f"Bearer {API_KEY}"
                payload = {
                    "message": req.message,
                    "conversation_id": conversation_id,
                    "model": req.model,
                    "stream": False,
                }
                r = await c.post(f"{GENESIS_URL}/chat", json=payload, headers=headers)
                data = r.json()
                response_text = data.get("response", data.get("content", ""))
                model_used = data.get("model_used", "genesis")
                via = "genesis-proxy"

        elif _state.mode == "vllm":
            # Direct vLLM — OpenAI-compatible API (no Genesis pipeline)
            async with httpx.AsyncClient(timeout=upstream_timeout) as c:
                model = req.model or VLLM_MODEL or "default"
                payload = {
                    "model": model, "messages": messages, "max_tokens": 4096, "stream": False,
                    # Customer GPU nodes serve bonsai-27b-awq here (cuda-vllm-*.yaml), and it
                    # carries the same Qwen3 template that force-OPENS `<think>`. vLLM has no
                    # server-side `--reasoning-budget` backstop like llama.cpp, so the caller
                    # is the ONLY place this can be bounded. Templates without the variable
                    # ignore it, so this is safe for non-reasoning models too.
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                r = await c.post(_openai_endpoint(VLLM_URL, "/v1/chat/completions"), json=payload)
                data = r.json()
                if data.get("choices"):
                    response_text = data["choices"][0].get("message", {}).get("content", "")
                usage = data.get("usage", {})
                tokens_info = {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                }
                model_used = data.get("model", model)
                via = "vllm-direct"

        elif _state.mode == "aithercore":
            # AitherCore / AitherBits local container (:8000) — OpenAI-compatible /v1
            async with httpx.AsyncClient(timeout=upstream_timeout) as c:
                model = req.model or await _resolve_backend_model(AITHERCORE_URL, "auto")
                payload = {"model": model, "messages": messages, "max_tokens": 4096, "stream": False}
                try:
                    r = await c.post(
                        _openai_endpoint(AITHERCORE_URL, "/v1/chat/completions"), json=payload
                    )
                except httpx.HTTPError as e:
                    raise HTTPException(502, f"AitherCore backend error: {e}") from e
                if r.status_code >= 400:
                    raise HTTPException(502, f"AitherCore backend returned HTTP {r.status_code}")
                data = r.json()
                if data.get("choices"):
                    response_text = data["choices"][0].get("message", {}).get("content", "")
                usage = data.get("usage", {}) or {}
                tokens_info = {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                }
                model_used = data.get("model", model)
                via = "aithercore-direct"

        elif _state.mode == "llamacpp":
            # llama.cpp server exposes OpenAI-compatible /v1/chat/completions
            async with httpx.AsyncClient(timeout=upstream_timeout) as c:
                model = req.model or "default"
                payload = {
                    "model": model, "messages": messages, "max_tokens": 4096, "stream": False,
                    # Bonsai's Qwen3 template force-OPENS `<think>` when enable_thinking is
                    # undefined; with no cap a 1-bit 27B burns the whole budget mid-thought,
                    # drifts language, and leaves `content` empty. Ask for a direct answer.
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                r = await c.post(
                    _openai_endpoint(LLAMACPP_URL, "/v1/chat/completions"), json=payload
                )
                data = r.json()
                if data.get("choices"):
                    response_text = data["choices"][0].get("message", {}).get("content", "")
                usage = data.get("usage", {})
                tokens_info = {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                }
                model_used = data.get("model", model)
                via = "llamacpp-direct"

        elif _state.mode == "bonsai":
            # Bonsai-27B via the PrismML llama.cpp fork — OpenAI-compatible /v1.
            # Reasoning model: give it token budget for <think> or content is empty.
            async with httpx.AsyncClient(timeout=upstream_timeout) as c:
                model = req.model or BONSAI_MODEL
                payload = {
                    "model": model, "messages": messages, "max_tokens": 4096, "stream": False,
                    # See llamacpp mode above — unbounded forced `<think>` is what made this
                    # answer in raw reasoning (and drift to CJK) instead of replying.
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                r = await c.post(_openai_endpoint(BONSAI_URL, "/v1/chat/completions"), json=payload)
                data = r.json()
                if data.get("choices"):
                    response_text = data["choices"][0].get("message", {}).get("content", "")
                usage = data.get("usage", {})
                tokens_info = {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                }
                model_used = data.get("model", model)
                via = "bonsai-direct"

        elif _state.mode == "lmstudio":
            # LM Studio speaks plain OpenAI chat-completions. No chat_template_kwargs:
            # it serves whatever model the owner loaded in its UI, and "auto" makes it
            # pick that loaded model rather than 404 on a name it does not have.
            async with httpx.AsyncClient(timeout=upstream_timeout) as c:
                model = req.model or await _resolve_backend_model(LMSTUDIO_URL, "auto")
                payload = {"model": model, "messages": messages, "max_tokens": 4096, "stream": False}
                r = await c.post(
                    _openai_endpoint(LMSTUDIO_URL, "/v1/chat/completions"), json=payload
                )
                data = r.json()
                if data.get("choices"):
                    response_text = data["choices"][0].get("message", {}).get("content", "")
                usage = data.get("usage", {})
                tokens_info = {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                }
                model_used = data.get("model", model)
                via = "lmstudio-direct"

        elif _state.mode == "local_bridge":
            # Local Antigravity / Google AI Ultra OAuth bridge (:8287) — OpenAI-compatible /v1
            async with httpx.AsyncClient(timeout=upstream_timeout) as c:
                model = req.model or await _resolve_backend_model(LOCAL_BRIDGE_URL, "auto")
                payload = {"model": model, "messages": messages, "max_tokens": 4096, "stream": False}
                try:
                    r = await c.post(
                        _openai_endpoint(LOCAL_BRIDGE_URL, "/v1/chat/completions"), json=payload
                    )
                except httpx.HTTPError as e:
                    raise HTTPException(502, f"LocalBridge backend error: {e}") from e
                if r.status_code >= 400:
                    raise HTTPException(502, f"LocalBridge backend returned HTTP {r.status_code}")
                data = r.json()
                if data.get("choices"):
                    response_text = data["choices"][0].get("message", {}).get("content", "")
                usage = data.get("usage", {}) or {}
                tokens_info = {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                }
                model_used = data.get("model", model)
                via = "local-bridge"

        elif _state.mode == "config_inference":
            base = _state.config_inference_url
            if not base:
                raise HTTPException(503, "Configured inference_url is not available.")
            async with httpx.AsyncClient(timeout=upstream_timeout) as c:
                model = req.model or await _resolve_backend_model(base, "auto")
                payload = {"model": model, "messages": messages, "max_tokens": 4096, "stream": False}
                try:
                    r = await c.post(
                        _openai_endpoint(base, "/v1/chat/completions"), json=payload
                    )
                except httpx.HTTPError as e:
                    raise HTTPException(502, f"Configured backend error: {e}") from e
                if r.status_code >= 400:
                    raise HTTPException(502, f"Configured backend returned HTTP {r.status_code}")
                data = r.json()
                if data.get("choices"):
                    response_text = data["choices"][0].get("message", {}).get("content", "")
                usage = data.get("usage", {}) or {}
                tokens_info = {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                }
                model_used = data.get("model", model)
                via = "config-direct"

        elif _state.mode == "custom":
            base = _CUSTOM["base_url"]
            if not base:
                raise HTTPException(503, "Custom backend URL is not configured.")
            async with httpx.AsyncClient(timeout=upstream_timeout) as c:
                model = await _resolve_backend_model(
                    base, req.model or "auto", caller_authorization=authorization
                )
                payload = {
                    "model": model,
                    "messages": messages,
                    "max_tokens": 4096,
                    "stream": False,
                }
                headers = _upstream_auth_headers(base, caller_authorization=authorization)
                try:
                    r = await c.post(
                        _openai_endpoint(base, "/v1/chat/completions"),
                        json=payload,
                        headers=headers,
                    )
                except httpx.HTTPError as e:
                    raise HTTPException(502, f"Custom backend error: {e}") from e
                if r.status_code >= 400:
                    raise HTTPException(502, f"Custom backend returned HTTP {r.status_code}")
                try:
                    data = r.json()
                except ValueError as e:
                    raise HTTPException(502, f"Custom backend returned invalid JSON: {e}") from e
                if data.get("choices"):
                    response_text = data["choices"][0].get("message", {}).get("content", "")
                usage = data.get("usage", {}) or {}
                tokens_info = {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                }
                model_used = data.get("model", model)
                via = "custom-direct"

        elif _state.mode == "cloud":
            async with httpx.AsyncClient(timeout=upstream_timeout) as c:
                if API_KEY:
                    headers = {"Authorization": f"Bearer {API_KEY}"}
                    payload = {
                        "message": req.message,
                        "conversation_id": conversation_id,
                        "model": req.model,
                        "stream": False,
                    }
                    r = await c.post(
                        f"{_strip_v1_suffix(ELYSIUM_URL)}/api/chat", json=payload, headers=headers
                    )
                    data = r.json()
                    response_text = data.get("response", data.get("content", ""))
                    model_used = data.get("model_used", "cloud")
                    via = "cloud-proxy"
                else:
                    # Anonymous free-tier Elysium: `/api/chat` requires a bearer token,
                    # whereas `/v1/chat/completions` serves free-tier models anonymously.
                    model = await _resolve_backend_model(ELYSIUM_URL, req.model or "auto")
                    if model.lower() in _UNPINNED_MODELS:
                        model = "aitherbits-4b-v2"
                    payload = {
                        "model": model,
                        "messages": messages,
                        "max_tokens": 4096,
                        "stream": False,
                    }
                    try:
                        r = await c.post(
                            _openai_endpoint(ELYSIUM_URL, "/v1/chat/completions"),
                            json=payload,
                        )
                    except httpx.HTTPError as e:
                        raise HTTPException(502, f"Elysium backend error: {e}") from e
                    if r.status_code >= 400:
                        raise HTTPException(502, f"Elysium backend returned HTTP {r.status_code}")
                    data = r.json()
                    if data.get("choices"):
                        response_text = data["choices"][0].get("message", {}).get("content", "")
                    usage = data.get("usage", {}) or {}
                    tokens_info = {
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "completion_tokens": usage.get("completion_tokens", 0),
                        "total_tokens": usage.get("total_tokens", 0),
                    }
                    model_used = data.get("model", model)
                    via = "cloud-proxy"

        else:
            raise HTTPException(503, "No LLM backend available. Start AitherCore / llama.cpp "
                                     "or ensure Elysium is reachable.")

        # Persist the turn (user + assistant) after a successful generation.
        if memory and response_text:
            try:
                await memory.add_message(conversation_id, "user", req.message)
                await memory.add_message(conversation_id, "assistant", response_text)
                logger.debug("Persisted turn to memory for conversation %s", conversation_id)
            except Exception as e:
                logger.warning("Memory persist failed (non-fatal): %s", e)

        return {
            "response": response_text,
            "conversation_id": conversation_id,
            "model_used": model_used,
            "tokens": tokens_info,
            "metadata": {"elapsed_ms": 0, "effort_level": 3, "via": via},
        }

    except HTTPException:
        # Deliberate status codes (e.g. 503 no-backend) must propagate unchanged.
        raise
    except Exception as e:
        logger.error("Chat endpoint error: %s", e)
        raise HTTPException(500, f"Chat processing failed: {str(e)}")


@app.post("/deploy", dependencies=[Depends(_require_node_owner)])
async def deploy(target: str = "docker", service: str = "", config: dict = None):
    """Deploy via AitherComet (if Genesis available)."""
    if not _state.genesis:
        raise HTTPException(503, "Deployment requires Genesis. Start AitherOS or connect to cloud.")

    import httpx
    async with httpx.AsyncClient(timeout=60.0) as c:
        headers = {}
        if API_KEY:
            headers["Authorization"] = f"Bearer {API_KEY}"
        payload = {
            "service": service,
            "target": target,
            "config": config or {},
        }
        # Route through MeshCore/Comet
        r = await c.post(f"{GENESIS_URL}/deploy/deploy", json=payload, headers=headers)
        return r.json()


@app.get("/deploy/status", dependencies=[Depends(_require_node_owner)])
async def deploy_status():
    """Get deployment status from Comet."""
    if not _state.genesis:
        return {"status": "disconnected", "message": "Genesis not available"}

    import httpx
    async with httpx.AsyncClient(timeout=10.0) as c:
        headers = {}
        if API_KEY:
            headers["Authorization"] = f"Bearer {API_KEY}"
        try:
            r = await c.get(f"{GENESIS_URL}/deploy/deployments", headers=headers)
            return r.json()
        except Exception:
            return {"status": "error", "deployments": []}


def _lent_capabilities() -> List[str]:
    """What this node lends: probed AND opted in by its owner (empty by default).

    The vocabulary and the probes live in ``adk.node_capabilities``; an adk too old
    to have it lends nothing rather than advertising a guess.
    """
    try:
        from adk.node_capabilities import advertise_this_node
        return list(advertise_this_node()["capabilities"])
    except Exception as e:  # noqa: BLE001 -- advertising nothing is the safe answer
        logger.warning("capability probe unavailable, advertising no lending: %s", e)
        return []


@app.post("/connect", dependencies=[Depends(_require_node_owner)])
async def connect_to_cloud(api_key: str = "", email: str = ""):
    """Register this node with Elysium cloud."""
    from adk.client import GatewayClient

    gw = GatewayClient(api_key=api_key or API_KEY)

    if email and not api_key:
        # Need to register first
        return {"error": "Use `aither connect` or provide api_key"}

    try:
        result = await gw.register_agent(
            name=f"node-{os.environ.get('COMPUTERNAME', 'local')}",
            capabilities=await asyncio.to_thread(_lent_capabilities),
            description="awnode local gateway",
        )
        return {"status": "connected", "agent_id": result.get("agent_id", "")}
    except Exception as e:
        return {"status": "error", "error": str(e)}


# ── Workspace Sync Endpoints ──────────────────────────────────────


class AgentRoutingConfig(BaseModel):
    routing: Dict[str, str] = {}  # agent_name -> "local"|"cloud"|"auto"


class CustomBackendUpdate(BaseModel):
    """An OpenAI-compatible backend the node OWNER configured.

    `api_key` is write-only by construction: nothing echoes it back (`GET /config` and
    `/status` emit `_custom_summary()`, which carries `has_api_key` and no value), and
    `None` means "leave the stored key alone" while `""` means "forget it". Without
    that distinction, saving a new model would silently wipe the key — the shape where
    a settings form quietly logs you out of your own backend.
    """
    base_url: str = ""
    model: Optional[str] = None
    api_key: Optional[str] = None


class WorkspaceConfigUpdate(BaseModel):
    agent_routing: Optional[Dict[str, str]] = None
    inference_contribution: Optional[bool] = None
    custom_backend: Optional[CustomBackendUpdate] = None


@app.get("/sync/status", dependencies=[Depends(_require_node_owner)])
async def sync_status():
    """Get current workspace sync status."""
    sync = get_sync_client()
    return sync.get_status()


@app.post("/sync/register", dependencies=[Depends(_require_node_owner)])
async def sync_register():
    """Force re-registration with the cloud platform."""
    sync = get_sync_client()
    result = await sync.register_endpoint()
    return result


@app.post("/sync/now", dependencies=[Depends(_require_node_owner)])
async def sync_now():
    """Trigger an immediate workspace sync."""
    sync = get_sync_client()
    result = await sync.sync_workspace()
    return result


@app.get("/config", dependencies=[Depends(_require_node_owner)])
async def get_config():
    """Get current workspace configuration including agent routing."""
    sync = get_sync_client()
    return {
        "workspace": {
            "tenant_id": sync.workspace.tenant_id,
            "workspace_id": sync.workspace.workspace_id,
            "workspace_name": sync.workspace.workspace_name,
            "tier": sync.workspace.tier,
            "agent_roster": sync.workspace.agent_roster,
            "agent_routing": sync.workspace.agent_routing,
            "inference_contribution": sync.workspace.inference_contribution,
            # Shape only. A settings page needs to know a key IS set, never what it is.
            "custom_backend": _custom_summary(),
            "settings": sync.workspace.settings,
        },
        "endpoint": {
            "node_id": sync.endpoint.node_id,
            "hostname": sync.endpoint.hostname,
            "gpu": sync.endpoint.gpu_name or "none",
            "gpu_vram_mb": sync.endpoint.gpu_vram_mb,
            "inference_ready": sync.endpoint.inference_ready,
            "available_models": sync.endpoint.available_models,
        },
    }


@app.put("/config", dependencies=[Depends(_require_node_owner)])
async def update_config(update: WorkspaceConfigUpdate):
    """Update local workspace configuration and push to cloud.

    Changes are applied locally and synced to the cloud on next sync cycle.
    Use POST /sync/now to push immediately.
    """
    sync = get_sync_client()

    if update.agent_routing is not None:
        valid_modes = {"local", "cloud", "auto"}
        for agent, mode in update.agent_routing.items():
            if mode not in valid_modes:
                raise HTTPException(
                    400,
                    f"Invalid routing mode '{mode}' for agent '{agent}'. "
                    f"Must be one of: {', '.join(sorted(valid_modes))}",
                )
        sync.workspace.agent_routing = update.agent_routing

    if update.inference_contribution is not None:
        sync.workspace.inference_contribution = update.inference_contribution

    if update.custom_backend is not None:
        cb = update.custom_backend
        base = (cb.base_url or "").strip().rstrip("/")
        if base and not _is_safe_custom_base(base):
            # Refused BEFORE the key is stored, not before it is sent. A key written to
            # disk for an http:// LAN address is already a key that will cross the
            # network in the clear on the first turn.
            raise HTTPException(
                400,
                "custom_backend.base_url must be https://, or http:// only on this "
                "machine (127.0.0.0/8, localhost, ::1) — your API key would otherwise "
                "cross the network unencrypted",
            )
        _CUSTOM["base_url"] = base
        if cb.model is not None:
            _CUSTOM["model"] = cb.model.strip()
        if cb.api_key is not None:
            _CUSTOM["api_key"] = cb.api_key
        if not base:
            # Clearing the URL clears the credential with it: a key with no host to go
            # to is a secret we are holding for no reason.
            _CUSTOM["model"] = ""
            _CUSTOM["api_key"] = ""
        sync.workspace.custom_backend = dict(_CUSTOM)
        # Shape only — NEVER the key.
        logger.info("custom backend updated: %s", _custom_summary())
        await _state.refresh()

    sync._save_local_state()
    # `sync.workspace.__dict__` would carry `custom_backend` INCLUDING the key straight
    # back to the caller (and into whatever logs that response). Redact it here rather
    # than trusting every future caller to remember.
    config = dict(sync.workspace.__dict__)
    if "custom_backend" in config:
        config["custom_backend"] = _custom_summary()
    return {"status": "updated", "config": config, "backend_mode": _state.mode}


# ── MCP tool listing (browser/agent discovery) ─────────────────────
#
# The persistent `awnode start` server exposes the SAME tool registry the
# `awnode mcp` server serves to Claude Code / Cursor / awdk, so the
# AitherConnect extension, an IDE, and the adk all read ONE always-on source of
# The persistent `aithernode start` server exposes the SAME tool registry the
# `aithernode mcp` server serves to Claude Code / Cursor / aither-adk, so the
# Awconnect extension, an IDE, and the adk all read ONE always-on source of
# truth for "what can this node do" instead of each probing a different surface.
# POST /mcp tools/call executes from the same registry, behind the loopback/bearer
# gate AND the node tool-scope rule (`_restricted_tool_caller`): a browser or
# extension origin, a remote or proxied caller, and an unauthenticated loopback
# process get read-only filesystem + web search only.

_tool_registry_cache: Optional[list] = None
_tool_registry_full: Optional[dict] = None


def _node_registry() -> dict:
    """The full tool registry (name -> info incl. the callable). Cached."""
    global _tool_registry_full
    if _tool_registry_full is None:
        from awnode.mcp_server import _discover_tools
        _tool_registry_full = _discover_tools()
    return _tool_registry_full


def _node_mcp_mode():
    """Map the node's backend mode to the MCP scope model: a reachable Genesis (or
    any local backend) = LOCAL (platform tools allowed), authenticated cloud = CLOUD,
    else STANDALONE (shell-local only)."""
    from awnode.mcp_server import RuntimeMode
    if (_state.genesis or _state.vllm or _state.aithercore or _state.llamacpp
            or _state.bonsai or _state.lmstudio or _state.local_bridge
            or _state.config_inference):
        return RuntimeMode.LOCAL
    if _state.cloud and API_KEY:
        return RuntimeMode.CLOUD
    return RuntimeMode.STANDALONE


def _list_node_tools() -> list:
    """Discover the node's tools via the shared MCP registry. Cached."""
    global _tool_registry_cache
    if _tool_registry_cache is not None:
        return _tool_registry_cache
    tools: list = []
    try:
        from awnode.mcp_server import _mode_allows_scope
        registry = _node_registry()
        mcp_mode = _node_mcp_mode()
        for name, info in registry.items():
            if not _mode_allows_scope(mcp_mode, info["scope"]):
                continue
            tools.append({
                "name": name,
                "description": info.get("description", ""),
                "inputSchema": info.get("schema", {}),
                "scope": info.get("scope", ""),
            })
    except Exception as e:
        logger.warning("Tool discovery failed: %s", e)
        return []
    _tool_registry_cache = sorted(tools, key=lambda t: t["name"])
    return _tool_registry_cache


@app.get("/mcp/tools")
async def mcp_tools(request: Request):
    """List the tools this node exposes (discovery for the extension / IDE).

    Browser drive-by defense: a request carrying a foreign Origin is another
    site calling this loopback node cross-origin -- refuse it. Origin-less
    callers (CLI, server-side fetch) and allowlisted origins are served.
    """
    if (
        request.headers.get("origin", "").strip()
        and not _check_origin(request)
        and not _is_allowed_extension_origin(request)
    ):
        raise HTTPException(403, "Access denied: cross-origin browser request not permitted")
    await _state.refresh()
    tools = _list_node_tools()
    return {"tools": tools, "count": len(tools), "mode": _state.mode}


# ── Node tool scope rule for POST /mcp tools/call ─────────────────────
# Anything browser-callable on a local node exposes READ-ONLY filesystem + web
# search, nothing else: a page or extension that can reach 127.0.0.1 must never be
# able to write a file or run a shell command on the owner's machine. Those three
# tools are served by the node's own JAILED executors (AITHERNODE_FS_ROOT, the same
# ones /mcp/execute uses) rather than the registry's filesystem module, which
# resolves any absolute path. The owner can lift the restriction explicitly with
# AWNODE_BROWSER_FULL_TOOLS=1; nothing else does.
BROWSER_FULL_TOOLS_ENV = "AWNODE_BROWSER_FULL_TOOLS"

_BROWSER_SAFE_TOOLS: Dict[str, Dict[str, Any]] = {
    "read_file": {
        "description": "Read a text file under the node's shared folder (AITHERNODE_FS_ROOT).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "offset": {"type": "integer", "default": 0},
                "limit": {"type": "integer", "default": 0},
            },
            "required": ["path"],
        },
    },
    "list_directory": {
        "description": "List a directory under the node's shared folder (AITHERNODE_FS_ROOT).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "default": "."},
                "pattern": {"type": "string", "default": "*"},
                "recursive": {"type": "boolean", "default": False},
            },
        },
    },
    "web_search": {
        "description": "Search the web (DuckDuckGo) and return titles, urls and snippets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
}
# `list_dir` is the /mcp/execute spelling of the same tool.
_BROWSER_SAFE_ALIASES = {"list_dir": "list_directory"}


def _browser_full_tools_opt_in() -> bool:
    return os.environ.get(BROWSER_FULL_TOOLS_ENV, "").strip().lower() in ("1", "true", "yes", "on")


# Headers a reverse proxy or tunnel (cloudflared, awtunnel, nginx) stamps on what it
# forwards. With AITHERNODE_TRUSTED_PROXIES empty (the default) such a proxy on the
# same host reaches the node as 127.0.0.1, so a loopback peer IP alone does not
# prove the caller is local: any of these headers means the request came from
# somewhere else and is treated as remote.
_PROXY_HEADERS = (
    "x-forwarded-for", "forwarded", "x-real-ip", "cf-connecting-ip",
    "x-forwarded-host", "true-client-ip", "x-forwarded-proto", "via",
)


def _is_proxied(request: Request) -> bool:
    if any((request.headers.get(h) or "").strip() for h in _PROXY_HEADERS):
        return True
    client_ip = _get_client_ip(request, request.headers.get("x-forwarded-for"))
    return not _is_local_client(client_ip)


def _is_browser_caller(request: Request) -> bool:
    """A browser stamps Origin on every cross-origin fetch (extension service workers
    included) and Sec-Fetch-Site on every fetch at all."""
    return bool((request.headers.get("origin") or "").strip()
                or (request.headers.get("sec-fetch-site") or "").strip())


def _owner_credential_ok(authorization: Optional[str]) -> bool:
    """The caller proved it is the owner: ``Authorization: Bearer`` carrying the
    enrolled node token or the ``AITHER_MCP_KEY`` the `awnode mcp` server uses.
    Constant-time compares; no loopback shortcut (that is the point)."""
    import hmac
    provided = authorization[7:].strip() if (authorization or "").startswith("Bearer ") else ""
    if not provided:
        return False
    for secret in (_get_enrolled_bearer_token(), os.environ.get("AITHER_MCP_KEY", "").strip()):
        if secret and hmac.compare_digest(provided.encode(), secret.encode()):
            return True
    return False


def _restricted_tool_caller(request: Request, authorization: Optional[str] = None) -> bool:
    """True when the caller gets only the read-only tool set (node tool scope rule).

    The full registry (write_file, run_command, ...) needs ALL of:
      * a direct loopback peer with no proxy headers -- shell over the network is the
        authenticated `awnode mcp` server's job, not this always-on gateway's, and a
        same-host tunnel looks like loopback without them;
      * and either the owner's explicit AWNODE_BROWSER_FULL_TOOLS=1 opt-in, or an
        owner credential from a non-browser caller (a bearer alone never unlocks
        shell for a browser/extension origin; only the opt-in does).
    Everyone else -- browser/extension origins, remote or proxied callers, and
    unauthenticated loopback processes (other OS users, --network=host containers)
    -- gets the jailed read-only filesystem + web search set.
    """
    if _is_proxied(request):
        return True
    if _browser_full_tools_opt_in():
        return False
    if _is_browser_caller(request):
        return True
    return not _owner_credential_ok(authorization)


def _browser_safe_tool_list() -> list:
    return [
        {"name": name, "description": spec["description"],
         "inputSchema": spec["inputSchema"], "scope": "browser_read_only"}
        for name, spec in sorted(_BROWSER_SAFE_TOOLS.items())
    ]


def _rpc_result(rpc_id, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rpc_id, "result": result}


def _rpc_error(rpc_id, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": code, "message": message}}


def _tool_content(text: str, is_error: bool) -> Dict[str, Any]:
    """An MCP CallToolResult."""
    return {"content": [{"type": "text", "text": text}], "isError": bool(is_error)}


async def _call_browser_safe_tool(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    if name == "read_file":
        out = await _execute_read_file(arguments)
    elif name == "list_directory":
        out = await _execute_list_dir(arguments)
    else:
        out = await _execute_web_search(arguments)
    if out.get("success"):
        return _tool_content(out.get("result", ""), False)
    return _tool_content(json.dumps({"error": out.get("error", "tool failed"), "tool": name}), True)


@app.post("/mcp")
async def mcp_jsonrpc(request: Request, authorization: Optional[str] = Header(None)):
    """JSON-RPC 2.0 MCP surface: ``tools/list`` and ``tools/call`` (contract C1).

    Origin: absent, a first-party/loopback origin, or a PINNED awconnect extension
    id; anything else is 403 (an arbitrary extension id is admitted only on the
    discovery-only GET /mcp/tools). tools/call additionally needs a loopback caller
    or the enrolled bearer; only a direct, credentialed (or opted-in) loopback caller
    gets past the read-only tool set (see `_restricted_tool_caller`).
    """
    origin = (request.headers.get("origin") or "").strip()
    if origin and not _origin_allowed(origin) and not _pinned_extension_origin(origin):
        raise HTTPException(403, "cross-origin browser request not permitted")
    if not origin and (request.headers.get("sec-fetch-site") or "").strip().lower() == "cross-site":
        raise HTTPException(403, "cross-site browser request not permitted")
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "invalid JSON-RPC body")
    if not isinstance(body, dict):
        raise HTTPException(400, "invalid JSON-RPC body")
    method = body.get("method")
    rpc_id = body.get("id")
    restricted = _restricted_tool_caller(request, authorization)

    if method == "tools/list":
        # A restricted caller is shown what it can actually call, so a model driven
        # from the browser is never offered write_file/run_command only to be refused.
        tools = _browser_safe_tool_list() if restricted else _list_node_tools()
        return _rpc_result(rpc_id, {"tools": tools})

    if method == "tools/call":
        # Execution: the same loopback-or-enrolled-bearer gate as /v1/*, with the
        # pinned extension origin admitted (already Origin-checked above).
        _install_gate(request, authorization, allow_extension=True)
        params = body.get("params") or {}
        if not isinstance(params, dict):
            return _rpc_error(rpc_id, -32602, "params must be an object")
        raw_name = params.get("name")
        if raw_name is not None and not isinstance(raw_name, str):
            return _rpc_error(rpc_id, -32602, "params.name must be a string")
        name = (raw_name or "").strip()
        arguments = params.get("arguments") or {}
        if not name:
            return _rpc_error(rpc_id, -32602, "params.name is required")
        if not isinstance(arguments, dict):
            return _rpc_error(rpc_id, -32602, "params.arguments must be an object")
        safe_name = _BROWSER_SAFE_ALIASES.get(name, name)

        if restricted:
            if safe_name not in _BROWSER_SAFE_TOOLS:
                logger.warning("Refused browser/remote tools/call of %r (node tool scope rule)", name)
                return _rpc_error(
                    rpc_id, -32601,
                    f"tool '{name}' is not callable here: without an owner credential this "
                    f"node exposes read-only filesystem and web search only. Use the "
                    f"authenticated `awnode mcp` server, send the enrolled bearer from a "
                    f"local non-browser process, or opt in with {BROWSER_FULL_TOOLS_ENV}=1",
                )
            return _rpc_result(rpc_id, await _call_browser_safe_tool(safe_name, arguments))

        from awnode.mcp_server import _mode_allows_scope, invoke_registered_tool
        try:
            registry = _node_registry()
        except Exception as e:  # noqa: BLE001 -- a broken tools package must not 500 the gateway
            logger.warning("Tool discovery failed: %s", e)
            registry = {}
        info = registry.get(name)
        if info is None and name in _BROWSER_SAFE_ALIASES:
            name, info = safe_name, registry.get(safe_name)
        if info is None:
            if safe_name == "web_search":
                # Not a registry tool; the node serves it itself.
                return _rpc_result(rpc_id, await _call_browser_safe_tool(safe_name, arguments))
            return _rpc_error(rpc_id, -32601, f"unknown tool: {name}")
        await _state.refresh()
        if not _mode_allows_scope(_node_mcp_mode(), info["scope"]):
            return _rpc_error(
                rpc_id, -32601,
                f"tool '{name}' (scope {info['scope']}) is not available in this node's mode",
            )
        text, is_error = await invoke_registered_tool(name, info, arguments)
        return _rpc_result(rpc_id, _tool_content(text, is_error))

    return _rpc_error(rpc_id, -32601, f"method not found: {method}")


# ── Pack install (marketplace `adk`-method → in-browser) ───────────
#
# Materializes a BUNDLED adk agent pack into ~/.aither/agents/<pack> and marks
# it required, so the AitherConnect "Install" button actually installs instead
# of just showing a command. Mirrors the proven fail-closed logic of awdk
# it required, so the Awconnect "Install" button actually installs instead
# of just showing a command. Mirrors the proven fail-closed logic of aither-adk
# admin_api /admin/packs/apply:
#   - only packs BUNDLED with the node's adk build are installable (the safety
#     moat — never an arbitrary path/upload); unknown pack -> 404 + available list
#   - the extension falls back to the copyable `adk install pack/<id>` command
#     for registry/community packs this endpoint doesn't carry.
# Gate: loopback callers pass; a non-loopback caller needs the enrolled bearer
# (same contract as /chat) — a browser install must not be drivable from the LAN.


def _adk_packs_dir() -> Optional[Path]:
    try:
        import importlib.util
        spec = importlib.util.find_spec("adk")
        if not spec or not spec.origin:
            return None
        d = Path(spec.origin).parent / "packs"
        return d if d.is_dir() else None
    except Exception:
        return None


def _bundled_packs() -> list:
    d = _adk_packs_dir()
    if not d:
        return []
    return sorted(p.name for p in d.glob("*") if (p / "agent.yaml").exists())


def _installed_packs() -> list:
    agents_dir = Path(os.environ.get("AITHER_HOME", str(Path.home() / ".aither"))) / "agents"
    if not agents_dir.is_dir():
        return []
    return sorted(p.name for p in agents_dir.glob("*") if (p / "agent.yaml").exists())


def _install_gate(
    request: Request, authorization: Optional[str], allow_extension: bool = False,
) -> None:
    """Loopback passes; remote caller needs the enrolled bearer. Fail-closed.

    ``allow_extension`` additionally admits a PINNED awconnect extension origin
    (contract C1). It widens only the Origin check; the loopback/bearer check below
    applies to the extension exactly as it does to a first-party page.
    """
    import hmac
    # CSRF / drive-by defense, applied BEFORE the loopback pass: a POST with no custom
    # headers is CORS-simple, so the browser sends it without a preflight and the
    # loopback check alone would execute it for any site the owner has open. A browser
    # always stamps Origin on a cross-origin POST/PUT; a foreign one is refused here
    # even from loopback. Origin-less callers (CLI, curl, adk) are unaffected.
    origin = (request.headers.get("origin") or "").strip()
    if origin and not _origin_allowed(origin) and not (
        allow_extension and _pinned_extension_origin(origin)
    ):
        raise HTTPException(403, "cross-origin browser request not permitted")
    if not origin and (request.headers.get("sec-fetch-site") or "").lower() == "cross-site":
        raise HTTPException(403, "cross-site browser request not permitted")
    client_ip = _get_client_ip(request, request.headers.get("x-forwarded-for"))
    # A same-host tunnel (awtunnel/cloudflared) forwards a REMOTE client to
    # 127.0.0.1, so a loopback peer address alone does not prove the caller is
    # local. `_is_proxied` is the same rule `_restricted_tool_caller` uses; without
    # it this owner gate admits any internet client a tunnel forwards here.
    if _is_local_client(client_ip) and not _is_proxied(request):
        return
    token = _get_enrolled_bearer_token()
    provided = authorization[7:].strip() if (authorization or "").startswith("Bearer ") else ""
    if token and provided and hmac.compare_digest(provided, token):
        return
    raise HTTPException(403, "requires a loopback caller or the enrolled bearer token")


@app.get("/packs/installed", dependencies=[Depends(_require_node_owner)])
async def packs_installed():
    """List bundled (installable) and installed agent packs — powers the
    marketplace's data-driven 'Installed' state instead of per-pack probes."""
    return {"bundled": _bundled_packs(), "installed": _installed_packs()}


def _toolpacks_dir() -> Path:
    """Where sovereign-installed tool packs land — the dir ToolPackLoader scans."""
    return Path(os.environ.get("AITHER_PACKS_DIR", str(Path.home() / ".aitheros" / "packs")))


def _safe_extract_toolpack(blob: bytes, dest_root: Path, pack: str) -> Path:
    """Extract a downloaded tool-pack .tar.gz into ``dest_root/<pack>`` SAFELY.

    Fail-closed against tar path-traversal (CVE-2007-4559 class): every member
    must be a regular file or dir, carry no absolute path / ``..`` segment / link,
    and resolve to stay inside the destination. Rejects the whole archive on any
    bad member rather than skipping it. Returns the installed pack dir."""
    import io
    import tarfile
    import shutil

    dest = (dest_root / pack).resolve()
    dest_root = dest_root.resolve()
    if dest_root not in dest.parents and dest != dest_root:
        raise HTTPException(400, "invalid pack destination")
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        members = tar.getmembers()
        if not members:
            raise HTTPException(502, "empty pack archive")
        saw_manifest = False
        for m in members:
            if m.islnk() or m.issym() or m.isdev():
                raise HTTPException(400, f"unsafe archive member (link/dev): {m.name}")
            if not (m.isfile() or m.isdir()):
                raise HTTPException(400, f"unsafe archive member type: {m.name}")
            name = m.name.replace("\\", "/")
            if name.startswith("/") or ".." in name.split("/"):
                raise HTTPException(400, f"unsafe archive path: {m.name}")
            target = (dest_root / name).resolve()
            if dest_root not in target.parents and target != dest_root:
                raise HTTPException(400, f"archive path escapes destination: {m.name}")
            if name.split("/")[-1] == ".toolpack.yaml":
                saw_manifest = True
        if not saw_manifest:
            raise HTTPException(502, "archive is not a tool pack (no .toolpack.yaml)")
        # Members validated — extract into a temp sibling, then atomically swap.
        staging = dest.parent / f".{pack}.incoming"
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True)
        try:
            # filter="data" is a SECOND fail-closed layer (Py3.12+): it rejects
            # absolute paths, traversal, and links independently of the manual
            # member validation above.
            try:
                tar.extractall(staging, filter="data")
            except TypeError:  # pragma: no cover — very old Python without filter=
                tar.extractall(staging)  # noqa: S202 — members individually validated above
            extracted = staging / pack
            if not extracted.is_dir():
                raise HTTPException(502, "archive did not contain the expected pack dir")
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            shutil.move(str(extracted), str(dest))
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    return dest


async def _install_registry_toolpack(pack: str, authorization: Optional[str]):
    """Try to install a NON-bundled pack from the marketplace's sovereign
    download endpoint. Returns a response dict on success, raises HTTPException
    for a definitive premium-refusal, or returns None when the pack isn't a
    downloadable registry pack (caller then falls through to the adk-hint 404)."""
    import httpx
    from .proxy import _verify

    # On-box the marketplace is plain HTTP on the fleet network; a sovereign
    # off-box node sets AITHER_MARKETPLACE_URL to the public https edge.
    base = os.environ.get(
        "AITHER_MARKETPLACE_URL", "http://aitheros-marketplace:8260"
    ).rstrip("/")
    url = f"{base}/v1/marketplace/packs/{pack}/download"
    headers = {}
    if authorization:
        headers["Authorization"] = authorization
    try:
        async with httpx.AsyncClient(timeout=30.0, verify=_verify(), follow_redirects=True) as c:
            resp = await c.get(url, headers=headers)
    except httpx.HTTPError:
        return None  # marketplace unreachable → not installable this way
    if resp.status_code == 404:
        return None  # unknown to the marketplace → fall through to adk hint
    if resp.status_code == 403:
        # Premium/entitlement-gated: source is not distributed — managed only.
        raise HTTPException(403, {
            "error": "premium_pack_managed_only",
            "pack": pack,
            "hint": "This pack is paid/entitlement-gated — install it on your "
                    "hosted agent via apply-pack, not on a sovereign node.",
        })
    if resp.status_code != 200:
        raise HTTPException(502, f"marketplace download failed: HTTP {resp.status_code}")
    dest = _safe_extract_toolpack(resp.content, _toolpacks_dir(), pack)
    return {
        "ok": True,
        "pack": pack,
        "kind": "tool_pack",
        "installed_to": str(dest),
        "reloaded": False,
        "note": "tool pack installed — restart the adk agent (or reload packs) to load its tools",
    }


@app.post("/packs/install")
async def packs_install(request: Request, authorization: Optional[str] = Header(default=None)):
    _install_gate(request, authorization)
    import shutil

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "invalid JSON body")
    if not isinstance(body, dict):
        raise HTTPException(400, "request body must be a JSON object")
    # Accept "pack", "id", or a marketplace "pack/<id>" form.
    raw_pack = body.get("pack") if "pack" in body else body.get("id")
    if raw_pack is not None and not isinstance(raw_pack, str):
        raise HTTPException(400, "pack must be a string")
    pack = (raw_pack or "").strip()
    if pack.startswith("pack/"):
        pack = pack[len("pack/"):]
    # Fail-closed name validation — no traversal, no separators (admin_api parity).
    if not pack or "/" in pack or "\\" in pack or pack.startswith("."):
        raise HTTPException(400, "valid pack name required")

    packs_dir = _adk_packs_dir()
    bundled = (packs_dir / pack) if packs_dir else None
    if not bundled or not (bundled / "agent.yaml").exists():
        # Not a bundled adk agent pack. Try the marketplace registry path
        # (free tool packs install sovereign; premium refuse → managed).
        registry = await _install_registry_toolpack(pack, authorization)
        if registry is not None:
            return registry
        # Neither bundled nor a downloadable registry pack.
        raise HTTPException(
            404,
            f"pack '{pack}' is not bundled with this node's adk build "
            f"(installable: {', '.join(_bundled_packs())}) and is not a free "
            f"registry tool pack; run `adk install pack/{pack}` if it is a "
            f"community pack, or apply it to your hosted agent if it is paid",
        )

    dest = Path(os.environ.get("AITHER_HOME", str(Path.home() / ".aither"))) / "agents" / pack
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(bundled, dest)
    except OSError as e:
        raise HTTPException(500, f"pack copy failed: {e}") from e

    # Best-effort: hot-apply to a running local adk agent so tools appear without
    # a restart (mirrors admin_api's reload). If no agent is running, the pack is
    # installed on disk and loads on next agent start — reported in the response.
    reloaded = False
    try:
        import httpx
        adk_admin = os.environ.get("AITHER_ADK_ADMIN_URL", "http://127.0.0.1:8790")
        async with httpx.AsyncClient(timeout=8.0) as c:
            r = await c.post(f"{adk_admin}/admin/packs/apply", json={"pack": pack})
            reloaded = r.status_code == 200
    except Exception:
        reloaded = False

    return {
        "ok": True,
        "pack": pack,
        "installed_to": str(dest),
        "reloaded": reloaded,
        "note": None if reloaded else "installed on disk — restart the adk agent to load its tools",
    }


# ── AitherNet presence ──────────────────────────────────────────


@app.get("/.well-known/aithernet/node.json")
async def aithernet_node_card():
    """This node's PRESENCE CARD, or 404 when it discloses nothing.

    Unauthenticated on purpose: that is what lets a stranger who has never met this
    node verify the card offline. What comes back is already redacted to the
    owner's disclosure bits and signed, so it carries nothing the owner did not
    choose to publish.

    A 404 is the ONE answer for: never published, withdrawn (tombstone), expired,
    visibility private, a stored card that fails its own verification, and any
    visibility narrower than the public we are serving to (``circle``/``mesh``).
    "This node discloses nothing" has exactly one shape, so a reader cannot
    distinguish "private" from "broken" -- and must not need to.
    """
    card = aithernet_presence.current_card(audience="public")
    if card is None:
        raise HTTPException(404, "this node publishes no presence card")
    return Response(
        content=aithernet_presence.served_bytes(card),
        media_type="application/json",
        headers={"Cache-Control": "no-cache"},
    )


@app.post("/net/publish", dependencies=[Depends(_require_node_owner)])
async def aithernet_publish(request: Request):
    """Owner-only: (re)assert this node's presence card from the JSON body.

    The body may set disclosure bits, visibility, lends, volunteering and the
    descriptive fields -- never identity, seq, timestamps or sig. Those are the
    SUBJECT of the assertion (this machine) and are derived here, so a payload
    cannot claim another node's id or backdate a sequence number.
    """
    raw = await request.body()
    try:
        body = json.loads(raw) if raw.strip() else {}
    except ValueError as e:
        raise HTTPException(400, f"publish body must be JSON: {e}") from e
    if not isinstance(body, dict):
        raise HTTPException(400, "publish body must be a JSON object")
    try:
        card = aithernet_presence.publish(body)
    except aithernet_presence.PresenceError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "card": card}


@app.post("/net/withdraw", dependencies=[Depends(_require_node_owner)])
async def aithernet_withdraw():
    """Owner-only: publish a signed tombstone (seq + 1) so the next read is a 404."""
    try:
        stone = aithernet_presence.withdraw()
    except aithernet_presence.PresenceError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "tombstone": stone}


# ── License & Subscription ─────────────────────────────────────


@app.get("/license", dependencies=[Depends(_require_node_owner)])
async def license_status():
    """Get current subscription/license status and entitlements."""
    lic = get_license_manager()
    return lic.to_dict()


@app.post("/license/validate", dependencies=[Depends(_require_node_owner)])
async def license_validate():
    """Force re-validation of subscription against ACTA."""
    lic = get_license_manager()
    result = await lic.validate(force=True)
    return {**result, "entitlement": lic.to_dict()}


# ── Portal UI Proxy ────────────────────────────────────────────


PORTAL_URL = os.environ.get("AITHER_PORTAL_URL", "https://app.aitherium.com")


@app.get("/")
async def portal_redirect():
    """Redirect browser to portal with auto-auth."""
    from fastapi.responses import HTMLResponse

    api_key = API_KEY or SYNC_API_KEY
    sync = get_sync_client()  # used by the HTML below (sync.endpoint.hostname)

    # Serve a landing page that redirects to portal with auth context
    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>awnode</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
               background: #0a0a0f; color: #e0e0e0; display: flex; align-items: center;
               justify-content: center; height: 100vh; margin: 0; }}
        .card {{ background: #13131a; border: 1px solid #2a2a3a; border-radius: 12px;
                 padding: 40px; max-width: 480px; text-align: center; }}
        h1 {{ color: #7c6bff; margin-bottom: 8px; }}
        .status {{ font-size: 14px; color: #888; margin-bottom: 24px; }}
        a.btn {{ display: inline-block; background: #7c6bff; color: white; padding: 12px 32px;
                 border-radius: 8px; text-decoration: none; font-weight: 600; margin: 8px; }}
        a.btn:hover {{ background: #6b5ce7; }}
        a.secondary {{ background: #2a2a3a; }}
        .info {{ font-size: 13px; color: #666; margin-top: 20px; }}
    </style>
</head>
<body>
    <div class="card">
        <h1>awnode</h1>
        <div class="status">
            Mode: {_state.mode} &bull;
            Plan: {get_license_manager().entitlement.resolved_plan} &bull;
            Node: {sync.endpoint.hostname or 'local'}
        </div>
        <a class="btn" href="{PORTAL_URL}?node=localhost:{NODE_PORT}&key={api_key[:8] + '...' if api_key else 'none'}"
           target="_blank">Open Portal Dashboard</a>
        <br>
        <a class="btn secondary" href="/status">API Status</a>
        <a class="btn secondary" href="/license">License</a>
        <a class="btn secondary" href="/config">Config</a>
        <div class="info">
            MCP endpoint: <code>http://localhost:{NODE_PORT}/sse</code><br>
            API docs: <a href="/docs" style="color:#7c6bff">/docs</a>
        </div>
    </div>
</body>
</html>"""
    return HTMLResponse(content=html)


# ── OpenAI-compatible inference surface ────────────────────────────
#
# Lets any OpenAI-style client (the Awconnect extension's provider tier,
# curl, SDKs) talk to the node directly. Model routing:
#   - model starting with "bonsai"  -> Bonsai llama.cpp server
#   - anything else                 -> best available OpenAI-compatible
#     backend (vllm > llamacpp > bonsai > lmstudio)
# Streaming responses are relayed chunk-for-chunk (SSE passthrough).


def _openai_backend_for(model: str) -> Optional[str]:
    m = (model or "").lower()
    if MODE == "cloud":
        return ELYSIUM_URL if _state.cloud else None
    # THE OPERATOR'S OWN BACKEND IS RUNG 0. Checked before the model-name special case
    # as well: someone who configured a backend configured it for every turn, and a
    # browser that asks for "bonsai" by habit should not be the thing that silently
    # routes them somewhere else. `_resolve_backend_model` rewrites the model id to the
    # one they configured, so a name this backend does not serve does not 404.
    if _state.custom and _CUSTOM["base_url"]:
        return _CUSTOM["base_url"]
    if m.startswith("bonsai"):
        return BONSAI_URL if _state.bonsai else None
    # Cloud/OAuth/Antigravity model prefixes route to local-bridge (:8287) when
    # running, even alongside a local small-model server like AitherCore (:8000).
    if _state.local_bridge and _is_bridge_model(m):
        return LOCAL_BRIDGE_URL
    if _state.vllm:
        return VLLM_URL
    if _state.aithercore:
        return AITHERCORE_URL
    if _state.llamacpp:
        return LLAMACPP_URL
    if _state.bonsai:
        return BONSAI_URL
    if _state.lmstudio:
        return LMSTUDIO_URL
    if _state.local_bridge:
        return LOCAL_BRIDGE_URL
    if _state.config_inference and _state.config_inference_url:
        return _state.config_inference_url
    if MODE != "local" and _state.cloud:
        return ELYSIUM_URL
    return None


_UNPINNED_MODELS = {"", "auto", "default"}


async def _resolve_backend_model(
    base: str, model: str, caller_authorization: Optional[str] = None
) -> str:
    """Rewrite unpinned model names ('auto') to what the backend actually serves.

    The Awconnect extension sends model="auto" in node tier; vLLM and
    llama.cpp 404 on unknown model ids, so resolve to the first served model.
    """
    import httpx

    # The custom backend serves what its OWNER configured, and the caller's model id is
    # usually a Bonsai name the browser inherited from the in-browser catalogue. Rewrite
    # it here rather than letting the upstream 404 on a name it never heard of.
    if _CUSTOM["base_url"] and base.rstrip("/") == _CUSTOM["base_url"] and _CUSTOM["model"]:
        return _CUSTOM["model"]
    if model.lower() not in _UNPINNED_MODELS:
        return model
    if base == BONSAI_URL:
        return BONSAI_MODEL
    try:
        async with httpx.AsyncClient(timeout=5.0) as c:
            r = await c.get(
                _openai_endpoint(base, "/v1/models"),
                headers=_upstream_auth_headers(base, caller_authorization=caller_authorization),
            )
            data = r.json().get("data") or []
            if data:
                for entry in data:
                    if (
                        isinstance(entry, dict)
                        and entry.get("accessible", True)
                        and entry.get("id")
                    ):
                        return entry["id"]
                return data[0].get("id") or model
    except (httpx.HTTPError, ValueError):
        pass
    if base and ELYSIUM_URL and _strip_v1_suffix(base) == _strip_v1_suffix(ELYSIUM_URL):
        return "aitherbits-4b-v2"
    return model


@app.post("/v1/chat/completions", dependencies=[Depends(_require_node_owner_or_extension)])
async def openai_chat_completions(request: Request):
    import httpx

    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(400, "invalid JSON body")
    if not isinstance(payload, dict):
        raise HTTPException(400, "body must be a JSON object")

    caller_auth = request.headers.get("authorization")
    model = str(payload.get("model") or "")
    base = _openai_backend_for(model)
    if not base:
        await _state.refresh()
        base = _openai_backend_for(model)
    if not base:
        raise HTTPException(
            503,
            "no OpenAI-compatible backend available "
            "(start AitherCore, local-bridge, Bonsai/llama.cpp, vLLM, LM Studio, or ensure Elysium is reachable)",
        )
    if base == BONSAI_URL and not model.lower().startswith("bonsai"):
        # llama.cpp serves exactly one model; normalize the name for it
        payload["model"] = BONSAI_MODEL
    else:
        payload["model"] = await _resolve_backend_model(
            base, model, caller_authorization=caller_auth
        )

    url = _openai_endpoint(base, "/v1/chat/completions")
    # Custom key (or safe caller Authorization when custom key is unset) goes ONLY to
    # the operator's custom host; Elysium gets API_KEY when set and no Authorization
    # header in anonymous free-tier mode; local backends get none.
    up_headers = _upstream_auth_headers(base, caller_authorization=caller_auth)
    read_timeout = _backend_timeout()
    if bool(payload.get("stream")):
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=read_timeout, write=60.0, pool=5.0)
        )
        try:
            upstream = await client.send(
                client.build_request("POST", url, json=payload, headers=up_headers), stream=True
            )
        except httpx.HTTPError as e:
            await client.aclose()
            raise HTTPException(502, f"inference backend error: {e}") from e

        async def _relay():
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            finally:
                await upstream.aclose()
                await client.aclose()

        return StreamingResponse(
            _relay(),
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "text/event-stream"),
        )

    async with httpx.AsyncClient(timeout=read_timeout) as c:
        try:
            r = await c.post(url, json=payload, headers=up_headers)
        except httpx.HTTPError as e:
            raise HTTPException(502, f"inference backend error: {e}") from e
        return Response(
            content=r.content,
            status_code=r.status_code,
            media_type=r.headers.get("content-type", "application/json"),
        )


_MODEL_METADATA_FIELDS = (
    "max_model_len",
    "context_length",
    "context_window",
    "meta",
    "capabilities",
    "input_modalities",
)


@app.get("/v1/models", dependencies=[Depends(_require_node_owner_or_extension)])
async def openai_models(request: Request):
    """Aggregate models across available OpenAI-compatible backends."""
    import httpx

    caller_auth = request.headers.get("authorization")
    models = []
    seen = set()
    backends = []
    if MODE == "cloud":
        if _state.cloud:
            backends.append(("cloud", ELYSIUM_URL))
    else:
        if _state.custom and _CUSTOM["base_url"]:
            backends.append(("custom", _CUSTOM["base_url"]))
        if _state.bonsai:
            backends.append(("bonsai", BONSAI_URL))
        if _state.vllm:
            backends.append(("vllm", VLLM_URL))
        if _state.aithercore:
            backends.append(("aithercore", AITHERCORE_URL))
        if _state.llamacpp:
            backends.append(("llamacpp", LLAMACPP_URL))
        if _state.lmstudio:
            backends.append(("lmstudio", LMSTUDIO_URL))
        if _state.local_bridge:
            backends.append(("local-bridge", LOCAL_BRIDGE_URL))
        if _state.config_inference and _state.config_inference_url:
            backends.append(("config", _state.config_inference_url))
        if not backends and MODE != "local" and _state.cloud:
            backends.append(("cloud", ELYSIUM_URL))

    custom_added = 0
    async with httpx.AsyncClient(timeout=5.0) as c:
        for backend, base in backends:
            try:
                r = await c.get(
                    _openai_endpoint(base, "/v1/models"),
                    headers=_upstream_auth_headers(base, caller_authorization=caller_auth),
                )
                if r.status_code != 200:
                    continue
                for entry in (r.json().get("data") or r.json().get("models") or []):
                    if not isinstance(entry, dict):
                        continue
                    if backend == "cloud" and not API_KEY and entry.get("accessible") is False:
                        continue
                    mid = entry.get("id") or entry.get("name") or entry.get("model")
                    if mid and mid not in seen:
                        seen.add(mid)
                        item: Dict[str, Any] = {
                            "id": mid,
                            "object": "model",
                            "owned_by": backend,
                        }
                        for field in _MODEL_METADATA_FIELDS:
                            if field in entry and entry[field] is not None:
                                item[field] = entry[field]
                        models.append(item)
                        if backend == "custom":
                            custom_added += 1
            except (httpx.HTTPError, ValueError):
                continue

    if _state.custom and _CUSTOM["base_url"] and not custom_added and _CUSTOM["model"]:
        mid = _CUSTOM["model"]
        if mid not in seen:
            seen.add(mid)
            models.append({"id": mid, "object": "model", "owned_by": "custom"})

    return {"object": "list", "data": models}


# ── Browser proxy plane (allowlisted host-service reverse proxy) ──────
app.include_router(proxy_router)


@app.get("/endpoints", dependencies=[Depends(_require_node_owner)])
async def list_fleet_endpoints():
    """List all endpoints in this workspace's fleet (proxied from cloud)."""
    import httpx as _httpx

    if not SYNC_API_KEY:
        return {"error": "No API key configured", "endpoints": []}

    from awnode.sync import GATEWAY_URL

    try:
        async with _httpx.AsyncClient(timeout=10.0) as c:
            r = await c.get(
                f"{GATEWAY_URL}/v1/endpoints",
                headers={"Authorization": f"Bearer {SYNC_API_KEY}"},
            )
            if r.status_code == 200:
                return r.json()
            return {"error": f"HTTP {r.status_code}", "endpoints": []}
    except Exception as e:
        return {"error": str(e), "endpoints": []}


# ── Read-Only MCP Tool Surface (Hardened Authentication) ──────────────────


def _get_enrolled_bearer_token() -> Optional[str]:
    """Read the enrolled account bearer token from ~/.aither/sync_state.json.

    Returns the token if present and valid, None otherwise.
    """
    try:
        aither_home = Path(os.environ.get("AITHER_HOME", str(Path.home() / ".aither")))
        sync_state_file = aither_home / "sync_state.json"

        if not sync_state_file.exists():
            return None

        data = json.loads(sync_state_file.read_text(encoding="utf-8"))
        return data.get("tenant_scoped_token") or data.get("api_token") or data.get("token")
    except Exception as e:
        logger.debug(f"Failed to read enrolled token from sync_state.json: {e}")
        return None


def _is_loopback_client(request) -> bool:
    """Check if the direct client connection is from loopback.

    Uses request.client.host (the direct peer), NOT X-Forwarded-For,
    because X-Forwarded-For is trivially spoofable by non-browser clients.
    """
    if not request.client:
        return False

    client_host = request.client.host
    # IPv4 loopback
    if client_host == "127.0.0.1":
        return True
    # IPv6 loopback
    if client_host in ("::1", "localhost"):
        return True
    return False


def _check_file_access_auth(request) -> bool:
    """Gate filesystem access with non-spoofable authentication.

    Rules:
    1. Direct loopback clients (127.0.0.1, ::1) without proxy headers are allowed.
    2. Non-loopback or proxied clients must present a valid Bearer token
       (enrolled account token or AWNODE_API_KEY).
    3. Origin header stays as defense-in-depth but is NOT the sole control.

    Returns True if access is granted, False otherwise.
    """
    # Direct unproxied loopback is permitted
    if _is_loopback_client(request) and not _is_proxied(request):
        return True

    # Non-loopback or proxied: require enrolled bearer token or AWNODE_API_KEY
    auth_header = request.headers.get("authorization", "").strip()
    if not auth_header:
        return False

    # Parse "Bearer <token>"
    if not auth_header.lower().startswith("bearer "):
        return False

    presented_token = auth_header[7:].strip()
    if not presented_token:
        return False

    import hmac
    candidates = [
        _get_enrolled_bearer_token(),
        os.environ.get("AWNODE_API_KEY", "").strip(),
    ]
    for tok in candidates:
        if not tok:
            continue
        try:
            if hmac.compare_digest(presented_token, tok):
                return True
        except Exception as e:
            logger.debug(f"Bearer token comparison failed: {e}")

    logger.debug("No matching enrolled token or AWNODE_API_KEY for file access auth")
    return False


def _check_origin(request) -> bool:
    """Verify the request Origin is a pinned first-party https origin or loopback.

    This is defense-in-depth — browsers enforce CORS, so a spoofed Origin
    indicates a non-browser client. File tools already gate on bearer token
    for non-loopback, so origin mismatch is a second signal.
    """
    return _origin_allowed(request.headers.get("origin", ""))


# Browser-extension origins. A web page cannot forge these: Chrome/Firefox set
# them only for requests made by an installed extension's own pages / service
# worker. The first-party awconnect extension (MV3 service worker) lists this
# node's tools via GET /mcp/tools with `Origin: chrome-extension://<id>`.
# AWNODE_EXTENSION_IDS (comma-separated) pins the accepted ids; unset, any
# extension id is accepted (awconnect ships unpacked/dev builds with varying ids).
_EXTENSION_SCHEMES = ("chrome-extension", "moz-extension", "safari-web-extension")


def _is_allowed_extension_origin(request) -> bool:
    """True when the Origin is a browser-extension origin (optionally pinned)."""
    origin = request.headers.get("origin", "").strip().lower()
    if not origin:
        return False
    parsed = urlparse(origin)
    if parsed.scheme not in _EXTENSION_SCHEMES:
        return False
    ext_id = parsed.netloc
    if not ext_id or not re.fullmatch(r"[a-z0-9-]{1,64}", ext_id):
        return False
    pinned = _env_extension_ids()
    # The published awconnect ids are always ours, pinned or not.
    return not pinned or ext_id in pinned or ext_id in PINNED_EXTENSION_IDS


def _normalize_path(requested_path: str):
    """Resolve and validate a path against the allowed root.

    Returns (resolved_path, is_valid) tuple.
    - resolved_path: The absolute path after symlink resolution
    - is_valid: True if the path is within the allowed root

    Uses AITHERNODE_FS_ROOT (default: ~/AitherShared).
    Symlink escapes and parent-directory traversals are blocked.
    """
    if not isinstance(requested_path, str):
        return Path(""), False

    fs_root_path = AITHERNODE_FS_ROOT.resolve()

    try:
        # Resolve the requested path
        if requested_path.startswith("/") or requested_path.startswith("\\"):
            requested = Path(requested_path)
        else:
            requested = Path(fs_root_path) / requested_path

        # Resolve symlinks to detect escape attempts
        resolved = requested.resolve()

        # Verify resolved path is under the root
        try:
            resolved.relative_to(fs_root_path)
            return resolved, True
        except ValueError:
            # Path escapes the allowed root
            return resolved, False
    except Exception:
        return Path(""), False


class MCPToolRequest(BaseModel):
    tool: str
    arguments: Optional[Dict[str, Any]] = None
    context: Optional[Dict[str, Any]] = None


@app.post("/mcp/execute")
async def mcp_execute(tool_req: MCPToolRequest, http_request: Request):
    """Execute a read-only MCP tool (read_file, list_dir, web_search only).

    File tools (read_file, list_dir):
      - Gate on NON-SPOOFABLE authentication (loopback + bearer token for non-loopback)
      - Origin header is defense-in-depth but not the sole control

    Web search:
      - Same non-spoofable auth as the file tools: search is egress, so a
        non-loopback caller without the enrolled bearer must not be able to
        make this node fetch. The origin backstop also still applies.
    """
    tool_name = tool_req.tool
    arguments = tool_req.arguments or {}

    # Browser drive-by / cross-site defense (consistent across /chat, /mcp, /mcp/execute).
    origin = (http_request.headers.get("origin") or "").strip()
    if origin and not _check_origin(http_request):
        logger.warning(
            "Denied /mcp/execute: cross-origin browser request from %s (origin %r)",
            http_request.client.host if http_request.client else "?",
            http_request.headers.get("origin", ""),
        )
        raise HTTPException(403, "Access denied: cross-origin browser request not permitted")
    sec_fetch = (http_request.headers.get("sec-fetch-site") or "").strip().lower()
    if not origin and sec_fetch == "cross-site":
        raise HTTPException(403, "Access denied: cross-site browser request not permitted")

    # File tools: require non-spoofable auth
    if tool_name in ("read_file", "list_dir"):
        if not _check_file_access_auth(http_request):
            raise HTTPException(403, "Access denied: loopback or valid bearer token required")
        # Browser drive-by defense. A request carrying an Origin header IS a browser
        # request; loopback auth passes for EVERY local browser, so a foreign Origin
        # here means another site is calling us cross-origin — deny it (CORS should
        # already have blocked the preflight; this backstops non-preflighted paths).
        # Origin-less callers (local CLI tools, curl) fall through the loopback/bearer
        # gate as before.
        origin_present = bool(http_request.headers.get("origin", "").strip())
        if origin_present and not _check_origin(http_request):
            logger.warning(
                "Denied file access: cross-origin browser request from %s (origin %r)",
                http_request.client.host if http_request.client else "?",
                http_request.headers.get("origin", ""),
            )
            raise HTTPException(403, "Access denied: cross-origin browser request not permitted")

    # Web search: egress, so the same non-spoofable gate as the file tools.
    # (Audit fix 2026-10-06: this was origin-header-only, and a non-browser
    # caller forges that header trivially.)
    elif tool_name == "web_search":
        if not _check_file_access_auth(http_request):
            raise HTTPException(403, "Access denied: loopback or valid bearer token required")
        origin_present = bool(http_request.headers.get("origin", "").strip())
        if origin_present and not _check_origin(http_request):
            raise HTTPException(403, "Access denied: cross-origin browser request not permitted")

    # Whitelist check — only allow read-only tools
    if tool_name == "read_file":
        return await _execute_read_file(arguments)
    elif tool_name == "list_dir":
        return await _execute_list_dir(arguments)
    elif tool_name == "web_search":
        return await _execute_web_search(arguments)
    else:
        return {
            "success": False,
            "result": "",
            "error": f"Tool '{tool_name}' not available. Allowed tools: read_file, list_dir, web_search",
            "artifacts": [],
        }


async def _execute_read_file(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Execute read_file tool with path jail enforcement."""
    path = arguments.get("path", "")
    offset = arguments.get("offset", 0)
    limit = arguments.get("limit", 0)

    if path is None or path == "":
        return {
            "success": False,
            "result": "",
            "error": "Missing required parameter: path",
            "artifacts": [],
        }
    if not isinstance(path, str):
        return {
            "success": False,
            "result": "",
            "error": "Invalid parameter: path must be a string",
            "artifacts": [],
        }
    if (
        isinstance(offset, bool)
        or not isinstance(offset, int)
        or offset < 0
        or isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 0
    ):
        return {
            "success": False,
            "result": "",
            "error": "Invalid parameter: offset and limit must be non-negative integers",
            "artifacts": [],
        }

    # Path jail check
    resolved, is_valid = _normalize_path(path)
    if not is_valid:
        return {
            "success": False,
            "result": "",
            "error": "Access denied: path escapes allowed root",
            "artifacts": [],
        }

    if not resolved.exists():
        return {
            "success": False,
            "result": "",
            "error": f"File not found: {path}",
            "artifacts": [],
        }

    if not resolved.is_file():
        return {
            "success": False,
            "result": "",
            "error": f"Not a file: {path}",
            "artifacts": [],
        }

    try:
        text = resolved.read_text(encoding="utf-8", errors="replace")
    except PermissionError:
        return {
            "success": False,
            "result": "",
            "error": f"Permission denied: {path}",
            "artifacts": [],
        }
    except Exception as e:
        return {
            "success": False,
            "result": "",
            "error": f"Failed to read file: {e}",
            "artifacts": [],
        }

    lines = text.splitlines(keepends=True)
    total_lines = len(lines)

    if offset > 0 or limit > 0:
        start = min(offset, total_lines)
        end = start + limit if limit > 0 else total_lines
        lines = lines[start:end]

    content = "".join(lines)

    result = json.dumps({
        "path": str(resolved),
        "content": content,
        "total_lines": total_lines,
        "lines_returned": len(lines),
        "offset": offset,
    })

    return {
        "success": True,
        "result": result,
        "artifacts": [],
    }


async def _execute_list_dir(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Execute list_dir tool with path jail enforcement."""
    path = arguments.get("path", ".")
    pattern = arguments.get("pattern", "*")
    recursive = arguments.get("recursive", False)

    if not isinstance(path, str) or not path:
        return {
            "success": False,
            "result": "",
            "error": "Invalid parameter: path must be a non-empty string",
            "artifacts": [],
        }
    if pattern is not None and not isinstance(pattern, str):
        return {
            "success": False,
            "result": "",
            "error": "Invalid parameter: pattern must be a string",
            "artifacts": [],
        }
    if not isinstance(recursive, bool):
        return {
            "success": False,
            "result": "",
            "error": "Invalid parameter: recursive must be a boolean",
            "artifacts": [],
        }

    # Path jail check
    resolved, is_valid = _normalize_path(path)
    if not is_valid:
        return {
            "success": False,
            "result": "",
            "error": "Access denied: path escapes allowed root",
            "artifacts": [],
        }

    if not resolved.exists():
        return {
            "success": False,
            "result": "",
            "error": f"Directory not found: {path}",
            "artifacts": [],
        }

    if not resolved.is_dir():
        return {
            "success": False,
            "result": "",
            "error": f"Not a directory: {path}",
            "artifacts": [],
        }

    # The jail covers `path` only; `pattern` goes to pathlib's glob, which happily
    # follows '..' segments and absolute patterns out of the root ('../../*',
    # '../**/*' enumerates the owner's home). Refuse those outright.
    pattern = str(pattern or "*")
    parts = pattern.replace("\\", "/").split("/")
    if (
        pattern.startswith(("/", "\\"))
        or re.match(r"^[A-Za-z]:", pattern)
        or any(part == ".." for part in parts)
    ):
        return {
            "success": False,
            "result": "",
            "error": "Access denied: pattern escapes allowed root",
            "artifacts": [],
        }
    fs_root = AITHERNODE_FS_ROOT.resolve()

    try:
        if recursive:
            entries = list(resolved.rglob(pattern))
        else:
            entries = list(resolved.glob(pattern))

        files = []
        dirs = []

        for entry in sorted(entries):
            # Belt and braces: a symlink inside the root can still point out of it.
            try:
                entry.resolve().relative_to(fs_root)
            except (ValueError, OSError):
                continue
            rel = str(entry.relative_to(resolved))
            if entry.is_file():
                files.append({
                    "name": entry.name,
                    "path": rel,
                    "size": entry.stat().st_size,
                })
            elif entry.is_dir():
                dirs.append({
                    "name": entry.name,
                    "path": rel,
                })

        result = json.dumps({
            "path": str(resolved),
            "pattern": pattern,
            "recursive": recursive,
            "files": files,
            "directories": dirs,
            "total": len(files) + len(dirs),
        })

        return {
            "success": True,
            "result": result,
            "artifacts": [],
        }
    except Exception as e:
        return {
            "success": False,
            "result": "",
            "error": f"Failed to list directory: {e}",
            "artifacts": [],
        }


async def _execute_web_search(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Execute web_search tool using DuckDuckGo."""
    query = arguments.get("query", "")
    limit = arguments.get("limit", 5)

    if not isinstance(query, str):
        return {
            "success": False,
            "result": "",
            "error": "Invalid parameter: query must be a string",
            "artifacts": [],
        }
    if not query.strip():
        return {
            "success": False,
            "result": "",
            "error": "Missing required parameter: query",
            "artifacts": [],
        }
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        return {
            "success": False,
            "result": "",
            "error": "Invalid parameter: limit must be a positive integer",
            "artifacts": [],
        }

    try:
        import httpx
        import re

        # Query DuckDuckGo HTML endpoint
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            resp = await client.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers={"User-Agent": "awnode/1.0"},
            )
            resp.raise_for_status()
            text = resp.text

        # Parse results from HTML (simple regex extraction)
        results = []
        links = re.findall(r'class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>', text)
        snippets = re.findall(r'class="result__snippet">(.*?)</(?:div|a)', text, re.DOTALL)

        for i, (url, title) in enumerate(links[:limit]):
            snippet = snippets[i].strip() if i < len(snippets) else ""
            # Clean HTML tags
            title = re.sub(r'<[^>]+>', '', title).strip()
            snippet = re.sub(r'<[^>]+>', '', snippet).strip()

            # Decode DuckDuckGo redirect URL if needed
            if "uddg=" in url:
                try:
                    from urllib.parse import unquote, parse_qs, urlparse
                    parsed = urlparse(url)
                    params = parse_qs(parsed.query)
                    if "uddg=" in params:
                        url = unquote(params["uddg"][0])
                except Exception:
                    pass

            results.append({
                "title": title,
                "url": url,
                "snippet": snippet,
            })

        result = json.dumps({
            "query": query,
            "results": results,
            "count": len(results),
        })

        return {
            "success": True,
            "result": result,
            "artifacts": [],
        }
    except Exception as e:
        return {
            "success": False,
            "result": "",
            "error": f"Web search failed: {e}",
            "artifacts": [],
        }
