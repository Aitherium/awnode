"""
awnode MCP Server — Standalone Edition
============================================

Model Context Protocol server for the standalone ``awnode`` pip package.
Works WITHOUT the full AitherOS platform by auto-discovering tool modules
from ``awnode/tools/`` and filtering them by runtime scope.

Runtime modes (detected automatically on startup):
    LOCAL       Genesis is available on the network
    CLOUD       No Genesis, but AITHER_API_KEY is set (Elysium gateway)
    STANDALONE  Fully offline — only shell_local tools are active

Transports:
    stdio   For Claude Code / Cursor IDE integrations
    sse     HTTP SSE for web clients (default port 8088)

Usage::

    # stdio (IDE integration)
    awnode mcp

    # SSE (web clients)
    awnode mcp --transport sse --port 8088

    # Programmatic
    from awnode.mcp_server import run_stdio, run_sse
    import asyncio
    asyncio.run(run_stdio())
"""

from __future__ import annotations

import asyncio
import hmac
import importlib
import inspect
import json
import logging
import os
import pkgutil
import sys
from collections.abc import Callable
from enum import Enum
from typing import TYPE_CHECKING, Any, get_type_hints

from awnode.tools._scopes import PLATFORM_ONLY, SHELL_CLOUD, SHELL_LOCAL

if TYPE_CHECKING:
    from mcp.server import Server
    from mcp.types import TextContent, Tool

try:
    from mcp import types as mcp_types
    from mcp.server import Server
    from mcp.server.lowlevel import NotificationOptions
    from mcp.server.stdio import stdio_server
    from mcp.types import TextContent, Tool

    _MCP_AVAILABLE = True
    _MCP_IMPORT_ERROR: ImportError | None = None
except ImportError as _exc:
    _MCP_AVAILABLE = False
    _MCP_IMPORT_ERROR = _exc
    mcp_types = None  # type: ignore[assignment]
    Server = None  # type: ignore[assignment,misc]
    NotificationOptions = None  # type: ignore[assignment,misc]
    stdio_server = None  # type: ignore[assignment]
    TextContent = None  # type: ignore[assignment,misc]
    Tool = None  # type: ignore[assignment,misc]

_MCP_INSTALL_HINT = (
    "The 'mcp' SDK is required for the awnode MCP server. "
    "Install it with: pip install 'mcp>=1.0.0,<3.0.0' (or pip install awnode)."
)

logger = logging.getLogger("awnode.mcp")


def _require_mcp() -> None:
    """Raise an actionable ImportError when the ``mcp`` SDK is not installed."""
    if not _MCP_AVAILABLE:
        raise ImportError(_MCP_INSTALL_HINT) from _MCP_IMPORT_ERROR

# ---------------------------------------------------------------------------
# Runtime mode
# ---------------------------------------------------------------------------

class RuntimeMode(str, Enum):
    LOCAL = "local"           # Genesis reachable
    CLOUD = "cloud"           # Elysium API key, no local Genesis
    STANDALONE = "standalone" # Fully offline


GENESIS_URL = os.environ.get(
    "AITHER_GENESIS_URL",
    os.environ.get("AITHER_URL", "http://localhost:8001"),
)
CLOUD_GATEWAY_URL = os.environ.get(
    "AITHER_CLOUD_URL", "https://gateway.aitherium.com"
)
API_KEY = os.environ.get("AITHER_API_KEY", "")

# Inbound auth for the network-exposed SSE transport. The SSE server exposes
# tool EXECUTION (including shell_local tools) over HTTP, so it must never be
# reachable on a non-loopback interface without a shared secret. Set via env.
MCP_AUTH_KEY_ENV = "AITHER_MCP_KEY"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", ""})


def _bearer_ok(auth_header: str, key: str) -> bool:
    """Constant-time check that an Authorization header carries the right bearer.

    Fail-closed: an empty key, missing/short header, wrong scheme, or empty
    token all return False. Uses hmac.compare_digest to avoid leaking the key
    position-by-position to a timing attacker over the network.
    """
    if not key:
        return False
    token = auth_header[7:] if auth_header.startswith("Bearer ") else ""
    return bool(token) and hmac.compare_digest(token, key)


_MCP_GATEWAY_HOSTS = frozenset({"mcp.aitherium.com", "gateway.aitherium.com"})
_MCP_GATEWAY_LOCAL_PORT = 8182


def _names_mcp_gateway(url: str) -> bool:
    """True when ``url`` names an MCP-only gateway rather than AitherGenesis.

    Mirrors ``adk.control_plane.names_mcp_gateway`` so pointing ``AITHER_GENESIS_URL``
    or ``AITHER_URL`` at ``mcp.aitherium.com``, ``gateway.aitherium.com``, or loopback
    ``:8182`` never tricks ``detect_mode()`` into entering ``LOCAL`` Genesis mode.
    """
    try:
        from adk.control_plane import names_mcp_gateway

        return bool(names_mcp_gateway(url))
    except Exception as exc:  # noqa: BLE001 - standalone fallback when awdk is absent
        logger.debug("adk.control_plane.names_mcp_gateway unavailable: %s", exc)
    from urllib.parse import urlsplit

    try:
        parts = urlsplit((url or "").strip())
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return False
    if not host:
        return False
    hosts = set(_MCP_GATEWAY_HOSTS)
    for var in ("AITHER_MCP_URL", "AITHER_MCP_GATEWAY_URL"):
        try:
            other = urlsplit((os.environ.get(var) or "").strip())
            if other.hostname:
                hosts.add(other.hostname.lower())
                if other.port and host == other.hostname.lower() and port == other.port:
                    return True
        except ValueError:
            continue
    if host in ("127.0.0.1", "localhost", "::1"):
        return port == _MCP_GATEWAY_LOCAL_PORT
    return host in hosts


def _ca_verify() -> str | bool:
    """TLS verification material for internal-CA HTTPS upstreams (never False)."""
    from pathlib import Path

    for candidate in (
        os.environ.get("AITHER_CA_BUNDLE", "").strip(),
        str(Path.home() / ".aither" / "ca.pem"),
        "/etc/aither/ca.pem",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    return True


async def _probe(url: str) -> bool:
    """Quick health check against a URL (2-second timeout)."""
    try:
        import httpx
        async with httpx.AsyncClient(timeout=2.0, verify=_ca_verify()) as client:
            r = await client.get(f"{url.rstrip('/')}/health")
            return r.status_code == 200
    except Exception:  # noqa: BLE001 -- ImportError, connect refused, timeout: all "not up"
        return False


async def detect_mode() -> RuntimeMode:
    """Probe backends and determine the runtime mode."""
    genesis = (GENESIS_URL or "").strip()
    if genesis and _names_mcp_gateway(genesis):
        logger.warning(
            "Ignoring GENESIS_URL=%r: points at an MCP-only gateway, not AitherGenesis",
            genesis,
        )
    elif genesis and await _probe(genesis):
        return RuntimeMode.LOCAL
    if API_KEY and await _probe(CLOUD_GATEWAY_URL):
        return RuntimeMode.CLOUD
    return RuntimeMode.STANDALONE


# ---------------------------------------------------------------------------
# Scopes — which tool modules are available in which mode
# ---------------------------------------------------------------------------


def _scope_for_module(module_name: str) -> str:
    """Return 'shell_local', 'shell_cloud', or 'platform_only' for a module."""
    if module_name in SHELL_LOCAL:
        return "shell_local"
    if module_name in SHELL_CLOUD:
        return "shell_cloud"
    if module_name in PLATFORM_ONLY:
        return "platform_only"
    # Unlisted modules default to platform_only
    return "platform_only"


def _mode_allows_scope(mode: RuntimeMode, scope: str) -> bool:
    """Check whether a runtime mode permits a given tool scope."""
    if scope == "shell_local":
        return True  # Always available
    if scope == "shell_cloud":
        return mode in (RuntimeMode.LOCAL, RuntimeMode.CLOUD)
    if scope == "platform_only":
        return mode == RuntimeMode.LOCAL
    return False


# ---------------------------------------------------------------------------
# Tool registry — auto-discover from awnode.tools.*
# ---------------------------------------------------------------------------

# Mapping: tool_name -> {func, module, scope, description, schema}
_TOOL_REGISTRY: dict[str, dict[str, Any]] = {}


def _python_type_to_json(annotation: Any) -> dict[str, Any]:
    """Convert a Python type annotation to a JSON Schema fragment."""
    if annotation is inspect.Parameter.empty or annotation is None:
        return {"type": "string"}
    origin = getattr(annotation, "__origin__", None)

    # Handle Optional[X] (Union[X, None])
    if origin is type(None):
        return {"type": "string"}
    args = getattr(annotation, "__args__", None)
    if origin is not None and args is not None:
        # Optional = Union[X, None]
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            schema = _python_type_to_json(non_none[0])
            return schema
        return {"type": "string"}

    if annotation is str:
        return {"type": "string"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is list or origin is list:
        return {"type": "array", "items": {"type": "string"}}
    if annotation is dict or origin is dict:
        return {"type": "object"}
    return {"type": "string"}


def _build_schema_for_func(func: Callable) -> dict[str, Any]:
    """Build a JSON Schema 'inputSchema' from function signature + type hints."""
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func)
    except Exception:  # noqa: BLE001 -- unresolvable forward refs fall back to raw annotations
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        annotation = hints.get(name, param.annotation)
        prop = _python_type_to_json(annotation)

        # Extract description from docstring Args section (best-effort)
        if param.default is inspect.Parameter.empty:
            required.append(name)
        else:
            prop["default"] = param.default

        properties[name] = prop

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        schema["required"] = required
    return schema


def _extract_description(func: Callable) -> str:
    """Extract tool description from function docstring (first non-empty line)."""
    doc = inspect.getdoc(func) or ""
    for line in doc.split("\n"):
        stripped = line.strip()
        if stripped:
            return stripped
    return func.__name__.replace("_", " ").title()


def _optin_enabled(name: str) -> bool:
    """Whether an opt-in tool group is switched on (``awnode mcp --allow-<name>``).

    Only ``sandbox`` exists today. An unknown group is OFF: a new opt-in group
    must be added here, never enabled by default.
    """
    if name == "sandbox":
        try:
            from awnode.sandbox import mcp_allowed
        except ImportError:
            return False
        return mcp_allowed()
    return False


def _discover_tools() -> dict[str, dict[str, Any]]:
    """Auto-discover tool functions from awnode.tools.* modules.

    A function is registered as a tool if:
    - It is defined in a tools submodule (not prefixed with ``_``)
    - It is listed in the module's ``__all__``, or
    - It is a public async/sync function (no leading underscore)
    - It is not a class or non-callable
    """
    registry: dict[str, dict[str, Any]] = {}
    tools_package = importlib.import_module("awnode.tools")
    tools_path = getattr(tools_package, "__path__", [])

    for importer, modname, ispkg in pkgutil.iter_modules(tools_path):
        if modname.startswith("_"):
            continue  # Skip private modules (_http, _scopes, etc.)

        full_name = f"awnode.tools.{modname}"
        try:
            mod = importlib.import_module(full_name)
        except Exception as exc:  # noqa: BLE001 -- isolate optional/broken tool modules
            logger.warning("Failed to import tool module %s: %s", full_name, exc)
            continue

        # Determine which functions to export
        exports = getattr(mod, "__all__", None)
        if exports is None:
            exports = [
                name for name, obj in inspect.getmembers(mod, callable)
                if not name.startswith("_") and inspect.getmodule(obj) is mod
            ]

        # A module may name its own scope (``__scope__``) and mark tools that exist
        # only after an explicit opt-in (``__optin__``: tool -> opt-in name). An
        # opt-in tool that is not enabled is never registered, so it is absent from
        # tools/list and a call to it is an unknown tool.
        scope = getattr(mod, "__scope__", None) or _scope_for_module(modname)
        optin = getattr(mod, "__optin__", None) or {}

        for func_name in exports:
            func = getattr(mod, func_name, None)
            if func is None or not callable(func):
                continue
            if func_name in optin and not _optin_enabled(optin[func_name]):
                continue

            description = _extract_description(func)
            schema = _build_schema_for_func(func)

            registry[func_name] = {
                "func": func,
                "module": modname,
                "scope": scope,
                "description": description,
                "schema": schema,
            }

    return registry


# ---------------------------------------------------------------------------
# MCP Server
# ---------------------------------------------------------------------------

_current_mode: RuntimeMode = RuntimeMode.STANDALONE


#: The client session, captured on the first tools/list so a later mode change can
#: be announced with notifications/tools/list_changed.
_session: Any = None

#: Seconds between mode re-probes. The mode used to be decided ONCE at startup: an
#: `awnode mcp` started before Genesis or the cloud was up stayed STANDALONE (local
#: shell tools only) for the whole session -- the failure the internal bridge exists
#: to avoid.
REPROBE_INTERVAL_S = float(os.environ.get("AWNODE_MCP_REPROBE_S", "60"))


async def reprobe_once() -> bool:
    """Re-detect the mode; on a change, switch and tell the client. True if changed."""
    global _current_mode
    mode = await detect_mode()
    if mode == _current_mode:
        return False
    logger.info("awnode MCP mode %s -> %s", _current_mode.value, mode.value)
    _current_mode = mode
    if _session is not None:
        try:
            await _session.send_tool_list_changed()
        except Exception as exc:  # noqa: BLE001 -- a closed client is not our failure
            logger.debug("could not send tools/list_changed: %s", exc)
    return True


async def _reprobe_loop() -> None:
    while True:
        await asyncio.sleep(REPROBE_INTERVAL_S)
        try:
            await reprobe_once()
        except Exception as exc:  # noqa: BLE001
            logger.debug("mode re-probe failed: %s", exc)


def visible_tools() -> list[Tool]:
    """Tools available for the current runtime mode."""
    _require_mcp()
    tools: list[Tool] = []
    for name, info in _TOOL_REGISTRY.items():
        if not _mode_allows_scope(_current_mode, info["scope"]):
            continue
        tools.append(Tool(
            name=name,
            description=info["description"],
            inputSchema=info["schema"],
        ))
    return tools


async def dispatch_tool(name: str, arguments: dict) -> tuple[str, bool]:
    """Invoke a registered tool by name, applying the runtime-mode scope rule.

    Returns ``(text, is_error)``. Transport-neutral: both mcp API generations
    below wrap this one function, so the two can never disagree on a verdict.
    """
    info = _TOOL_REGISTRY.get(name)
    if info is None:
        return json.dumps({"error": f"Unknown tool: {name}"}, indent=2), True

    # Scope check
    if not _mode_allows_scope(_current_mode, info["scope"]):
        scope = info["scope"]
        if scope == "platform_only":
            msg = (
                "This tool requires the full AitherOS platform. "
                "Start AitherOS or connect to Elysium cloud."
            )
        elif scope == "shell_cloud":
            msg = (
                "This tool requires an API key. "
                "Set AITHER_API_KEY or connect to Elysium: awnode connect"
            )
        else:
            msg = f"Tool '{name}' is not available in {_current_mode.value} mode."
        return json.dumps({"error": msg, "scope": scope}, indent=2), True

    return await invoke_registered_tool(name, info, arguments)


# -- mcp 2.x: handlers are constructor arguments on the low-level Server -------------

async def _on_list_tools(ctx: Any, _params: Any) -> Any:
    _require_mcp()
    global _session
    _session = getattr(ctx, "session", None) or _session
    return mcp_types.ListToolsResult(tools=visible_tools())


async def _on_call_tool(_ctx: Any, params: Any) -> Any:
    _require_mcp()
    text, is_error = await dispatch_tool(params.name, dict(params.arguments or {}))
    return mcp_types.CallToolResult(
        content=[TextContent(type="text", text=text)], is_error=is_error,
    )


def _build_server() -> Server:
    """Construct the low-level Server against whichever mcp generation is installed.

    mcp 2.x removed the 1.x ``@server.list_tools()`` / ``@server.call_tool()``
    decorators (``awnode mcp`` died at import with AttributeError once a sibling aw
    brick pulled mcp 2.2 into the shared env, 2026-10-14) and takes the handlers as
    ``on_list_tools=`` / ``on_call_tool=`` instead. awdk[node] still pins mcp<2, so
    awnode supports BOTH rather than forcing a resolver conflict on a shared env.
    """
    _require_mcp()
    try:
        return Server("awnode", on_list_tools=_on_list_tools, on_call_tool=_on_call_tool)
    except TypeError as exc:
        # mcp 1.x: no handler kwargs -- register through the decorators below.
        logger.debug("mcp 1.x Server API (%s); using the decorator registration", exc)
    srv = Server("awnode")

    @srv.list_tools()
    async def list_tools() -> list[Tool]:
        global _session
        try:
            _session = srv.request_context.session
        except LookupError:
            logger.debug("tools/list outside a request context; keeping the last session")
        return visible_tools()

    @srv.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        text, _is_error = await dispatch_tool(name, arguments)
        return [TextContent(type="text", text=text)]

    return srv


server: Any = _build_server() if _MCP_AVAILABLE else None


def _get_server() -> Server:
    """Return the MCP Server instance, building lazily or raising if mcp is absent."""
    global server
    _require_mcp()
    if server is None:
        server = _build_server()
    return server


async def invoke_registered_tool(
    name: str, info: dict[str, Any], arguments: dict,
) -> tuple[str, bool]:
    """Run one registry entry: subscription check, argument filter, call.

    Returns ``(text, is_error)``. Scope checks are the CALLER's job (this stdio/SSE
    server checks runtime mode; the gateway's POST /mcp also applies the browser
    tool-scope rule), so this never decides who may call what.
    """
    # License/subscription check
    try:
        from awnode.license import get_license_manager
        denial = get_license_manager().check_tool(info["module"])
        if denial:
            return json.dumps({"error": denial, "scope": "subscription"}, indent=2), True
    except ImportError as exc:
        # License check failure should never block tools.
        logger.debug("license module unavailable; tool %s not gated: %s", name, exc)

    func = info["func"]

    try:
        # Filter arguments to only those the function accepts
        sig = inspect.signature(func)
        valid_params = set(sig.parameters.keys()) - {"self", "cls"}
        filtered_args = {k: v for k, v in (arguments or {}).items() if k in valid_params}

        if asyncio.iscoroutinefunction(func):
            result = await func(**filtered_args)
        else:
            result = func(**filtered_args)

        # Ensure result is a string
        if not isinstance(result, str):
            result = json.dumps(result, indent=2, default=str)

        return result, False
    except Exception as exc:  # noqa: BLE001 -- return structured tool error to client
        error_msg = str(exc) or type(exc).__name__
        return json.dumps({"error": error_msg, "tool": name}, indent=2), True


# ---------------------------------------------------------------------------
# Server lifecycle
# ---------------------------------------------------------------------------

async def _initialize() -> None:
    """Probe backends and populate the tool registry."""
    global _current_mode, _TOOL_REGISTRY
    _current_mode = await detect_mode()
    _TOOL_REGISTRY = _discover_tools()

    tool_count = sum(
        1 for info in _TOOL_REGISTRY.values()
        if _mode_allows_scope(_current_mode, info["scope"])
    )
    total = len(_TOOL_REGISTRY)
    logger.info(
        "awnode MCP ready — mode=%s, tools=%d/%d available",
        _current_mode.value, tool_count, total,
    )


# ---------------------------------------------------------------------------
# Transport entry points
# ---------------------------------------------------------------------------

async def run_stdio() -> None:
    """Run the MCP server over stdio (for Claude Code / Cursor)."""
    _require_mcp()
    srv = _get_server()
    await _initialize()
    reprobe = asyncio.create_task(_reprobe_loop())
    try:
        async with stdio_server() as (read_stream, write_stream):
            await srv.run(
                read_stream,
                write_stream,
                srv.create_initialization_options(
                    NotificationOptions(tools_changed=True)),
            )
    finally:
        reprobe.cancel()


_LOOPBACK_HOST_NAMES = ("127.0.0.1", "localhost", "[::1]")


def _host_is_loopback(host_header: str) -> bool:
    """``Host`` is 127.0.0.1 / localhost / [::1], with or without a port."""
    host = (host_header or "").strip().lower()
    if host.startswith("["):
        name = host[: host.find("]") + 1] if "]" in host else host
    else:
        name = host.split(":", 1)[0]
    return name in _LOOPBACK_HOST_NAMES


def build_sse_app(mcp_key: str = "", loopback_only: bool = True):
    """The Starlette app behind ``awnode mcp --transport sse``.

    Routes (the standard MCP HTTP+SSE transport, ``SseServerTransport``):
        GET  /health      liveness (never behind auth)
        GET  /sse         opens the event stream; its first event names the
                          per-session POST endpoint (``/messages/?session_id=...``)
        POST /messages/   the client's JSON-RPC messages for that session

    Both MCP routes are raw ASGI endpoints: ``connect_sse`` writes the streaming
    response itself through ``send``, so wrapping it in a Starlette ``Route`` (which
    then tries to send a second response) or a ``BaseHTTPMiddleware`` (which buffers
    and re-wraps ``send``) breaks the stream. The bearer gate is pure ASGI for the
    same reason. Split out of run_sse so the transport is testable without a port.

    Browser guard (always on, key or no key): this surface runs tools, including
    run_command, and a loopback bind with no AITHER_MCP_KEY is allowed. A DNS-
    rebinding page reaches 127.0.0.1 as same-origin under its own Host name, so
    every request carrying an Origin is refused (MCP clients are not browsers --
    the same rule as aw-hub), and with ``loopback_only`` any Host that is not
    127.0.0.1 / localhost / [::1] is refused too. The pin is ``mcp>=1.0,<3`` and
    TransportSecuritySettings exists only in later 1.x and 2.x, so it is layered on
    when importable but never relied on alone.
    """
    _require_mcp()
    srv = _get_server()

    from mcp.server.sse import SseServerTransport
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Mount, Route

    try:
        from mcp.server.transport_security import TransportSecuritySettings
    except ImportError:  # older mcp 1.x: the guard below is the whole defense
        sse = SseServerTransport("/messages/")
    else:
        sse = SseServerTransport(
            "/messages/",
            security_settings=TransportSecuritySettings(
                enable_dns_rebinding_protection=loopback_only,
                allowed_hosts=["127.0.0.1", "localhost", "[::1]",
                               "127.0.0.1:*", "localhost:*", "[::1]:*"],
                allowed_origins=[],
            ),
        )

    async def handle_sse(scope, receive, send):
        async with sse.connect_sse(scope, receive, send) as streams:
            await srv.run(
                streams[0],
                streams[1],
                srv.create_initialization_options(),
            )

    async def handle_health(request):
        return JSONResponse({
            "status": "healthy",
            "service": "awnode-mcp",
            "mode": _current_mode.value,
            "tools": sum(
                1 for info in _TOOL_REGISTRY.values()
                if _mode_allows_scope(_current_mode, info["scope"])
            ),
        })

    class _SseEndpoint:
        """GET-only raw ASGI endpoint (a class, so Route does not wrap it as a request handler)."""

        async def __call__(self, scope, receive, send):
            if scope.get("method", "GET") != "GET":
                resp = JSONResponse({"error": "Method Not Allowed"}, status_code=405)
                await resp(scope, receive, send)
                return
            await handle_sse(scope, receive, send)

    inner = Starlette(
        debug=False,
        routes=[
            Route("/health", handle_health),
            Route("/sse", endpoint=_SseEndpoint()),
            Mount("/messages/", app=sse.handle_post_message),
        ],
    )
    async def _guarded(scope, receive, send):
        """Origin/Host guard, then the bearer gate when a key is set (pure ASGI)."""
        if scope["type"] == "http":
            headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                       for k, v in scope.get("headers", [])}
            if headers.get("origin", "").strip():
                resp = JSONResponse({"error": "browser origin not permitted"}, status_code=403)
                await resp(scope, receive, send)
                return
            if loopback_only and not _host_is_loopback(headers.get("host", "")):
                resp = JSONResponse({"error": "host not permitted"}, status_code=403)
                await resp(scope, receive, send)
                return
            if (mcp_key and scope.get("path") != "/health"
                    and not _bearer_ok(headers.get("authorization", ""), mcp_key)):
                resp = JSONResponse({"error": "Unauthorized"}, status_code=401)
                await resp(scope, receive, send)
                return
        await inner(scope, receive, send)

    return _guarded


async def run_sse(host: str = "127.0.0.1", port: int = 8088) -> None:
    """Run the MCP server over HTTP SSE (for web clients).

    Args:
        host: Bind address (default: 127.0.0.1)
        port: Listen port (default: 8088)

    Security:
        The SSE transport exposes tool execution over HTTP. Binding a
        non-loopback interface REQUIRES a bearer secret in ``AITHER_MCP_KEY``;
        without it we refuse to start rather than expose an unauthenticated
        tool-execution surface. When the key is set, every route except
        ``/health`` requires ``Authorization: Bearer <key>``.
    """
    # ── Fail-closed auth guard (runs before any network/tool init) ──────
    mcp_key = os.environ.get(MCP_AUTH_KEY_ENV, "")
    is_loopback = host in _LOOPBACK_HOSTS
    if not mcp_key and not is_loopback:
        logger.error(
            "Refusing to expose MCP tool execution on %s without auth. "
            "Set %s to a shared secret, or bind --host 127.0.0.1 for "
            "local-only access.",
            host, MCP_AUTH_KEY_ENV,
        )
        raise SystemExit(2)

    await _initialize()

    try:
        app = build_sse_app(mcp_key, loopback_only=is_loopback)
        import uvicorn
    except ImportError as exc:
        if not _MCP_AVAILABLE:
            logger.error("%s", exc)
        else:
            logger.error(
                "SSE transport requires additional dependencies: %s. "
                "Install with: pip install 'awnode[sse]'",
                exc,
            )
        raise SystemExit(1) from exc

    if mcp_key:
        logger.info("awnode MCP SSE auth: ENABLED (bearer token required)")
    else:
        logger.warning(
            "awnode MCP SSE auth: DISABLED — loopback-only (no %s set)",
            MCP_AUTH_KEY_ENV,
        )
    logger.info("awnode MCP SSE server starting on %s:%d", host, port)
    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    srv = uvicorn.Server(config)
    await srv.serve()


def main() -> None:
    """CLI entry point for ``awnode mcp``."""
    import argparse

    parser = argparse.ArgumentParser(description="awnode MCP Server")
    parser.add_argument(
        "--transport", choices=["stdio", "sse"], default="stdio",
        help="Transport protocol (default: stdio)",
    )
    parser.add_argument(
        "--host", default="127.0.0.1",
        help="Bind host for SSE transport (default: 127.0.0.1; set 0.0.0.0 with AITHER_MCP_KEY)",
    )
    parser.add_argument(
        "--port", type=int, default=8088,
        help="Port for SSE transport (default: 8088)",
    )
    parser.add_argument(
        "--allow-sandbox", action="store_true",
        help="Also register local_sandbox_open/exec/close (run code in YOUR confined "
             "local sandbox). Off by default; config sandbox.allow_mcp=true also enables it.",
    )
    args = parser.parse_args()
    if args.allow_sandbox:
        os.environ["AWNODE_MCP_ALLOW_SANDBOX"] = "1"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        stream=sys.stderr,
    )

    if args.transport == "sse":
        asyncio.run(run_sse(host=args.host, port=args.port))
    else:
        try:
            asyncio.run(run_stdio())
        except ImportError as exc:
            logger.error("%s", exc)
            raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
