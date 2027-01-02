"""
Workspace Sync Client
======================

Syncs workspace configuration between local awnode and the AitherOS platform.
Registers this machine as a compute endpoint in the tenant's device fleet.

Sync direction:
  - Cloud -> Local: agent configs, workspace settings, routing preferences
  - Local -> Cloud: hardware specs, available models, health status, inference capacity

Runs as a background task inside awnode server.
"""

import asyncio
import json
import logging
import os
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger("awnode.sync")

AITHER_HOME = Path(os.environ.get("AITHER_HOME", str(Path.home() / ".aither")))
CONFIG_FILE = AITHER_HOME / "config.yaml"
SYNC_STATE_FILE = AITHER_HOME / "sync_state.json"
# Where endpoint register / workspace sync / heartbeat go. These are Genesis routes
# (/v1/endpoints/*, /v1/workspace/sync). The old default, portal.aitherium.com, is
# Veil: it serves the enrollment exchange but has no handler for these, so every
# customer node's register and sync 404ed. api.aitherium.com/api/bridge/genesis is
# Veil's authenticated pass-through to Genesis (it forwards the caller's bearer).
# AITHER_CLOUD_URL still wins when set, so a self-hosted Genesis keeps working.
DEFAULT_SYNC_URL = "https://api.aitherium.com/api/bridge/genesis"
GATEWAY_URL = (os.environ.get("AITHER_SYNC_URL")
               or os.environ.get("AITHER_CLOUD_URL")
               or DEFAULT_SYNC_URL)
API_KEY = os.environ.get("AITHER_API_KEY", "")
SYNC_INTERVAL = int(os.environ.get("AITHER_SYNC_INTERVAL", "300"))  # 5 minutes
LLAMACPP_DISCOVERY_URLS = (
    "http://127.0.0.1:8209",
    "http://127.0.0.1:8111",
    "http://localhost:8200",
    "http://127.0.0.1:8090",
    "http://127.0.0.1:8080",
)


@dataclass
class EndpointInfo:
    """Hardware and capability info for this endpoint."""

    node_id: str = ""
    hostname: str = ""
    platform: str = ""
    platform_version: str = ""
    python_version: str = ""
    gpu_name: str = ""
    gpu_vram_mb: int = 0
    cpu_count: int = 0
    ram_mb: int = 0
    available_models: List[str] = field(default_factory=list)
    capabilities: List[str] = field(default_factory=list)
    llamacpp_available: bool = False
    vllm_available: bool = False
    inference_ready: bool = False
    last_heartbeat: str = ""

    def detect(self):
        """Detect hardware capabilities of this machine."""
        import hashlib

        self.hostname = platform.node() or "unknown"
        self.platform = platform.system()
        self.platform_version = platform.version()
        self.python_version = platform.python_version()
        self.cpu_count = os.cpu_count() or 1

        # Generate stable node_id from hardware fingerprint
        raw = f"{self.hostname}-{platform.machine()}-{self.cpu_count}"
        self.node_id = f"node_{hashlib.sha256(raw.encode()).hexdigest()[:12]}"

        # RAM detection
        try:
            import psutil

            self.ram_mb = int(psutil.virtual_memory().total / 1024 / 1024)
        except ImportError:
            pass

        # GPU detection via nvidia-smi
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                line = result.stdout.strip().split("\n")[0]
                parts = line.rsplit(",", 1)
                self.gpu_name = parts[0].strip()
                self.gpu_vram_mb = int(parts[1].strip()) if len(parts) > 1 else 0
        except Exception:
            pass

        # Capabilities based on detected hardware
        self.capabilities = ["chat", "filesystem", "git", "code_search"]
        if self.gpu_vram_mb > 0:
            self.capabilities.append("gpu_inference")
        if self.gpu_vram_mb >= 16384:
            self.capabilities.append("vllm")

        self.last_heartbeat = datetime.now(timezone.utc).isoformat()

    async def detect_backends(self):
        """Probe for available inference backends (llama.cpp, vLLM)."""
        # llama.cpp / adk quickstart-local (:8209) / awzeal-core CPU (:8111) / bonsai-local (:8090)
        # OpenAI-compatible; /v1/models lists what it serves. Never override explicit LLAMACPP_URL.
        explicit_url = os.environ.get("LLAMACPP_URL", "").strip()
        candidates = (
            [explicit_url.rstrip("/")]
            if explicit_url
            else [u.rstrip("/") for u in LLAMACPP_DISCOVERY_URLS]
        )
        self.llamacpp_available = False
        self.available_models = []
        async with httpx.AsyncClient(timeout=3.0) as c:
            for llamacpp_url in candidates:
                try:
                    r = await c.get(f"{llamacpp_url}/v1/models")
                    if r.status_code == 200:
                        self.llamacpp_available = True
                        self.available_models = [
                            m.get("id", "") for m in r.json().get("data", []) if m.get("id")
                        ]
                        break
                except Exception:
                    continue

        # vLLM — probe /v1/models (never bare /health) matching server.py
        vllm_url = os.environ.get("AITHER_VLLM_URL", "http://localhost:8120").rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=3.0) as c:
                r = await c.get(f"{vllm_url}/v1/models")
                self.vllm_available = r.status_code == 200
        except Exception:
            self.vllm_available = False

        self.inference_ready = self.llamacpp_available or self.vllm_available


@dataclass
class WorkspaceConfig:
    """Workspace configuration synced from cloud."""

    tenant_id: str = ""
    workspace_id: str = ""
    workspace_name: str = ""
    agent_routing: Dict[str, str] = field(default_factory=dict)  # agent -> "local"|"cloud"|"auto"
    agent_roster: List[str] = field(default_factory=list)
    inference_contribution: bool = False  # contribute local GPU to pool
    # {base_url, model, api_key} for an operator-configured OpenAI-compatible backend.
    # HOLDS A SECRET — see `_save_local_state`, which is why that method now sets 0600.
    custom_backend: Dict[str, Any] = field(default_factory=dict)
    sync_memory: bool = False
    sync_conversations: bool = False
    tier: str = "free"
    settings: Dict[str, Any] = field(default_factory=dict)


class WorkspaceSyncClient:
    """Manages bidirectional sync between local awnode and cloud platform."""

    def __init__(self):
        self.endpoint = EndpointInfo()
        self.workspace = WorkspaceConfig()
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._tenant_scoped_token = ""  # Loaded from sync_state.json if available
        self._token_expires_at = ""     # ISO; empty = unknown (pre-0.3.3 enrollment)
        self._server_node_id = ""       # the node_id the enrollment token is bound to
        # Why the cloud last refused us, surfaced by `awnode status` instead of being
        # swallowed into a dict nobody reads. "re-enroll" = the token is dead.
        self.auth_error = ""

    def _load_local_state(self):
        """Load saved sync state from disk."""
        if SYNC_STATE_FILE.exists():
            try:
                with open(SYNC_STATE_FILE) as f:
                    data = json.load(f)
                self.workspace.tenant_id = data.get("tenant_id", "")
                self.workspace.workspace_id = data.get("workspace_id", "")
                self.workspace.agent_routing = data.get("agent_routing", {})
                self.workspace.inference_contribution = data.get(
                    "inference_contribution", False
                )
                # Load tenant-scoped token if available (new enrollment flow)
                self._tenant_scoped_token = data.get("tenant_scoped_token", "")
                self._token_expires_at = str(data.get("tenant_scoped_token_expires_at") or "")
                self._server_node_id = str(data.get("node_id") or "")
                cb = data.get("custom_backend")
                self.workspace.custom_backend = cb if isinstance(cb, dict) else {}
            except Exception:
                pass

    def token_expired(self, now: Optional[datetime] = None) -> bool:
        """True once the enrollment token's recorded expiry has passed."""
        if not self._token_expires_at:
            return False
        try:
            exp = datetime.fromisoformat(self._token_expires_at.replace("Z", "+00:00"))
        except ValueError:
            return False
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        return (now or datetime.now(timezone.utc)) >= exp

    def _apply_server_node_id(self) -> None:
        # One machine, one identity: the hardware-hash id from detect() made every
        # enrolled node show up as a second device next to the one its token names.
        if self._server_node_id:
            self.endpoint.node_id = self._server_node_id

    def _note_refusal(self, status: int) -> None:
        if status in (401, 403):
            self.auth_error = "re-enroll"
            logger.warning("cloud refused this node's credential (HTTP %s); "
                           "run: awnode connect --enroll-token=TOKEN", status)

    def _get_auth_header(self) -> Dict[str, str]:
        """Get Authorization header using tenant-scoped token or API key."""
        # Prefer tenant-scoped token (new enrollment flow)
        if hasattr(self, "_tenant_scoped_token") and self._tenant_scoped_token:
            return {"Authorization": f"Bearer {self._tenant_scoped_token}"}
        # Fall back to API key (traditional flow)
        if API_KEY:
            return {"Authorization": f"Bearer {API_KEY}"}
        return {}

    def _save_local_state(self):
        """Persist sync state to disk."""
        AITHER_HOME.mkdir(parents=True, exist_ok=True)
        # MERGE, never overwrite: the enroll path writes node_id and the token's
        # expiry into this same file, and a plain rewrite used to drop them.
        data: Dict[str, Any] = {}
        if SYNC_STATE_FILE.exists():
            try:
                with open(SYNC_STATE_FILE) as f:
                    prior = json.load(f)
                if isinstance(prior, dict):
                    data.update(prior)
            except Exception:
                pass
        data.update({
            "tenant_id": self.workspace.tenant_id,
            "workspace_id": self.workspace.workspace_id,
            "agent_routing": self.workspace.agent_routing,
            "agent_roster": self.workspace.agent_roster,
            "inference_contribution": self.workspace.inference_contribution,
            "tier": self.workspace.tier,
            "last_sync": datetime.now(timezone.utc).isoformat(),
        })
        # Re-persist the enrolled tenant-scoped token so a sync-state rewrite does
        # not wipe it — server.py's remote /chat auth reads it back from this file.
        if self._tenant_scoped_token:
            data["tenant_scoped_token"] = self._tenant_scoped_token
        # The operator's BYO-backend API key lives here. Only persisted when a base_url
        # is actually set — a key with no host to go to is a secret held for no reason.
        if self.workspace.custom_backend.get("base_url"):
            data["custom_backend"] = self.workspace.custom_backend
        # 0600 BEFORE the write, not after.
        #
        # THIS FILE ALREADY HELD A BEARER TOKEN AND WAS WORLD-READABLE. Measured
        # 2026-09-13 while adding `custom_backend`: `_save_local_state` has always
        # written `tenant_scoped_token` — the credential `server.py`'s remote /chat auth
        # reads back — through a plain `open(..., "w")` with no mode restriction, so on
        # any multi-user box every account could read the node's enrollment token. The
        # BYO key is the second secret in here, not the first; chmod'ing on the way past
        # fixes both. Done before the content is written (O_CREAT with mode 0o600) so
        # there is no window in which the bytes exist at the default umask.
        tmp_file = SYNC_STATE_FILE.with_name(f".{SYNC_STATE_FILE.name}.{os.getpid()}.tmp")
        fd = os.open(tmp_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            try:
                os.chmod(tmp_file, 0o600)
            except OSError as exc:
                logger.debug("could not chmod %s to 0600: %s", tmp_file, exc)
            os.replace(tmp_file, SYNC_STATE_FILE)
        except BaseException:
            try:
                tmp_file.unlink(missing_ok=True)
            except OSError as exc:
                logger.debug("could not unlink temp state file %s: %s", tmp_file, exc)
            raise
        try:
            os.chmod(SYNC_STATE_FILE, 0o600)   # tighten a pre-existing looser file
        except OSError as exc:
            # Windows/exotic filesystems ignore POSIX modes; the write above still
            # succeeded, and failing the whole save over a mode bit would be worse.
            # Said out loud rather than swallowed: this file holds two credentials, so
            # "we could not restrict it" is exactly the kind of thing a silent handler
            # turns into "the feature is off".
            logger.debug("could not chmod %s to 0600: %s", SYNC_STATE_FILE, exc)

    async def register_endpoint(self) -> Dict[str, Any]:
        """Register this machine as an endpoint with the cloud platform.

        Returns:
            Registration response dict with tenant_id and workspace config,
            or an error dict if registration fails.
        """
        auth_header = self._get_auth_header()
        if not auth_header:
            return {
                "error": "No credentials configured. Run: "
                "awnode connect --enroll-token=TOKEN or "
                "awnode connect API_KEY"
            }

        self.endpoint.detect()
        await self.endpoint.detect_backends()
        self._apply_server_node_id()

        try:
            async with httpx.AsyncClient(timeout=15.0) as c:
                r = await c.post(
                    f"{GATEWAY_URL}/v1/endpoints/register",
                    json=asdict(self.endpoint),
                    headers=auth_header,
                )
                if r.status_code == 200:
                    data = r.json()
                    self.workspace.tenant_id = data.get("tenant_id", "")
                    self.workspace.workspace_id = data.get("workspace_id", "")
                    self.auth_error = ""
                    self._save_local_state()
                    return data
                self._note_refusal(r.status_code)
                return {
                    "error": f"Registration failed: HTTP {r.status_code}",
                    "body": r.text[:200],
                }
        except Exception as e:
            return {"error": f"Registration failed: {e}"}

    async def sync_workspace(self) -> Dict[str, Any]:
        """Pull workspace config from cloud, push local status.

        Returns:
            Sync response with workspace config and fleet summary,
            or an error/offline status dict.
        """
        auth_header = self._get_auth_header()
        if not auth_header:
            return {"error": "No credentials configured"}

        self.endpoint.detect()
        await self.endpoint.detect_backends()
        self._apply_server_node_id()

        try:
            async with httpx.AsyncClient(timeout=15.0) as c:
                # Push heartbeat + pull config in one call
                r = await c.post(
                    f"{GATEWAY_URL}/v1/workspace/sync",
                    json={
                        "endpoint": asdict(self.endpoint),
                        "current_config": {
                            "agent_routing": self.workspace.agent_routing,
                            "inference_contribution": self.workspace.inference_contribution,
                        },
                    },
                    headers=auth_header,
                )
                if r.status_code == 200:
                    data = r.json()
                    # Apply cloud config (cloud is source of truth)
                    if "workspace" in data:
                        ws = data["workspace"]
                        self.workspace.workspace_name = ws.get("name", "")
                        self.workspace.agent_roster = ws.get("agent_roster", [])
                        self.workspace.tier = ws.get("tier", "free")
                        self.workspace.settings = ws.get("settings", {})
                        if "agent_routing" in ws:
                            self.workspace.agent_routing = ws["agent_routing"]
                    self.auth_error = ""
                    self._save_local_state()
                    return data
                self._note_refusal(r.status_code)
                return {"error": f"Sync failed: HTTP {r.status_code}"}
        except httpx.ConnectError:
            logger.debug("Cloud unreachable, skipping sync")
            return {
                "status": "offline",
                "message": "Cloud unreachable, using cached config",
            }
        except Exception as e:
            return {"error": f"Sync failed: {e}"}

    async def heartbeat(self) -> Dict[str, Any]:
        """Send a lightweight heartbeat to the cloud.

        Returns:
            Server response dict, or empty dict on failure.
        """
        # Enrolled (token) nodes heartbeat too: this used to require AITHER_API_KEY,
        # so no enrolled node could ever send one -- and nothing called it anyway.
        auth_header = self._get_auth_header()
        if not auth_header:
            return {}
        self._apply_server_node_id()

        try:
            async with httpx.AsyncClient(timeout=5.0) as c:
                r = await c.post(
                    f"{GATEWAY_URL}/v1/endpoints/heartbeat",
                    json={
                        "node_id": self.endpoint.node_id,
                        "inference_ready": self.endpoint.inference_ready,
                        "available_models": self.endpoint.available_models,
                        "gpu_vram_mb": self.endpoint.gpu_vram_mb,
                    },
                    headers=auth_header,
                )
                if r.status_code != 200:
                    self._note_refusal(r.status_code)
                    return {}
                data = r.json()
                # After a Genesis restart the server may not know us yet; register
                # again instead of heartbeating into the void forever.
                if isinstance(data, dict) and data.get("status") == "unknown_node":
                    await self.register_endpoint()
                return data
        except Exception:
            return {}

    async def start_background_sync(self):
        """Start periodic background sync loop.

        Performs initial registration, then runs sync_workspace every SYNC_INTERVAL seconds.
        """
        self._running = True
        self._load_local_state()
        self.endpoint.detect()
        await self.endpoint.detect_backends()

        # Initial registration
        await self.register_endpoint()

        self._task = asyncio.create_task(self._sync_loop())
        logger.info("Background sync started (interval: %ds)", SYNC_INTERVAL)

    async def _sync_loop(self):
        """Periodic sync loop. Runs until stop() is called."""
        while self._running:
            try:
                await asyncio.sleep(SYNC_INTERVAL)
                await self.heartbeat()
                await self.sync_workspace()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("Sync error: %s", e)

    async def stop(self):
        """Stop background sync and cancel the loop task."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def get_status(self) -> Dict[str, Any]:
        """Return current sync status for display.

        Returns:
            Dict with workspace config, endpoint info, and sync state.
        """
        return {
            "syncing": self._running,
            "node_id": self.endpoint.node_id,
            "hostname": self.endpoint.hostname,
            "tenant_id": self.workspace.tenant_id,
            "workspace_id": self.workspace.workspace_id,
            "workspace_name": self.workspace.workspace_name,
            "tier": self.workspace.tier,
            "agent_routing": self.workspace.agent_routing,
            "agent_roster": self.workspace.agent_roster,
            "inference_ready": self.endpoint.inference_ready,
            "gpu": self.endpoint.gpu_name or "none",
            "gpu_vram_mb": self.endpoint.gpu_vram_mb,
            "available_models": self.endpoint.available_models,
            "cloud_url": GATEWAY_URL,
            "has_api_key": bool(API_KEY),
            "token_expires_at": self._token_expires_at or None,
            # `awnode status` prints this: a dead token is a re-enroll, not a mystery.
            "needs_reenroll": bool(self.auth_error == "re-enroll" or self.token_expired()),
        }


#: The member settings domains pulled after ``awnode connect`` (same set as adk join).
MEMBER_SETTINGS_DOMAINS = ("claude", "desk", "mods")


def pull_member_settings(run=subprocess.run) -> int:
    """Pull the signed-in member's settings domains through awsettings.

    awsettings namespaces every remote per member once ``adk join`` / ``awnode connect``
    wrote the member key, so this pulls THIS person's settings, never the owner's.
    Returns how many domains pulled; a missing awsettings is 0, never an exception.
    """
    import sys

    ok = 0
    for dom in MEMBER_SETTINGS_DOMAINS:
        try:
            r = run([sys.executable, "-m", "awsettings", "--quiet", "--domain", dom, "pull"],
                    capture_output=True, text=True, encoding="utf-8", timeout=120)
        except (OSError, subprocess.SubprocessError) as exc:
            logger.info("member settings pull %s failed: %s", dom, type(exc).__name__)
            continue
        ok += int(getattr(r, "returncode", 1) == 0)
    return ok


# Singleton
_sync_client: Optional[WorkspaceSyncClient] = None


def get_sync_client() -> WorkspaceSyncClient:
    """Get or create the singleton WorkspaceSyncClient."""
    global _sync_client
    if _sync_client is None:
        _sync_client = WorkspaceSyncClient()
    return _sync_client
