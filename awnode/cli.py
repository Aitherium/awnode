"""
awnode CLI
===============

    awnode start               # Start on port 8090 (auto-detect backends)
    awnode start --cloud       # Force cloud mode
    awnode start --port 9090   # Custom port
    awnode status              # Show backend status
    awnode connect <api_key>   # Register with Elysium
    awnode setup               # Detect GPU, pull models, configure
    awnode mcp                 # Start MCP server (stdio, for Claude Code)
    awnode mcp --transport sse # Start MCP server (HTTP SSE)
    awnode mcp-config          # Output .mcp.json config snippet
    awnode deploy <service>    # Deploy via AitherComet
    awnode pair-mode           # Let a device you own find this one on the Wi-Fi (5 min)
    awnode presence publish    # Sign + serve this node's Presence Card
    awnode presence verify <url|file>  # Verify any node's card offline
    awnode sandbox new [--name t1]     # Your own locked-down sandbox on this machine
    awnode sandbox run t1 -- <cmd...>  # Run a command inside it
    awnode sandbox ls | stop | rm      # See, pause, remove it
"""

import argparse
import asyncio
import json
import os
import sys


def main():
    # GENERATED repo-state intercept (gen_aw_doctor.py) -- do not edit
    try:
        from awgit import state as _aw_state
    except Exception:
        _aw_state = None
    if _aw_state is not None:
        _sv = locals().get("argv")
        if _aw_state.cli_banner(_sv if _sv is not None else __import__("sys").argv[1:]):
            return 0
    # `awnode hub ...` -- the machine-wide aw* MCP hub (awnode/hub.py). Routed
    # before the license gate: it is stdlib-only and must start in any env.
    if sys.argv[1:2] == ["hub"]:
        from awnode.hub import main as hub_main
        return hub_main(sys.argv[2:])
    # `awnode pair-mode ...` -- advertise this box on the LAN for 5 minutes so a device that
    # is already the owner's can approve it (adk/lan_pair.py; Phase 2 of device join).
    if sys.argv[1:2] == ["pair-mode"]:
        try:
            from adk.lan_pair import main as pair_mode_main
        except ImportError as exc:
            print(f"pair-mode needs a newer awdk (pip install -U awdk): {exc}")
            return 1
        return pair_mode_main(sys.argv[2:])
    # License entitlement gate (logs tier, wires metering quotas; never blocks unless
    # AITHER_LICENSE_REQUIRE=1). adk must be importable for this to apply.
    try:
        from adk.license_startup import gate_startup
        gate_startup(product="node")
    except Exception:
        pass  # adk/licensing unavailable — node runs unmetered (dev)

    # `awnode sandbox ...` -- the user's own confined container (awnode/sandbox.py).
    # Routed before the main parser so `run <id> -- <cmd...>` keeps its argv intact.
    if sys.argv[1:2] == ["sandbox"]:
        sys.exit(sandbox_main(sys.argv[2:]))

    parser = argparse.ArgumentParser(
        prog="awnode",
        description="awnode — lightweight local gateway for AitherOS",
    )
    sub = parser.add_subparsers(dest="command", help="Command")

    # start
    start_p = sub.add_parser("start", help="Start awnode server")
    start_p.add_argument("--port", type=int, default=8090, help="Port (default: 8090)")
    start_p.add_argument("--host", default="127.0.0.1", help="Host (default: 127.0.0.1; set to 0.0.0.0 to listen on all interfaces with bearer token auth)")
    start_p.add_argument("--cloud", action="store_true", help="Force cloud mode (Elysium)")
    start_p.add_argument("--local", action="store_true", help="Force local mode (no cloud)")
    start_p.add_argument("--vllm-url", type=str, help="vLLM URL (default: http://localhost:8120)")
    start_p.add_argument("--aithercore-url", type=str, help="AitherCore/AitherBits URL (default: http://127.0.0.1:8000)")
    start_p.add_argument("--local-bridge-url", type=str, help="Local Antigravity/OAuth bridge URL (default: http://127.0.0.1:8287)")
    start_p.add_argument("--llamacpp-url", type=str, help="llama.cpp server URL (default: http://localhost:8200)")
    start_p.add_argument("--genesis-url", type=str, help="Genesis URL (default: http://localhost:8001)")

    # status
    sub.add_parser("status", help="Show backend status")

    # connect
    connect_p = sub.add_parser("connect", help="Register with Elysium cloud")
    connect_p.add_argument("api_key", nargs="?", help="API key (or set AITHER_API_KEY)")
    connect_p.add_argument(
        "--enroll-token", dest="enroll_token", help="Short-lived enrollment token"
    )
    connect_p.add_argument(
        "--portal", dest="portal_url", help="Portal URL override"
    )

    # login — browser device flow (RFC 8628) against AitherIdentity.
    # Delegates to adk's proven login so a standalone node binary (which bundles
    # adk as a dependency) can authenticate with NO separate adk install.
    login_p = sub.add_parser("login", help="Authenticate with Aitherium (browser device flow)")
    login_p.add_argument("--api-key", dest="api_key", help="Skip the browser — save this API key directly")
    login_p.add_argument("--email", help="Email/password login instead of device flow")
    login_p.add_argument("--password", help="Password (prompted if omitted with --email)")
    login_p.add_argument("--portal-url", dest="portal_url", help="Identity/portal base URL override")

    # setup
    setup_p = sub.add_parser("setup", help="Detect GPU, pull models, configure backends")
    setup_p.add_argument(
        "target", nargs="?", default=None,
        help="Optional setup target: 'comfyui' to self-host ComfyUI and join the "
             "AitherOS fabric. Omit for the default GPU/backend setup.",
    )
    setup_p.add_argument("--cloud", action="store_true", help="Cloud-only mode (skip local GPU)")
    setup_p.add_argument("--model", type=str,
                         help="GGUF model id the local llama.cpp server should serve")
    setup_p.add_argument("--skip-model", action="store_true", help="Skip model download")
    # `setup comfyui` flags (ignored by the bare `setup` path)
    setup_p.add_argument("--profile", type=str, default="studio",
                         help="[comfyui] Model profile from comfyui-model-profiles.yaml (default: studio)")
    setup_p.add_argument("--workspace", "--workspace-id", dest="workspace_id", type=str, default=None,
                         help="[comfyui] Bind to this workspace (else from connect state)")
    setup_p.add_argument("--tenant", type=str, default=None,
                         help="[comfyui] RBAC tenant (else from connect state)")
    setup_p.add_argument("--mesh-url", dest="mesh_url", type=str, default=None,
                         help="[comfyui] AitherMesh base (default: env AITHERMESH_URL/AITHER_MESH_URL)")
    setup_p.add_argument("--port", type=int, default=8188,
                         help="[comfyui] ComfyUI port (default: 8188)")
    setup_p.add_argument("--skip-models", action="store_true",
                         help="[comfyui] Join + bind only, no model pull")
    setup_p.add_argument("--dry-run", action="store_true",
                         help="[comfyui] Plan only — no install/network mutation")

    # mcp
    mcp_p = sub.add_parser("mcp", help="Start MCP server (for Claude Code, Cursor)")
    mcp_p.add_argument("--transport", choices=["stdio", "sse"], default="stdio",
                        help="Transport (default: stdio)")
    mcp_p.add_argument("--host", default="127.0.0.1", help="SSE bind host (default: 127.0.0.1; set to 0.0.0.0 for all interfaces)")
    mcp_p.add_argument("--port", type=int, default=8090, help="SSE port")
    mcp_p.add_argument("--allow-sandbox", action="store_true",
                       help="Also offer local_sandbox_open/exec/close to the MCP client "
                            "(runs code in your confined local sandbox; off by default)")

    # sandbox (routed before argparse, see the top of main(); listed here for --help)
    sub.add_parser("sandbox", help="Your own locked-down sandbox on this machine: "
                                   "new | run | ls | stop | rm")

    # mcp-config
    mcp_cfg_p = sub.add_parser(
        "mcp-config", help="Output MCP client config (Claude Code / Cursor, or Hermes Agent)")
    mcp_cfg_p.add_argument("--format", choices=["mcp-json", "hermes"], default="mcp-json",
                           help="mcp-json = .mcp.json (default); hermes = the mcp_servers "
                                "block for ~/.hermes/config.yaml")
    # Listed for --help only; `awnode hub` is dispatched above, before the gate.
    sub.add_parser("hub", help="One machine-wide MCP hub for every aw* brick "
                               "(serve|status|install|uninstall; --self-test)")

    # ext (extensions)
    ext_p = sub.add_parser("ext", help="Manage extensions (Canvas, ComfyUI, agents)")
    ext_sub = ext_p.add_subparsers(dest="ext_command")
    ext_list_p = ext_sub.add_parser("list", help="List available extensions")
    ext_list_p.add_argument("--json", action="store_true",
                            help="One JSON object on stdout: {ok, extensions}")
    ext_install_p = ext_sub.add_parser("install", help="Install an extension")
    ext_install_p.add_argument("extension_id", help="Extension ID (e.g., canvas, comfyui)")
    ext_install_p.add_argument("--json", action="store_true",
                               help="One JSON object on stdout: {ok, id, error?, hint?}")
    ext_start_p = ext_sub.add_parser("start", help="Start an extension")
    ext_start_p.add_argument("extension_id", help="Extension ID")
    ext_stop_p = ext_sub.add_parser("stop", help="Stop an extension")
    ext_stop_p.add_argument("extension_id", help="Extension ID")
    ext_sub.add_parser("status", help="Check all extension status")

    # deploy
    deploy_p = sub.add_parser("deploy", help="Deploy a service via AitherComet")
    deploy_p.add_argument("service", help="Service name to deploy")
    deploy_p.add_argument("--target", default="docker", choices=["docker", "docker-compose", "kubernetes", "systemd", "podman", "cloud-gpu"])
    deploy_p.add_argument("--strategy", default="rolling", choices=["rolling", "blue-green", "canary", "recreate"])

    # service — persistent host service (Scheduled Task / systemd --user / launchd)
    svc_p = sub.add_parser(
        "service",
        help="Install/manage awnode as a persistent host service "
             "(Windows Scheduled Task, systemd user unit, or launchd agent)",
    )
    svc_p.add_argument("action", choices=["install", "uninstall", "status", "start", "stop"])
    svc_p.add_argument("--port", type=int, default=8090, help="Port the service binds (default: 8090)")
    svc_p.add_argument(
        "--service-host", dest="service_host", default=None,
        help="Bind host for the installed service (default: 127.0.0.1 — loopback only; "
             "set 0.0.0.0 to expose on LAN, which also requires AITHERNODE_PROXY_TOKEN "
             "for the /proxy plane)",
    )

    # presence (AitherNet slice 1)
    presence_p = sub.add_parser(
        "presence",
        help="This node's signed Presence Card: show, publish, withdraw, verify",
    )
    presence_sub = presence_p.add_subparsers(dest="presence_action")
    presence_sub.add_parser(
        "show", help="Print the card this node currently serves (redacted and signed)"
    )
    pub_p = presence_sub.add_parser("publish", help="Assert/re-assert this node's card")
    pub_p.add_argument(
        "--visibility", choices=["private", "circle", "mesh", "listed"], default=None,
        help="Who may see the card (default: private — discloses nothing)",
    )
    pub_p.add_argument(
        "--disclose", default=None,
        help="Comma list of disclosure bits to switch ON (existence, hostname, capacity, "
             "owner_name, spaces, live_status); every other bit stays false",
    )
    pub_p.add_argument(
        "--lends", default=None, help="Comma list of capability kinds this node lends"
    )
    pub_p.add_argument(
        "--volunteer", choices=["off", "embed", "inference", "training"], default=None,
    )
    pub_p.add_argument("--display-name", default=None, dest="display_name")
    pub_p.add_argument("--hostname", default=None)
    pub_p.add_argument(
        "--ttl", type=int, default=None, help="Seconds the card stays valid (default: 900)"
    )
    presence_sub.add_parser(
        "withdraw", help="Publish a signed tombstone so the node discloses nothing"
    )
    ver_p = presence_sub.add_parser("verify", help="Verify a card from a URL or a file")
    ver_p.add_argument(
        "target", help="https://<node>/.well-known/aithernet/node.json, or a path to a card"
    )
    ver_p.add_argument("--json", action="store_true", help="Emit JSON instead of a summary")

    # doctor
    doctor_p = sub.add_parser("doctor", help="End-to-end health check (license, portal, backends)")
    doctor_p.add_argument("--json", action="store_true", help="Emit JSON instead of human-readable output")
    doctor_p.add_argument("--timeout", type=float, default=3.0, help="Per-check HTTP timeout (default: 3s)")

    args = parser.parse_args()

    # Once-a-day PyPI check for a newer awnode (awnode/update_check.py): a cached
    # notice prints now, a stale cache refreshes on a daemon thread. Skipped for
    # the stdio MCP server, whose client owns the terminal. AWNODE_NO_UPDATE_CHECK=1
    # turns it off.
    if args.command and args.command != "mcp":
        from awnode.update_check import cli_start_check
        cli_start_check()

    if args.command == "start":
        if args.cloud:
            os.environ["AITHERNODE_MODE"] = "cloud"
        elif args.local:
            os.environ["AITHERNODE_MODE"] = "local"
        if args.vllm_url:
            os.environ["AITHER_VLLM_URL"] = args.vllm_url
        if args.aithercore_url:
            os.environ["AITHERCORE_URL"] = args.aithercore_url
        if args.local_bridge_url:
            os.environ["AITHER_LOCAL_BRIDGE_URL"] = args.local_bridge_url
        if args.llamacpp_url:
            os.environ["LLAMACPP_URL"] = args.llamacpp_url
        if args.genesis_url:
            os.environ["AITHER_URL"] = args.genesis_url
        os.environ["AITHERNODE_PORT"] = str(args.port)
        os.environ["AITHERNODE_BIND_HOST"] = str(args.host)  # the startup bind warning reads this env

        import uvicorn
        uvicorn.run(
            "awnode.server:app",
            host=args.host,
            port=args.port,
            log_level="info",
        )

    elif args.command == "status":
        asyncio.run(_status())

    elif args.command == "connect":
        api_key = args.api_key or os.environ.get("AITHER_API_KEY", "")
        enroll_token = getattr(args, "enroll_token", None)
        portal_url = getattr(args, "portal_url", None)

        if not api_key and not enroll_token:
            # No token: "Join the Aitherium workspace" -- browser sign-in (RFC 8628),
            # then enroll-self + the member's settings. Never a pasted command.
            sys.exit(_connect_browser(portal_url or ""))

        asyncio.run(_connect(
            api_key=api_key,
            enroll_token=enroll_token,
            portal_url=portal_url,
        ))

    elif args.command == "login":
        sys.exit(_login(args))

    elif args.command == "setup" and getattr(args, "target", None) == "comfyui":
        from awnode.comfyui_setup import _setup_comfyui
        sys.exit(asyncio.run(_setup_comfyui(
            profile=args.profile,
            workspace_id=args.workspace_id,
            tenant=args.tenant,
            mesh_url=args.mesh_url,
            port=args.port,
            skip_models=args.skip_models,
            dry_run=args.dry_run,
        )))

    elif args.command == "setup":
        if getattr(args, "target", None):
            print(f"Unknown setup target: {args.target!r}. "
                  "Use 'comfyui' or omit for default backend setup.")
            sys.exit(2)
        asyncio.run(_setup(
            cloud_only=args.cloud,
            model=args.model,
            skip_model=args.skip_model,
        ))

    elif args.command == "mcp":
        from awnode.mcp_server import main as mcp_main
        # Forward args to mcp_server's argparse
        sys.argv = ["awnode-mcp",
                     "--transport", args.transport,
                     "--host", args.host,
                     "--port", str(args.port)]
        if getattr(args, "allow_sandbox", False):
            sys.argv.append("--allow-sandbox")
        mcp_main()

    elif args.command == "mcp-config":
        _mcp_config(getattr(args, "format", "mcp-json"))

    elif args.command == "ext":
        sys.exit(asyncio.run(_ext(args)) or 0)

    elif args.command == "deploy":
        asyncio.run(_deploy(args.service, args.target, args.strategy))

    elif args.command == "doctor":
        sys.exit(asyncio.run(_doctor(emit_json=args.json, timeout=args.timeout)))

    elif args.command == "presence":
        sys.exit(_presence(args))

    elif args.command == "service":
        from awnode.service_install import service_action
        try:
            result = service_action(args.action, port=args.port, host=args.service_host)
            print(f"[service] {result}")
        except (RuntimeError, ValueError, OSError) as e:
            print(f"[service] ERROR: {e}")
            sys.exit(1)

    else:
        parser.print_help()


def _presence(args) -> int:
    """`awnode presence ...` — exit 0 ok/valid, 1 refused/invalid, 2 cannot judge.

    A verifier must be able to say "I could not judge this" out loud: an
    unreachable URL is 2, never a pass and never the same 1 as a bad signature.
    """
    from pathlib import Path

    from awnode import aithernet_presence

    action = getattr(args, "presence_action", None)

    if action == "show":
        card = aithernet_presence.current_card()
        if card is None:
            print(json.dumps({"published": False}))
            return 0
        print(json.dumps(card, indent=2, sort_keys=True))
        return 0

    if action == "publish":
        config = {}
        if args.visibility:
            config["visibility"] = args.visibility
        if args.disclose is not None:
            wanted = {b.strip() for b in args.disclose.split(",") if b.strip()}
            unknown = sorted(wanted - set(aithernet_presence.FIELDS))
            if unknown:
                print(f"[presence] unknown disclosure bit(s): {', '.join(unknown)}")
                print(f"[presence] known: {', '.join(aithernet_presence.FIELDS)}")
                return 1
            config["fields"] = {name: name in wanted for name in aithernet_presence.FIELDS}
        if args.lends is not None:
            config["lends"] = [k.strip() for k in args.lends.split(",") if k.strip()]
        if args.volunteer:
            config["volunteer"] = args.volunteer
        if args.display_name is not None:
            config["display_name"] = args.display_name
        if args.hostname is not None:
            config["hostname"] = args.hostname
        if args.ttl is not None:
            config["ttl_seconds"] = args.ttl
        try:
            card = aithernet_presence.publish(config)
        except aithernet_presence.PresenceError as e:
            print(f"[presence] refused: {e}")
            return 1
        print(json.dumps(card, indent=2, sort_keys=True))
        return 0

    if action == "withdraw":
        try:
            stone = aithernet_presence.withdraw()
        except aithernet_presence.PresenceError as e:
            print(f"[presence] refused: {e}")
            return 1
        print(json.dumps(stone, indent=2, sort_keys=True))
        return 0

    if action == "verify":
        target = args.target
        try:
            if target.startswith(("http://", "https://")):
                import httpx

                resp = httpx.get(target, timeout=15.0)
                if resp.status_code != 200:
                    print(f"[presence] cannot judge: {target} returned {resp.status_code}")
                    return 2
                try:
                    card = resp.json()
                except ValueError as e:
                    print(f"[presence] invalid: response is not JSON ({e})")
                    return 1
                info = aithernet_presence.verify(card)
            else:
                info = aithernet_presence.verify_file(Path(target))
        except aithernet_presence.PresenceUnreadableError as e:
            print(f"[presence] cannot judge: {e}")
            return 2
        except aithernet_presence.PresenceError as e:
            print(f"[presence] invalid: {e}")
            return 1
        except Exception as e:  # network, DNS, TLS: could not judge, never a pass
            print(f"[presence] cannot judge: {e}")
            return 2
        if args.json:
            print(json.dumps(info, indent=2, sort_keys=True))
        else:
            kind = "tombstone" if info["tombstone"] else "presence card"
            print(f"valid — {kind} from {info['node_id']}")
            print(f"  visibility: {info['visibility']}   seq: {info['seq']}")
            print(f"  expires: {info['expires_at']}")
        return 0

    print("usage: awnode presence {show|publish|withdraw|verify <url|file>}")
    return 2


async def _doctor(*, emit_json: bool = False, timeout: float = 3.0) -> int:
    """End-to-end health check.

    Returns exit code: 0 if everything healthy, 1 if any required surface
    is degraded, 2 if hard failure (no license + no offline grace).
    """
    import httpx
    from pathlib import Path

    aither_home = Path(os.environ.get("AITHER_HOME", str(Path.home() / ".aither")))
    license_cache = aither_home / "license.json"
    portal_token = aither_home / "portal.token"

    report: dict = {
        "aither_home": str(aither_home),
        "checks": {},
        "summary": {"ok": 0, "warn": 0, "fail": 0},
    }

    def record(name: str, status: str, detail: str = "", **extra) -> None:
        report["checks"][name] = {"status": status, "detail": detail, **extra}
        report["summary"][status] = report["summary"].get(status, 0) + 1

    # 1. AITHER_HOME directory
    if aither_home.exists():
        record("aither_home", "ok", f"{aither_home}")
    else:
        record("aither_home", "warn", "missing — will be created on first run")

    # 2. License cache + entitlement
    if license_cache.exists():
        try:
            ent = json.loads(license_cache.read_text())
            plan = ent.get("plan", "?")
            expires = ent.get("expires_at", "?")
            record("license_cache", "ok", f"plan={plan} expires={expires}", plan=plan)
        except Exception as e:
            record("license_cache", "fail", f"unreadable: {e}")
    else:
        record("license_cache", "warn", "no cached entitlement — free tier in effect")

    # 3. API key env
    api_key = os.environ.get("AITHER_API_KEY", "")
    if api_key:
        masked = api_key[:6] + "…" + api_key[-4:] if len(api_key) > 12 else "set"
        record("api_key", "ok", f"AITHER_API_KEY={masked}")
    else:
        record("api_key", "warn", "AITHER_API_KEY not set — paid features will be locked")

    # 4. Portal token (from `awnode login` / `adk login`)
    if portal_token.exists():
        try:
            size = portal_token.stat().st_size
            record("portal_token", "ok", f"{portal_token} ({size}B)")
        except Exception as e:
            record("portal_token", "warn", str(e))
    else:
        record("portal_token", "warn", "no portal token — run `awnode login`")

    # 5. Backend reachability across Local, Bridge / OAuth, and Cloud lanes
    from awnode._backends import (
        DEFAULT_AITHERCORE_URL,
        DEFAULT_ELYSIUM_URL,
        default_local_bridge_url,
        is_safe_custom_base,
        openai_endpoint,
        strip_v1_suffix,
    )

    google_oauth_file = aither_home / "google_ai_plan_auth.json"
    if google_oauth_file.exists():
        record("google_oauth", "ok", f"Google AI Plan / Ultra OAuth configured ({google_oauth_file})", lane="bridge")
    else:
        record(
            "google_oauth",
            "warn",
            "not configured — run `adk auth google-ai-plan` or `awsh auth add google-ai-ultra`",
            lane="bridge",
        )

    custom_url = os.environ.get("AITHERNODE_CUSTOM_BACKEND_URL", "").strip().rstrip("/")
    custom_key = os.environ.get("AITHERNODE_CUSTOM_BACKEND_API_KEY", "").strip()
    elysium_url = os.environ.get("AITHER_CLOUD_URL", DEFAULT_ELYSIUM_URL)

    # (name, url, probe_kind, lane)
    backends = [
        ("genesis", os.environ.get("AITHER_URL", "http://localhost:8001"), "health", "local"),
        (
            "aithercore",
            os.environ.get(
                "AITHERCORE_URL",
                os.environ.get("AITHERNODE_AITHERCORE_URL", DEFAULT_AITHERCORE_URL),
            ),
            "openai",
            "local",
        ),
        ("vllm", os.environ.get("AITHER_VLLM_URL", "http://localhost:8120"), "openai", "local"),
        ("llamacpp", os.environ.get("LLAMACPP_URL", "http://localhost:8200"), "openai", "local"),
        # LM Studio has no /health; its OpenAI-compatible /v1/models is the liveness surface.
        (
            "lmstudio",
            os.environ.get(
                "AITHERNODE_LMSTUDIO_URL", os.environ.get("LMSTUDIO_URL", "http://127.0.0.1:1234")
            ),
            "openai",
            "local",
        ),
        ("local_bridge", default_local_bridge_url(), "openai", "bridge"),
        ("elysium", elysium_url, "health", "cloud"),
        ("gateway", os.environ.get("AITHER_CLOUD_URL", "https://gateway.aitherium.com"), "health", "cloud"),
    ]
    if custom_url:
        backends.append(("custom_backend", custom_url, "custom", "cloud"))

    async with httpx.AsyncClient(timeout=timeout) as client:
        for name, url, kind, lane in backends:
            if kind in ("openai", "custom"):
                target = openai_endpoint(url, "/v1/models")
            else:
                target = f"{strip_v1_suffix(url)}/health"
            headers = (
                {"Authorization": f"Bearer {custom_key}"}
                if (kind == "custom" and custom_key and is_safe_custom_base(url))
                else None
            )
            try:
                r = await client.get(target, headers=headers)
                if kind == "custom" and not custom_key and r.status_code in (401, 403):
                    record(
                        name,
                        "ok",
                        f"{url} (auth-gated — preserves caller Authorization)",
                        lane=lane,
                    )
                elif r.status_code < 500:
                    note = ""
                    if name == "elysium" and r.status_code == 200 and not api_key:
                        note = " — anonymous free-tier available"
                    record(name, "ok", f"{url} ({r.status_code}){note}", lane=lane)
                else:
                    record(name, "warn", f"{url} -> {r.status_code}", lane=lane)
            except Exception as e:
                # Optional backends unreachable is a warn (not everyone runs all of them)
                record(name, "warn", f"{url} unreachable: {type(e).__name__}", lane=lane)

    # Compute exit code
    fail = report["summary"].get("fail", 0)
    warn = report["summary"].get("warn", 0)
    # Hard fail only if license cache is corrupt; otherwise warns are OK
    exit_code = 2 if fail else (1 if warn > 4 else 0)

    if emit_json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print("awnode Doctor")
        print("=" * 60)
        print(f"AITHER_HOME: {aither_home}")
        print()
        glyph = {"ok": "[OK]  ", "warn": "[WARN]", "fail": "[FAIL]"}
        lane_titles = [
            (None, "Environment & Auth"),
            ("local", "Local Inference Lane"),
            ("bridge", "Bridge / OAuth Lane (Antigravity / Google AI Ultra)"),
            ("cloud", "Cloud API & Elysium Lane"),
        ]
        for lane_key, title in lane_titles:
            items = [
                (name, info)
                for name, info in report["checks"].items()
                if info.get("lane") == lane_key
            ]
            if not items:
                continue
            print(f"{title}:")
            for name, info in items:
                print(f"  {glyph.get(info['status'], '[?]   ')} {name:<16} {info['detail']}")
            print()
        s = report["summary"]
        print(f"Summary: {s.get('ok',0)} ok, {s.get('warn',0)} warn, {s.get('fail',0)} fail")
        if exit_code == 0:
            print("Status: healthy")
        elif exit_code == 1:
            print("Status: degraded (paid features may be unavailable)")
        else:
            print("Status: FAIL — license cache or required backend broken")

    return exit_code


async def _status():
    """Check backend availability across Local, Bridge / OAuth, and Cloud lanes."""
    import httpx
    from pathlib import Path
    from awnode._backends import (
        DEFAULT_AITHERCORE_URL,
        DEFAULT_ELYSIUM_URL,
        default_local_bridge_url,
        is_safe_custom_base,
        is_self_url,
        openai_endpoint,
        parse_port,
        read_config_inference_url,
        same_endpoint,
        strip_v1_suffix,
    )

    aither_home = Path(os.environ.get("AITHER_HOME", str(Path.home() / ".aither")))
    node_port = parse_port(os.environ.get("AITHERNODE_PORT", ""), 8090)
    elysium_url = os.environ.get("AITHER_CLOUD_URL", DEFAULT_ELYSIUM_URL)
    bridge_url = default_local_bridge_url()
    api_key = os.environ.get("AITHER_API_KEY", "").strip()
    custom_url = os.environ.get("AITHERNODE_CUSTOM_BACKEND_URL", "").strip().rstrip("/")
    custom_key = os.environ.get("AITHERNODE_CUSTOM_BACKEND_API_KEY", "").strip()

    local_checks = [
        ("Genesis", os.environ.get("AITHER_URL", "http://localhost:8001"), "health"),
        (
            "AitherCore",
            os.environ.get(
                "AITHERCORE_URL",
                os.environ.get("AITHERNODE_AITHERCORE_URL", DEFAULT_AITHERCORE_URL),
            ),
            "openai",
        ),
        (
            "vLLM",
            os.environ.get("AITHER_VLLM_URL", os.environ.get("VLLM_URL", "http://localhost:8120")),
            "openai",
        ),
        ("llama.cpp", os.environ.get("LLAMACPP_URL", "http://localhost:8200"), "openai"),
        ("Bonsai", os.environ.get("AITHER_BONSAI_URL", "http://localhost:8092"), "openai"),
        (
            "LM Studio",
            os.environ.get(
                "AITHERNODE_LMSTUDIO_URL", os.environ.get("LMSTUDIO_URL", "http://127.0.0.1:1234")
            ),
            "openai",
        ),
    ]

    cfg_url = read_config_inference_url()
    if cfg_url:
        already_listed = (
            any(same_endpoint(cfg_url, u) for _, u, _ in local_checks)
            or same_endpoint(cfg_url, bridge_url)
            or same_endpoint(cfg_url, elysium_url)
        )
        if is_self_url(cfg_url, node_port):
            local_checks.append(("Config", cfg_url, "self"))
        elif not already_listed:
            local_checks.append(("Config", cfg_url, "openai"))

    bridge_checks = [
        ("LocalBridge", bridge_url, "openai"),
    ]
    cloud_checks = [
        ("Elysium", elysium_url, "elysium"),
    ]
    if custom_url:
        cloud_checks.append(("Custom", custom_url, "custom"))

    async def _probe_row(name: str, url: str, kind: str) -> str:
        if kind == "self" or (kind == "openai" and is_self_url(url, node_port)):
            return f"SKIPPED (awnode port {node_port})"
        try:
            async with httpx.AsyncClient(timeout=3.0) as c:
                if kind in ("openai", "custom"):
                    target = openai_endpoint(url, "/v1/models")
                else:
                    target = f"{strip_v1_suffix(url)}/health"
                headers = (
                    {"Authorization": f"Bearer {custom_key}"}
                    if (kind == "custom" and custom_key and is_safe_custom_base(url))
                    else None
                )
                r = await c.get(target, headers=headers)
                if kind == "custom" and not custom_key and r.status_code in (401, 403):
                    return "UP (auth required — forwards caller key)"
                if r.status_code == 200:
                    if kind in ("openai", "custom"):
                        model_ids = []
                        try:
                            body = r.json()
                            items = body.get("data") or body.get("models") or []
                            model_ids = [
                                str(m.get("id") or m.get("name") or m.get("model"))
                                for m in items
                                if isinstance(m, dict)
                                and (m.get("id") or m.get("name") or m.get("model"))
                            ]
                        except Exception:
                            model_ids = []
                        return f"UP ({', '.join(model_ids[:3])})" if model_ids else "UP"
                    if kind == "elysium":
                        return "UP (API key)" if api_key else "UP (anonymous free-tier)"
                    return "UP"
                return f"HTTP {r.status_code}"
        except Exception:
            return "DOWN"

    print("awnode Backend Status")
    print("=" * 40)

    print("Local:")
    for name, url, kind in local_checks:
        st = await _probe_row(name, url, kind)
        icon = "+" if st == "UP" or st.startswith("UP ") else "-"
        print(f"  [{icon}] {name:12s} {url:40s} {st}")

    print("\nBridge / OAuth:")
    for name, url, kind in bridge_checks:
        st = await _probe_row(name, url, kind)
        icon = "+" if st == "UP" or st.startswith("UP ") else "-"
        print(f"  [{icon}] {name:12s} {url:40s} {st}")
    google_oauth_file = aither_home / "google_ai_plan_auth.json"
    if google_oauth_file.exists():
        print(f"  [+] {'Google OAuth':12s} {str(google_oauth_file):40s} CONFIGURED")
    else:
        print(f"  [-] {'Google OAuth':12s} {'not configured':40s} run `adk auth google-ai-plan`")

    print("\nCloud:")
    for name, url, kind in cloud_checks:
        st = await _probe_row(name, url, kind)
        icon = "+" if st == "UP" or st.startswith("UP ") else "-"
        print(f"  [{icon}] {name:12s} {url:40s} {st}")

    # Enrollment: a dead or expiring token is the most common silent failure (sync,
    # register and heartbeat all 401), so say it here in plain words.
    try:
        from awnode.sync import WorkspaceSyncClient
        sc = WorkspaceSyncClient()
        sc._load_local_state()
        if sc._tenant_scoped_token:
            exp = sc._token_expires_at or "unknown"
            if sc.token_expired():
                print(f"  [-] Enrollment   token EXPIRED ({exp}) -- re-enroll: "
                      "awnode connect --enroll-token=TOKEN")
            else:
                print(f"  [+] Enrollment   token valid until {exp}")
    except Exception:
        pass

    # Check for running Node
    node_running = False
    try:
        async with httpx.AsyncClient(timeout=2.0) as c:
            r = await c.get(f"http://localhost:{node_port}/status")
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, dict) and "mode" in data:
                    node_running = True
                    print(
                        f"\nNode running on port {data.get('port', node_port)} "
                        f"— mode: {data.get('mode', '?')}"
                    )
    except Exception:
        pass
    if not node_running:
        print("\nNode not running. Start with: awnode start")


_DEFAULT_IDENTITY_URL = "https://idp.aitherium.com"


def _login(args) -> int:
    """Authenticate — API key, or browser device flow (RFC 8628).

    Primary path delegates to adk's richer ``cmd_login`` (device / email / key
    + endpoint persistence). If adk isn't importable (e.g. a stripped standalone
    binary), we fall back to a self-contained stdlib device flow so login ALWAYS
    works with zero extra dependencies. Either way credentials land in the shared
    ``~/.aither/auth.json`` that ``awnode connect`` and adk-backed tools read.
    """
    # Fast path: a directly-provided API key needs no network round-trip.
    api_key = getattr(args, "api_key", None)
    identity_url = (
        getattr(args, "portal_url", None)
        or os.environ.get("AITHER_PORTAL_URL")
        or os.environ.get("AITHERIDENTITY_URL")
        or _DEFAULT_IDENTITY_URL
    ).rstrip("/")

    # Primary: reuse adk's richer login if adk is installed. Dynamic import so a
    # stripped standalone binary (adk not bundled) simply falls through to the
    # self-contained flow below instead of dragging the whole adk monolith.
    try:
        import importlib
        cmd_login = importlib.import_module("adk.cli").cmd_login
    except Exception:  # noqa: BLE001 — ImportError, AttributeError, or a broken adk env
        cmd_login = None
    if cmd_login is not None:
        from argparse import Namespace
        ns = Namespace(
            portal_url=getattr(args, "portal_url", None),
            api_key=api_key,
            email=getattr(args, "email", None),
            password=getattr(args, "password", None),
        )
        try:
            return int(cmd_login(ns) or 0)
        except SystemExit as e:  # cmd_login may sys.exit on some paths
            return int(e.code or 0)

    # Fallback: self-contained.
    if getattr(args, "email", None):
        print("  Email/password login needs the adk package. Install: pip install awdk")
        return 1
    if api_key:
        _save_auth_json(identity_url, {"access_token": api_key, "token_type": "api_key"})
        print("  API key saved to ~/.aither/auth.json")
        return 0
    try:
        token = _device_flow_standalone(identity_url)
    except RuntimeError as exc:
        print(f"  Error: {exc}")
        return 1
    _save_auth_json(identity_url, token)
    print("  Signed in. Credentials saved to ~/.aither/auth.json")
    return 0


def _device_flow_standalone(identity_url: str) -> dict:
    """Minimal RFC-8628 device-code flow using only the stdlib.

    Hits the same AitherIdentity endpoints as adk (``/auth/device/code`` +
    ``/auth/device/token``) so a standalone binary authenticates identically.
    """
    import json as _json
    import time
    import urllib.error
    import urllib.request
    import webbrowser

    ua = "awnode/login"

    def _post(path: str, body: dict) -> dict:
        req = urllib.request.Request(
            f"{identity_url}{path}",
            data=_json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Accept": "application/json", "User-Agent": ua},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            return _json.loads(resp.read())

    try:
        data = _post("/auth/device/code", {"client_name": "awnode", "scopes": "full"})
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"Cannot reach {identity_url}: {exc}") from exc

    user_code = data["user_code"]
    device_code = data["device_code"]
    verify = data.get("verification_uri_complete") or data.get("verification_uri", "")
    interval = max(2, int(data.get("interval", 5)))
    expires_in = int(data.get("expires_in", 900))

    print()
    print(f"  Your code: {user_code}")
    print(f"  Opening browser to: {verify}")
    print("  (If it doesn't open, visit the URL and enter the code.)")
    try:
        webbrowser.open(verify)
    except OSError:
        pass
    print("  Waiting for approval", end="", flush=True)

    deadline = time.time() + expires_in
    while time.time() < deadline:
        time.sleep(interval)
        try:
            result = _post("/auth/device/token", {"device_code": device_code})
        except urllib.error.HTTPError as exc:
            if exc.code == 400:
                try:
                    detail = _json.loads(exc.read()).get("detail", "")
                except (ValueError, OSError):
                    detail = ""
                if detail in ("expired_token", "invalid_device_code"):
                    print()
                    raise RuntimeError(f"{detail}. Run `awnode login` again.") from exc
            print(".", end="", flush=True)
            continue
        except (urllib.error.URLError, OSError):
            print(".", end="", flush=True)
            continue
        if result.get("status") == "authorization_pending":
            print(".", end="", flush=True)
            continue
        if result.get("access_token"):
            print(" approved!")
            return result
        print(".", end="", flush=True)

    print()
    raise RuntimeError("Timed out waiting for approval. Run `awnode login` again.")


def _save_auth_json(endpoint: str, token: dict) -> None:
    """Persist credentials to ~/.aither/auth.json in the shared adk/shell format."""
    import stat
    from pathlib import Path

    path = Path(os.environ.get("AITHER_HOME", str(Path.home() / ".aither"))) / "auth.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "endpoint": endpoint,
        "token_type": token.get("token_type", "bearer"),
        "access_token": token.get("access_token", ""),
        "expires_at": token.get("expires_at", ""),
        "user": token.get("user", {}),
    }
    store = {"version": 1, "active_profile": "portal", "profiles": {"portal": profile}}
    path.write_text(json.dumps(store, indent=2, default=str), encoding="utf-8")
    try:
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


ENROLL_SELF_PATH = "/api/v1/me/device/enroll-self"
#: Veil's authenticated pass-through to Genesis (forwards the caller's bearer).
JOIN_BASE = "https://api.aitherium.com/api/bridge/genesis"


def _connect_browser(portal_url: str = "", *, join=None, device_flow=None,
                     post=None, pull=None) -> int:
    """``awnode connect`` with no token: the browser device flow, then enroll-self.

    With adk installed this IS ``adk join --workspace`` (one implementation: device
    flow, enroll-self, per-member awsettings, session bearer, Company Room). A stripped
    standalone binary runs the stdlib device flow and calls enroll-self itself.
    """
    if join is None:
        try:
            import importlib
            join = importlib.import_module("adk.invite_enroll").run_workspace_join
        except Exception:  # noqa: BLE001 -- adk absent: the standalone path below
            join = None
    if join is not None:
        return int(join("", label="awnode") or 0)
    from awnode import sync as _sync

    identity_url = (os.environ.get("AITHER_PORTAL_URL") or _DEFAULT_IDENTITY_URL).rstrip("/")
    try:
        token = (device_flow or _device_flow_standalone)(identity_url)
    except RuntimeError as exc:
        print(f"  Error: {exc}")
        return 1
    bearer = str(token.get("access_token") or "")
    if not bearer:
        print("  Sign-in did not finish. Run `awnode connect` again.")
        return 1
    _save_auth_json(identity_url, token)
    import platform as _pf
    base = (portal_url or os.environ.get("AITHER_JOIN_URL") or JOIN_BASE).rstrip("/")
    facts = {"label": "awnode", "model": _pf.node()[:60] or "awnode",
             "platform": {"windows": "windows", "darwin": "macos",
                          "linux": "linux"}.get(_pf.system().lower(), "other")}
    if post is None:
        import httpx

        def post(url, body):
            return httpx.post(url, json=body, timeout=30.0,
                              headers={"Authorization": f"Bearer {bearer}"})
    resp = post(f"{base}{ENROLL_SELF_PATH}", facts)
    if getattr(resp, "status_code", 0) != 201:
        print(f"  Device not added ({getattr(resp, 'status_code', '?')})")
        return 1
    print(f"  Device added (device {resp.json().get('device_id')})")
    pulled = (pull or _sync.pull_member_settings)()
    print(f"  Settings: {pulled}/{len(_sync.MEMBER_SETTINGS_DOMAINS)} domains pulled")
    return 0


async def _connect(
    api_key: str = "",
    enroll_token: str = "",
    portal_url: str = "",
):
    """Register with Elysium or enroll via token."""
    import httpx
    import platform
    from pathlib import Path

    # Resolve portal URL
    if not portal_url:
        # api.aitherium.com is the live app host (Veil); portal.* is retired.
        portal_url = os.environ.get("AITHER_CLOUD_URL", "https://api.aitherium.com")

    aither_home = Path(os.environ.get("AITHER_HOME", str(Path.home() / ".aither")))
    state_file = aither_home / "sync_state.json"

    # Path 1: Exchange enrollment token for workspace-scoped token
    if enroll_token:
        print("Exchanging enrollment token for workspace token...")
        try:
            async with httpx.AsyncClient(timeout=15.0) as c:
                resp = await c.post(
                    f"{portal_url}/v1/workspace/api-keys/enrollment-token/exchange",
                    json={"enrollment_token": enroll_token},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    workspace_token = data.get("token", "")
                    node_id = data.get("node_id", "")
                    if workspace_token:
                        # Save token to local state
                        import json
                        aither_home.mkdir(parents=True, exist_ok=True)
                        state = {}
                        if state_file.exists():
                            try:
                                state = json.loads(state_file.read_text())
                            except Exception:
                                pass
                        state["tenant_scoped_token"] = workspace_token
                        state["node_id"] = node_id
                        # Recorded so the node can say "re-enroll" before the 30-day
                        # token dies, instead of 401ing silently afterwards.
                        if data.get("expires_at"):
                            state["tenant_scoped_token_expires_at"] = data["expires_at"]
                        # 0600 from the first byte: this file holds a bearer token,
                        # and write_text() created it at the default umask.
                        fd = os.open(state_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                        with os.fdopen(fd, "w") as fh:
                            fh.write(json.dumps(state, indent=2))
                        print(
                            f"✓ Token saved for node {node_id} "
                            f"(expires {data.get('expires_at', '?')})"
                        )
                        print("Start sync with: awnode start")
                        return
                elif resp.status_code == 401:
                    print("Error: Invalid or expired enrollment token")
                else:
                    print(
                        f"Error: Token exchange failed "
                        f"({resp.status_code}): {resp.text[:200]}"
                    )
        except Exception as e:
            print(f"Error exchanging enrollment token: {e}")
        sys.exit(1)

    # Path 2: Traditional API key registration
    if api_key:
        from adk.client import GatewayClient

        gw = GatewayClient(api_key=api_key)
        hostname = platform.node() or "local"

        try:
            result = await gw.register_agent(
                name=f"node-{hostname}",
                capabilities=["chat", "code", "filesystem", "git", "vllm", "llamacpp"],
                description=f"awnode on {hostname} ({platform.system()})",
            )
            print(f"Connected! Agent ID: {result.get('agent_id', '?')}")
            print(f"Save your API key: export AITHER_API_KEY={api_key}")

            # Save to config
            try:
                from adk.shell.config import CONFIG_FILE
                import yaml

                cfg = {}
                if CONFIG_FILE.exists():
                    with open(CONFIG_FILE) as f:
                        cfg = yaml.safe_load(f) or {}
                cfg["api_key"] = api_key
                with open(CONFIG_FILE, "w") as f:
                    yaml.dump(cfg, f)
                print(f"Saved to {CONFIG_FILE}")
            except Exception:
                pass
        except Exception as e:
            print(f"Connection failed: {e}")
            sys.exit(1)


async def _deploy(service: str, target: str, strategy: str):
    """Deploy via AitherComet."""
    import httpx

    genesis_url = os.environ.get("AITHER_URL", "http://localhost:8001")
    api_key = os.environ.get("AITHER_API_KEY", "")

    print(f"Deploying {service} → {target} ({strategy})...")
    try:
        async with httpx.AsyncClient(timeout=60.0) as c:
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            r = await c.post(f"{genesis_url}/deploy/deploy", json={
                "service": service,
                "target": target,
                "strategy": strategy,
            }, headers=headers)
            data = r.json()
            if r.status_code == 200:
                print(f"Deployment started: {data.get('deployment_id', '?')}")
                print(f"Status: {data.get('status', '?')}")
            else:
                print(f"Error: {data}")
    except Exception as e:
        print(f"Deploy failed: {e}")
        print("Is Genesis running? Start AitherOS or connect to cloud.")
        sys.exit(1)


def sandbox_main(argv) -> int:
    """``awnode sandbox new|run|ls|stop|rm`` -- see awnode/sandbox.py. Returns the exit code."""
    from awnode import sandbox as sb

    p = argparse.ArgumentParser(prog="awnode sandbox",
                                description="Your own locked-down sandbox on this machine")
    ssub = p.add_subparsers(dest="action")
    new_p = ssub.add_parser("new", help="Make a sandbox (no network, read-only, own /work)")
    new_p.add_argument("--name", default="", help="Short name (default t1, t2, ...)")
    new_p.add_argument("--image", default="", help="Image (default: the pinned dev workspace)")
    new_p.add_argument("--net", action="store_true",
                       help="Allow network egress (off by default; recorded on the sandbox)")
    new_p.add_argument("--json", action="store_true", help="Print the record as JSON")
    run_p = ssub.add_parser("run", help="Run a command inside a sandbox: run t1 -- <cmd...>")
    run_p.add_argument("ident", help="Sandbox id or name")
    run_p.add_argument("cmd", nargs=argparse.REMAINDER, help="-- then the command")
    ls_p = ssub.add_parser("ls", help="List your sandboxes")
    ls_p.add_argument("--json", action="store_true")
    stop_p = ssub.add_parser("stop", help="Stop a sandbox (keeps it)")
    stop_p.add_argument("ident")
    rm_p = ssub.add_parser("rm", help="Remove a sandbox (asks before deleting its /work)")
    rm_p.add_argument("ident")
    rm_p.add_argument("--keep-work", action="store_true", help="Keep the workspace folder")
    rm_p.add_argument("--yes", "-y", action="store_true",
                      help="Delete the workspace folder without asking")
    args = p.parse_args(argv)

    def fail(exc) -> int:
        print(f"awnode sandbox: {exc}", file=sys.stderr)
        if getattr(exc, "next_step", ""):
            print(f"  next: {exc.next_step}", file=sys.stderr)
        return int(getattr(exc, "exit_code", 1))

    try:
        if args.action == "new":
            print("Making your sandbox (the first one downloads the image, which can take "
                  "a few minutes)...", file=sys.stderr)
            rec = sb.create(name=args.name, image=args.image, net=args.net)
            sb.post_journey_fact(rec)
            if args.json:
                print(json.dumps(rec.to_dict(), indent=2))
            else:
                print(f"id {rec.id}  name {rec.name}  engine {rec.engine}  "
                      f"network {rec.network}")
                print(f"workspace {rec.workspace}  (inside the box: /work)")
                print(sb.ready_line(rec))
            return 0
        if args.action == "run":
            cmd = list(args.cmd)
            if cmd and cmd[0] == "--":
                cmd = cmd[1:]
            return sb.exec_in(args.ident, cmd, stream=True).returncode
        if args.action == "ls":
            out = sb.listing()
            if args.json:
                print(json.dumps(out, indent=2))
                return 0
            if not out["sandboxes"]:
                print("No sandboxes yet - next: awnode sandbox new")
            for r in out["sandboxes"]:
                print(f"{r['name']:<8} {r['id']:<10} {r['status']:<10} {r['engine']:<18} "
                      f"net={r['network']:<6} expires {r['expires']}  {r['workspace']}")
            for eng, names in out["orphans"].items():
                print(f"(on {eng}: containers with no record: {', '.join(names)})")
            return 0
        if args.action == "stop":
            rec = sb.stop(args.ident)
            print(f"sandbox {rec.name} stopped - next: awnode sandbox run {rec.name} -- ... "
                  f"(starts it again) or awnode sandbox rm {rec.name}")
            return 0
        if args.action == "rm":
            rec = sb.find(args.ident)
            delete = False
            if not args.keep_work:
                if args.yes:
                    delete = True
                elif sys.stdin.isatty():
                    ans = input(f"Also delete its workspace {rec.workspace}? [y/N] ")
                    delete = ans.strip().lower() in ("y", "yes")
            out = sb.remove(args.ident, delete_workspace=delete)
            kept = "" if out["workspace_deleted"] else f"; workspace kept at {out['workspace']}"
            print(f"sandbox {out['name']} removed{kept}")
            return 0
    except sb.SandboxError as exc:
        return fail(exc)
    print("awnode sandbox: say what to do: new, run, ls, stop or rm", file=sys.stderr)
    p.print_help()
    return 2


async def _setup(cloud_only: bool = False, model: str = None, skip_model: bool = False):
    """Detect hardware, configure backends, optionally pull models."""
    import shutil
    import subprocess
    from pathlib import Path

    import yaml

    config_dir = Path(os.environ.get("AITHER_HOME", str(Path.home() / ".aither")))
    config_file = config_dir / "config.yaml"
    config_dir.mkdir(parents=True, exist_ok=True)

    cfg = {}
    if config_file.exists():
        with open(config_file) as f:
            cfg = yaml.safe_load(f) or {}

    print("awnode Setup")
    print("=" * 40)

    # -- GPU Detection --
    gpu_vram = 0
    gpu_name = ""
    if not cloud_only:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0:
                line = result.stdout.strip().split("\n")[0]
                parts = line.rsplit(",", 1)
                gpu_name = parts[0].strip()
                gpu_vram = int(parts[1].strip()) if len(parts) > 1 else 0
                print(f"  GPU: {gpu_name} ({gpu_vram} MB VRAM)")
            else:
                print("  GPU: Not detected (nvidia-smi failed)")
        except FileNotFoundError:
            print("  GPU: Not detected (nvidia-smi not found)")
        except Exception as e:
            print(f"  GPU: Detection error ({e})")

    cfg["gpu"] = {"name": gpu_name, "vram_mb": gpu_vram}

    # -- Backend Selection --
    if cloud_only:
        cfg["mode"] = "cloud"
        print("  Mode: cloud-only (Elysium)")
        api_key = cfg.get("api_key") or os.environ.get("AITHER_API_KEY", "")
        if not api_key:
            print("\n  Set your API key: awnode connect <your-api-key>")
    elif gpu_vram >= 16384:
        cfg["mode"] = "auto"
        print(f"  Recommended: vLLM (GPU has {gpu_vram}MB VRAM)")
        print("  Local models will use your GPU for fast inference.")
    elif gpu_vram >= 4096:
        cfg["mode"] = "auto"
        print(f"  Recommended: llama.cpp with a small GGUF model ({gpu_vram}MB VRAM)")
    else:
        cfg["mode"] = "auto"
        print("  Recommended: llama.cpp CPU mode or cloud")

    # -- llama.cpp Detection --
    # Weights are GGUF files from artifact.aitherium.com (awrtifact); awnode does not
    # download them -- it records which model the local llama-server should serve.
    has_llamacpp = shutil.which("llama-server") is not None
    cfg["llamacpp"] = {"available": has_llamacpp}
    if has_llamacpp:
        print("  llama.cpp: llama-server installed")
    else:
        print("  llama.cpp: llama-server not on PATH")
        if not cloud_only:
            print("    Install: https://github.com/ggml-org/llama.cpp/releases")
    if model and not skip_model and not cloud_only:
        cfg["llamacpp"]["default_model"] = model
        print(f"  Default local model: {model}")

    # -- vLLM Detection --
    import httpx
    vllm_url = os.environ.get("AITHER_VLLM_URL", "http://localhost:8120")
    try:
        async with httpx.AsyncClient(timeout=3.0) as c:
            r = await c.get(f"{vllm_url}/health")
            if r.status_code == 200:
                print(f"  vLLM: running at {vllm_url}")
                cfg["vllm"] = {"available": True, "url": vllm_url}
            else:
                cfg["vllm"] = {"available": False}
    except Exception:
        cfg["vllm"] = {"available": False}

    # -- Save config --
    with open(config_file, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    print(f"\n  Config saved: {config_file}")

    print("\n  Quick start:")
    print("    awnode start           # Start local gateway")
    print("    awnode mcp             # Start MCP server (for Claude Code)")
    print("    awnode mcp-config      # Get .mcp.json config")


def mcp_client_config(fmt: str = "mcp-json", awnode_path: str = "",
                      with_api_key: bool = False) -> str:
    """The MCP client config that runs ``awnode mcp`` over stdio.

    ``mcp-json``: the ``mcpServers`` block for ``.mcp.json`` (Claude Code, Cursor).
    ``hermes``: the ``mcp_servers`` block for Hermes Agent's ``~/.hermes/config.yaml``.
    The API key is never printed: Hermes resolves ``${AITHER_API_KEY}`` at connect time,
    and the ``.mcp.json`` form names the variable the same way.
    """
    path = awnode_path or "awnode"
    if fmt == "hermes":
        lines = ["mcp_servers:", "  awnode:", f"    command: {json.dumps(path)}",
                 '    args: ["mcp"]']
        if with_api_key:
            lines += ["    env:", '      AITHER_API_KEY: "${AITHER_API_KEY}"']
        return "\n".join(lines) + "\n"
    env = {"AITHER_API_KEY": "${AITHER_API_KEY}"} if with_api_key else {}
    return json.dumps({"mcpServers": {"awnode": {"command": path, "args": ["mcp"],
                                                 "env": env}}}, indent=2)


def _mcp_config(fmt: str = "mcp-json"):
    """Print the MCP client configuration (``--format mcp-json|hermes``)."""
    import shutil

    print(mcp_client_config(fmt, shutil.which("awnode") or "awnode",
                            with_api_key=bool(os.environ.get("AITHER_API_KEY", ""))))
    if fmt == "hermes":
        print("\nAdd the block above to ~/.hermes/config.yaml, then run `hermes mcp test awnode`.")
    else:
        print("\nAdd the above to your .mcp.json (Claude Code) or MCP settings (Cursor).")
        print("Or copy just the 'awnode' block into an existing .mcp.json.")


async def _ext(args):
    """Manage extensions: list, install, start, stop, status."""
    from awnode.extensions import get_extension_manager
    mgr = get_extension_manager()

    if args.ext_command == "list":
        catalog = mgr.list_catalog()
        if getattr(args, "json", False):
            print(json.dumps({"ok": True, "extensions": catalog}, default=str))
            return 0
        print(
            f"{'ID':15s} {'Name':20s} {'Category':10s} "
            f"{'Status':10s} {'GPU':5s} Description"
        )
        print("-" * 100)
        for ext in catalog:
            gpu = "Yes" if ext.get("gpu") else "No"
            print(
                f"{ext['id']:15s} {ext['name']:20s} "
                f"{ext.get('category', ''):10s} "
                f"{ext.get('status', 'available'):10s} "
                f"{gpu:5s} {ext['description'][:50]}"
            )

    elif args.ext_command == "install":
        result = await mgr.install(args.extension_id)
        failed = "error" in result
        if getattr(args, "json", False):
            print(json.dumps({"ok": not failed, "id": args.extension_id, **result},
                             default=str))
        elif failed:
            print(f"Error: {result['error']}")
            if result.get("hint"):
                print(f"Hint: {result['hint']}")
        else:
            print(f"Installed: {args.extension_id}")
        # A failed install exited 0, so a caller (adk's resolver) read it as installed.
        return 1 if failed else 0

    elif args.ext_command == "start":
        result = await mgr.start(args.extension_id)
        if "error" in result:
            print(f"Error: {result['error']}")
            if result.get("hint"):
                print(f"Hint: {result['hint']}")
        else:
            print(f"Started: {args.extension_id}")
            print(f"  URL: {result.get('url', '?')}")
            if result.get("tools"):
                print(f"  Tools: {', '.join(result['tools'])}")
        return 1 if "error" in result else 0

    elif args.ext_command == "stop":
        result = await mgr.stop(args.extension_id)
        if "error" not in result:
            print(f"Stopped: {args.extension_id}")
        else:
            print(f"Error: {result['error']}")
        return 1 if "error" in result else 0

    elif args.ext_command == "status":
        results = await mgr.health_check_all()
        if not results:
            print("No extensions running.")
        for ext_id, status in results.items():
            icon = "+" if status.get("status") == "running" else "-"
            print(
                f"  [{icon}] {ext_id:15s} "
                f"{status.get('url', ''):30s} "
                f"{status.get('status', '?')}"
            )

    else:
        print("Usage: awnode ext [list|install|start|stop|status]")
        return 2
    return 0


if __name__ == "__main__":
    main()
