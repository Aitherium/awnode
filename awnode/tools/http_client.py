"""
HTTP Client Tool
=================

General-purpose HTTP client for making web requests.
Uses httpx for async HTTP with timeout protection.
"""

import ipaddress
import json
import math
import time
from urllib.parse import urljoin, urlsplit

_MAX_RESPONSE_BYTES = 256_000
_MAX_REDIRECTS = 5
_BLOCKED_METADATA_HOSTS = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "instance-data",
})


def _validate_url(url: str) -> str | None:
    """Return an error string if ``url`` is disallowed (bad scheme or cloud metadata SSRF)."""
    try:
        parts = urlsplit((url or "").strip())
    except ValueError as exc:
        return f"Invalid URL: {exc}"
    if parts.scheme.lower() not in ("http", "https"):
        return f"Disallowed URL scheme: {parts.scheme!r} (only http/https allowed)"
    host = (parts.hostname or "").strip().lower().rstrip(".")
    if not host:
        return "URL is missing a hostname"
    if host in _BLOCKED_METADATA_HOSTS:
        return f"Refusing cloud metadata host: {host}"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None
    if ip.is_link_local or str(ip) == "fd00:ec2::254":
        return f"Refusing link-local/metadata IP address: {ip}"
    return None


async def http_request(
    url: str,
    method: str = "GET",
    body: str = "",
    headers: str = "{}",
    timeout: float = 30.0,
) -> str:
    """Make an HTTP request and return the response."""
    import httpx

    err = _validate_url(url)
    if err:
        return json.dumps({"error": err, "url": url})

    try:
        parsed_headers = json.loads(headers) if headers else {}
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid headers JSON"})
    if not isinstance(parsed_headers, dict):
        return json.dumps({"error": "Headers must be a JSON object"})
    clean_headers = {str(k): str(v) for k, v in parsed_headers.items()}

    if (
        not isinstance(timeout, (int, float))
        or isinstance(timeout, bool)
        or not math.isfinite(float(timeout))
    ):
        timeout = 30.0
    timeout = min(max(float(timeout), 0.5), 120.0)
    verb = (method or "GET").upper()
    t0 = time.monotonic()

    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            current_url = url
            current_method = verb
            current_body = body

            for _ in range(_MAX_REDIRECTS + 1):
                kwargs: dict = {"headers": dict(clean_headers)}

                if current_body and current_method in ("POST", "PUT", "PATCH"):
                    # Try to send as JSON if it parses, otherwise as text
                    try:
                        kwargs["json"] = json.loads(current_body)
                    except json.JSONDecodeError:
                        kwargs["content"] = current_body
                        if not any(k.lower() == "content-type" for k in kwargs["headers"]):
                            kwargs["headers"]["Content-Type"] = "text/plain"

                async with client.stream(current_method, current_url, **kwargs) as response:
                    if (
                        response.status_code in (301, 302, 303, 307, 308)
                        and response.headers.get("location")
                    ):
                        next_url = urljoin(str(response.url), response.headers["location"])
                        redir_err = _validate_url(next_url)
                        if redir_err:
                            return json.dumps(
                                {"error": f"Blocked redirect: {redir_err}", "url": next_url}
                            )
                        if response.status_code == 303 or (
                            response.status_code in (301, 302) and current_method == "POST"
                        ):
                            current_method = "GET"
                            current_body = ""
                        current_url = next_url
                        continue

                    buf = bytearray()
                    truncated = False
                    async for chunk in response.aiter_bytes():
                        remaining = (_MAX_RESPONSE_BYTES + 1) - len(buf)
                        if len(chunk) >= remaining:
                            buf.extend(chunk[:remaining])
                            truncated = len(buf) > _MAX_RESPONSE_BYTES
                            break
                        buf.extend(chunk)

                    raw_bytes = bytes(buf[:_MAX_RESPONSE_BYTES])
                    if truncated:
                        response_body: object = raw_bytes.decode("utf-8", errors="replace")
                    else:
                        text = raw_bytes.decode("utf-8", errors="replace")
                        try:
                            response_body = json.loads(text)
                        except Exception:
                            response_body = text

                    out = {
                        "status_code": response.status_code,
                        "headers": dict(response.headers),
                        "body": response_body,
                        "url": str(response.url),
                        "elapsed_ms": int((time.monotonic() - t0) * 1000),
                    }
                    if truncated:
                        out["truncated"] = True
                    return json.dumps(out)

            return json.dumps(
                {"error": f"Too many redirects (>{_MAX_REDIRECTS})", "url": current_url}
            )

    except httpx.TimeoutException:
        return json.dumps({"error": f"Request timed out after {timeout}s", "url": url})
    except httpx.ConnectError:
        return json.dumps({"error": f"Connection failed: {url}", "url": url})
    except Exception as e:
        return json.dumps({"error": str(e), "url": url})
