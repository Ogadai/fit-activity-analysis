"""HTTP security middleware shared by the FastMCP server entrypoints."""

from __future__ import annotations

import ipaddress
import secrets
from typing import Any
from urllib.parse import urlparse

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response

from src import config

_TAILSCALE_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_LOCAL_HOST_SUFFIXES = (".local", ".lan", ".home", ".internal", ".ts.net")
_MCP_PROTECTED_PREFIXES = ("/mcp", "/sse", "/messages")


def _extract_hostname(host_header: str) -> str:
    """Extract lowercase hostname (without port or IPv6 brackets) from a Host header."""
    raw = (host_header or "").strip().lower()
    if not raw:
        return ""
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end != -1 else ""
    if ":" in raw:
        return raw.rsplit(":", 1)[0]
    return raw


def _extra_allowed_hosts() -> set[str]:
    raw = getattr(config, "MCP_ALLOWED_HOSTS", "") or ""
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


def is_allowed_local_host(host_header: str) -> bool:
    """
    Validate a Host header against DNS-rebinding attacks from public domains.

    Allows loopback, private LAN IPs, Tailscale CGNAT IPs (100.64.0.0/10),
    single-label Docker/LAN/MagicDNS hostnames (e.g. ``cycling-mcp``, ``cycling-coach``),
    local/tailnet domain suffixes (``.local``, ``.lan``, ``.home``, ``.internal``, ``.ts.net``),
    and any hostname explicitly configured in ``MCP_ALLOWED_HOSTS``.
    """
    raw = (host_header or "").strip().lower()
    if not raw:
        return False

    extra = _extra_allowed_hosts()
    if raw in extra:
        return True

    hostname = _extract_hostname(raw)
    if not hostname:
        return False
    if hostname in extra or hostname in {"localhost", "127.0.0.1", "::1"}:
        return True

    # Single-label hostname (Docker Compose service names, LAN/Tailscale short hostnames)
    if "." not in hostname and ":" not in hostname:
        return True

    if any(hostname.endswith(suffix) for suffix in _LOCAL_HOST_SUFFIXES):
        return True

    try:
        ip = ipaddress.ip_address(hostname)
        if ip.is_loopback or ip.is_private or ip.is_link_local:
            return True
        if isinstance(ip, ipaddress.IPv4Address) and ip in _TAILSCALE_CGNAT_NET:
            return True
    except ValueError:
        pass

    return False


def _is_allowed_origin(origin_header: str) -> bool:
    """Allow Origin headers only when they point to a local/private/tailnet host."""
    try:
        parsed = urlparse(origin_header)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    hostname = (parsed.hostname or "").lower()
    return bool(hostname) and is_allowed_local_host(hostname)


class ServerSecurityMiddleware(BaseHTTPMiddleware):
    """
    Protect FastMCP and Gemini proxy routes against DNS rebinding, cross-site browser
    requests, and (when ``MCP_AUTH_TOKEN`` is set) unauthenticated MCP access.
    """

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        host = (request.headers.get("host") or "").strip()
        if not is_allowed_local_host(host):
            return PlainTextResponse("Forbidden host", status_code=403)

        sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if sec_fetch_site and sec_fetch_site not in {"same-origin", "same-site", "none"}:
            return JSONResponse({"error": "Cross-site requests are forbidden"}, status_code=403)

        origin = (request.headers.get("origin") or "").strip()
        if origin and not _is_allowed_origin(origin):
            return JSONResponse({"error": "Forbidden origin"}, status_code=403)

        path = request.url.path
        expected_mcp_token = (getattr(config, "MCP_AUTH_TOKEN", "") or "").strip()
        if expected_mcp_token and any(
            path == prefix or path.startswith(f"{prefix}/") for prefix in _MCP_PROTECTED_PREFIXES
        ):
            auth_header = request.headers.get("authorization", "")
            provided = auth_header[7:].strip() if auth_header.startswith("Bearer ") else ""
            if not provided or not secrets.compare_digest(provided, expected_mcp_token):
                return JSONResponse({"error": "Unauthorized"}, status_code=401)

        return await call_next(request)
