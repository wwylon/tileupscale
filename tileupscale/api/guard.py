"""Browser-facing protection for the unauthenticated local API.

* Host check: stops DNS rebinding (a foreign domain name pointed at 127.0.0.1).
* Origin check on state-changing methods: stops other web pages from POSTing to it.

Non-browser clients (curl, MCP, scripts) send no ``Origin`` and are unaffected.
"""

from __future__ import annotations

import ipaddress
import os
from collections.abc import Callable
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

_SAFE_METHODS = ("GET", "HEAD", "OPTIONS")


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def host_allowed(host_header: str) -> bool:
    """True for localhost, any IP literal, or a name in UPSCALE_ALLOWED_HOSTS.

    An IP literal cannot be rebound, so it is safe. UPSCALE_ALLOW_REMOTE turns the
    check off, because remote users reach the server by names we cannot know.
    """
    if _env_flag("UPSCALE_ALLOW_REMOTE"):
        return True
    try:
        name = (urlsplit(f"//{host_header}").hostname or "").lower()
    except ValueError:
        return False
    if name == "localhost" or name.endswith(".localhost"):
        return True
    extra = os.environ.get("UPSCALE_ALLOWED_HOSTS", "")
    if name and name in {h.strip().lower() for h in extra.split(",") if h.strip()}:
        return True
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def cross_site(request: Request) -> bool:
    """True when a browser says the request comes from another origin."""
    origin = request.headers.get("origin")
    if origin is not None:
        return urlsplit(origin).netloc.lower() != request.headers.get("host", "").lower()
    return request.headers.get("sec-fetch-site") == "cross-site"


# Room for multipart framing and the settings field around the file itself.
_FORM_SLACK = 2 * 1024 * 1024


def install_guard(app: FastAPI, max_upload: Callable[[], int]) -> None:
    @app.middleware("http")
    async def local_api_guard(request: Request, call_next):
        if not host_allowed(request.headers.get("host", "")):
            return JSONResponse(
                {"detail": "Host not allowed. Set UPSCALE_ALLOWED_HOSTS to add it."},
                status_code=403,
            )
        if request.method not in _SAFE_METHODS and cross_site(request):
            return JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
        # Refuse a declared oversize body before it is spooled to disk.
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > max_upload() + _FORM_SLACK:
            return JSONResponse({"detail": "Upload too large."}, status_code=413)
        return await call_next(request)
