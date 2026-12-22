"""HTTP hardening shared by the control panel and the launcher.

One ASGI middleware covers what both apps need on every request: a check
of the Host header, a size cap on request bodies, rejection of
state-changing requests that another site made the browser send, and
security headers on the response. Both apps listen without a login, so
the Host and cross-site checks are what stop any web page the user visits
from driving the panel on their own machine.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Optional, Sequence
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.middleware.gzip import GZipMiddleware

WEB_ROOT = Path(__file__).parent
STATIC_ROOT = WEB_ROOT / "static"
STATIC_URL = "/static"

MAX_BODY_BYTES = 64 * 1024
GZIP_MIN_BYTES = 1024
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
SAFE_METHODS = ("GET", "HEAD", "OPTIONS")
SAME_SITE_FETCHES = ("same-origin", "none")

# Everything is served from this origin. blob: is the reviewer's own
# video file, which the page plays without uploading it.
CONTENT_SECURITY_POLICY = "; ".join((
    "default-src 'none'",
    "script-src 'self'",
    "style-src 'self'",
    "img-src 'self'",
    "connect-src 'self'",
    "manifest-src 'self'",
    "media-src blob:",
    "base-uri 'none'",
    "form-action 'none'",
    "frame-ancestors 'none'",
    "require-trusted-types-for 'script'",
))
SECURITY_HEADERS = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
    "Permissions-Policy": (
        "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
    ),
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
}
HSTS = "max-age=31536000"
CACHE_FOREVER = "public, max-age=31536000, immutable"

ROBOTS_TXT = "User-agent: *\nDisallow: /api/\n"
_ASSET = re.compile(rf'(?<=")({STATIC_URL}/([\w.-]+))(?=")')


def _is_cross_site(headers: Headers) -> bool:
    """Whether a browser sent this request on behalf of another site.

    ``Sec-Fetch-Site`` is preferred because it survives proxies that
    rewrite Host (``gcloud run services proxy`` does). Requests with
    neither header do not come from a web page.

    Args:
        headers (Headers): The request headers.

    Returns:
        bool: True when the request should be refused.
    """
    site = headers.get("sec-fetch-site")
    if site is not None:
        return site not in SAME_SITE_FETCHES
    origin = headers.get("origin")
    return origin is not None and urlsplit(origin).netloc != headers.get("host")


class HardeningMiddleware:
    """Request checks and response headers, as plain ASGI."""

    def __init__(self, app, allowed_hosts: Optional[Sequence[str]] = None):
        """Wrap an ASGI app.

        Args:
            app: The downstream ASGI application.
            allowed_hosts (Optional[Sequence[str]]): Hostnames to
                accept; None accepts any.
        """
        self.app = app
        self.allowed_hosts = allowed_hosts

    async def __call__(self, scope, receive, send):
        """Check one request, then add headers to its response."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)

        async def send_hardened(message):
            if message["type"] == "http.response.start":
                self._add_headers(scope, headers, message)
            await send(message)

        async def refuse(status: int, detail: str):
            response = PlainTextResponse(
                json.dumps({"detail": detail}), status_code=status,
                media_type="application/json",
            )
            await response(scope, receive, send_hardened)

        hostname = urlsplit(f"//{headers.get('host', '')}").hostname
        if self.allowed_hosts is not None and hostname not in self.allowed_hosts:
            await refuse(400, "unexpected Host header")
            return
        if scope["method"] not in SAFE_METHODS and _is_cross_site(headers):
            await refuse(403, "cross-site request refused")
            return
        declared = headers.get("content-length", "0")
        if not declared.isdigit() or int(declared) > MAX_BODY_BYTES:
            await refuse(413, "request body too large")
            return
        received = 0

        async def receive_capped():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_BODY_BYTES:
                raise HTTPException(413, "request body too large")
            return message

        await self.app(scope, receive_capped, send_hardened)

    @staticmethod
    def _add_headers(scope, request_headers: Headers, message):
        """Attach security and caching headers to a response.

        Args:
            scope: The ASGI scope.
            request_headers (Headers): The request headers.
            message: The ``http.response.start`` message, edited in place.
        """
        headers = MutableHeaders(scope=message)
        for name, value in SECURITY_HEADERS.items():
            headers[name] = value
        # TLS ends at the hosting proxy, which reports it here.
        if request_headers.get("x-forwarded-proto", scope["scheme"]) == "https":
            headers["Strict-Transport-Security"] = HSTS
        path = scope["path"]
        if path.startswith("/api/"):
            headers["Cache-Control"] = "no-store"
        elif (path.startswith(STATIC_URL) and message["status"] < 400
                and scope["query_string"].startswith(b"v=")):
            headers["Cache-Control"] = CACHE_FOREVER
        else:
            headers.setdefault("Cache-Control", "no-cache")


def render_page(name: str) -> str:
    """Load an HTML page with content-hashed asset URLs.

    The hash lets browsers cache assets indefinitely and still pick up
    every new deployment at once.

    Args:
        name (str): HTML filename beside this module.

    Returns:
        str: The page.
    """
    def versioned(match: re.Match) -> str:
        digest = hashlib.sha256((STATIC_ROOT / match[2]).read_bytes()).hexdigest()
        return f"{match[1]}?v={digest[:12]}"

    return _ASSET.sub(versioned, (WEB_ROOT / name).read_text(encoding="utf-8"))


def create_hardened_app(
    title: str, allowed_hosts: Optional[Sequence[str]] = None,
) -> FastAPI:
    """Build a FastAPI app with the shared protections and assets.

    Args:
        title (str): Application title.
        allowed_hosts (Optional[Sequence[str]]): Host header values to
            accept; None accepts any. Set it when listening on loopback,
            where an unexpected Host means DNS rebinding.

    Returns:
        FastAPI: The app, ready for routes.
    """
    # The interactive docs load third-party scripts and publish the API.
    app = FastAPI(title=title, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(GZipMiddleware, minimum_size=GZIP_MIN_BYTES)
    app.add_middleware(HardeningMiddleware, allowed_hosts=allowed_hosts)
    app.mount(STATIC_URL, StaticFiles(directory=STATIC_ROOT), name="static")
    not_found_page = render_page("404.html")

    @app.exception_handler(HTTPException)
    async def on_http_error(request: Request, exc: HTTPException):
        wants_page = "text/html" in request.headers.get("accept", "")
        if (exc.status_code == 404 and wants_page
                and not request.url.path.startswith("/api/")):
            return HTMLResponse(not_found_page, status_code=404)
        return await http_exception_handler(request, exc)

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/robots.txt", response_class=PlainTextResponse)
    def robots() -> str:
        return ROBOTS_TXT

    return app


def loopback_only(host: str) -> Optional[Sequence[str]]:
    """Hosts to accept for a bind address.

    Args:
        host (str): The address the server binds.

    Returns:
        Optional[Sequence[str]]: The loopback names for a loopback bind,
            else None: the public name is not known in advance.
    """
    return LOOPBACK_HOSTS if host in LOOPBACK_HOSTS else None
