"""HTTP hardening shared by the control panel and the launcher.

One ASGI middleware covers what both apps need on every request: a check
of the Host header, a size cap on request bodies, rejection of
state-changing requests that another site made the browser send, and
security headers on the response. Both apps listen without a login, so
the Host and cross-site checks are what stop any web page the user visits
from driving the panel on their own machine. A public deployment adds
per-visitor rate limits and one structured log line per request.
"""

import hashlib
import ipaddress
import json
import logging
import re
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.middleware.gzip import GZipMiddleware

access_logger = logging.getLogger("frame_extract.access")

WEB_ROOT = Path(__file__).parent
STATIC_ROOT = WEB_ROOT / "static"
STATIC_URL = "/static"

MAX_BODY_BYTES = 64 * 1024
GZIP_MIN_BYTES = 1024
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
SAFE_METHODS = ("GET", "HEAD", "OPTIONS")
SAME_SITE_FETCHES = ("same-origin", "none")
RATE_WINDOW_S = 60
IPV6_SITE_PREFIX = 64    # one visitor normally holds a whole /64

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
_TRACE_ID = re.compile(r"[0-9a-f]{32}(?=/|$)")


class JsonLogFormatter(logging.Formatter):
    """One JSON object per line, in the shape Cloud Logging understands."""

    def format(self, record: logging.LogRecord) -> str:
        """Render a record, with its traceback inside the message."""
        message = record.getMessage()
        if record.exc_info:
            message = f"{message}\n{self.formatException(record.exc_info)}"
        return json.dumps({
            "severity": record.levelname,
            "time": datetime.fromtimestamp(
                record.created, timezone.utc).isoformat(),
            "logger": record.name,
            "message": message,
            **getattr(record, "fields", {}),
        }, default=str)


class RateLimiter:
    """Counts requests per client in fixed windows.

    Counts are dropped when the window ends, which also bounds memory.
    """

    def __init__(self, limit: int, clock: Callable[[], float] = time.monotonic):
        """Set the allowance.

        Args:
            limit (int): Requests allowed per client per window.
            clock (Callable[[], float]): Seconds source.
        """
        self._limit = limit
        self._clock = clock
        self._window = 0
        self._counts: Counter = Counter()

    def retry_after(self, client: str) -> int:
        """Count one request.

        Args:
            client (str): Who is asking.

        Returns:
            int: Zero when allowed, else seconds until the window ends.
        """
        window, elapsed = divmod(self._clock(), RATE_WINDOW_S)
        if window != self._window:
            self._window = window
            self._counts.clear()
        self._counts[client] += 1
        if self._counts[client] <= self._limit:
            return 0
        return int(RATE_WINDOW_S - elapsed) + 1


def _client_address(scope, headers: Headers) -> str:
    """Identify the visitor behind the hosting proxy.

    Only the last ``X-Forwarded-For`` entry is used: the proxy adds it.
    Anything before it is whatever the visitor chose to send.

    Args:
        scope: The ASGI scope.
        headers (Headers): The request headers.

    Returns:
        str: An IPv4 address, an IPv6 /64, or "unknown".
    """
    forwarded = ",".join(headers.getlist("x-forwarded-for"))
    peer = scope["client"][0] if scope.get("client") else ""
    try:
        address = ipaddress.ip_address(forwarded.split(",")[-1].strip() or peer)
    except ValueError:
        return "unknown"
    if address.version == 4:
        return str(address)
    return str(ipaddress.ip_network((address, IPV6_SITE_PREFIX), strict=False))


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

    def __init__(
        self, app, allowed_hosts: Optional[Sequence[str]] = None,
        rate_limits: Optional[Mapping[str, int]] = None,
    ):
        """Wrap an ASGI app.

        Args:
            app: The downstream ASGI application.
            allowed_hosts (Optional[Sequence[str]]): Hostnames to
                accept; None accepts any.
            rate_limits (Optional[Mapping[str, int]]): Path prefix to
                requests per minute per visitor. Setting it marks a
                public deployment, which also logs every request.
        """
        self.app = app
        self.allowed_hosts = allowed_hosts
        self.public = rate_limits is not None
        self.limiters = {
            prefix: RateLimiter(limit)
            for prefix, limit in (rate_limits or {}).items()
        }

    async def __call__(self, scope, receive, send):
        """Serve one request, and log it on a public deployment."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if not self.public:
            await self._serve(scope, receive, send)
            return
        started = time.perf_counter()
        status = 500    # what the server sends if the app raises

        async def send_noting_status(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self._serve(scope, receive, send_noting_status)
        finally:
            headers = Headers(scope=scope)
            trace = _TRACE_ID.match(headers.get("x-cloud-trace-context", ""))
            access_logger.info("%s %s %d", scope["method"], scope["path"], status, extra={
                "fields": {
                    "request_id": trace[0] if trace else uuid.uuid4().hex,
                    "client": _client_address(scope, headers),
                    "route": scope["path"],
                    "status": status,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            })

    async def _serve(self, scope, receive, send):
        """Check one request, then add headers to its response."""
        headers = Headers(scope=scope)

        async def send_hardened(message):
            if message["type"] == "http.response.start":
                self._add_headers(scope, headers, message)
            await send(message)

        async def refuse(status: int, detail: str, extra: Optional[dict] = None):
            response = PlainTextResponse(
                json.dumps({"detail": detail}), status_code=status,
                media_type="application/json", headers=extra,
            )
            await response(scope, receive, send_hardened)

        for prefix, limiter in self.limiters.items():
            if not scope["path"].startswith(prefix):
                continue
            wait = limiter.retry_after(_client_address(scope, headers))
            if wait:
                await refuse(
                    429, f"too many requests; try again in {wait} s",
                    {"Retry-After": str(wait)},
                )
                return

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
    title: str, page: str, allowed_hosts: Optional[Sequence[str]] = None,
    rate_limits: Optional[Mapping[str, int]] = None,
) -> FastAPI:
    """Build a FastAPI app with the shared protections and assets.

    Args:
        title (str): Application title.
        page (str): HTML filename to serve at ``/``.
        allowed_hosts (Optional[Sequence[str]]): Host header values to
            accept; None accepts any. Set it when listening on loopback,
            where an unexpected Host means DNS rebinding.
        rate_limits (Optional[Mapping[str, int]]): Path prefix to
            requests per minute per visitor, for a public deployment.

    Returns:
        FastAPI: The app, ready for routes.
    """
    # The interactive docs load third-party scripts and publish the API.
    app = FastAPI(title=title, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(GZipMiddleware, minimum_size=GZIP_MIN_BYTES)
    app.add_middleware(
        HardeningMiddleware, allowed_hosts=allowed_hosts, rate_limits=rate_limits,
    )
    app.mount(STATIC_URL, StaticFiles(directory=STATIC_ROOT), name="static")
    start_page = render_page(page)
    not_found_page = render_page("404.html")

    @app.exception_handler(HTTPException)
    async def on_http_error(request: Request, exc: HTTPException):
        wants_page = "text/html" in request.headers.get("accept", "")
        if (exc.status_code == 404 and wants_page
                and not request.url.path.startswith("/api/")):
            return HTMLResponse(not_found_page, status_code=404)
        return await http_exception_handler(request, exc)

    @app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def index() -> str:
        return start_page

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
