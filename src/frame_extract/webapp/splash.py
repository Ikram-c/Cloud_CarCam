"""Splash launcher: pick Local or Cloud with a toggle, then run.

A small standalone FastAPI app served before the main control panel:

- **Local** — starts the existing five-screen web control panel
  (``server.create_app``) in a background uvicorn thread on the
  ``ui.host``/``ui.port`` from config.yaml, and hands the browser off
  to it.
- **Cloud** — submits this repo as a Vertex AI Custom Job via
  :mod:`frame_extract.vertex_submit` (ADC credentials), using the same
  stage-tarball-and-run pattern GCP_Cloud_Send uses for the cctv model.

Run: ``frame-extract-splash`` (default http://127.0.0.1:8320). It submits
jobs with your own Google credentials, so keep it on loopback.
"""

import logging
import threading
import time
from pathlib import Path
from typing import Annotated, Literal, Optional, Sequence

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, BeforeValidator, ConfigDict, StringConstraints

from ..config import Settings
from .hardening import LOOPBACK_HOSTS, create_hardened_app, loopback_only, render_page

logger = logging.getLogger(__name__)

DEFAULT_SPLASH_PORT = 8320
PANEL_START_TIMEOUT_S = 10.0
PANEL_POLL_S = 0.05

MACHINE_TYPES = (
    "n1-standard-4", "n1-standard-8", "n1-standard-16",
    "n2-standard-4", "n2-standard-8",
    "e2-standard-4", "e2-standard-8",
)


MAX_FIELD_CHARS = 1024


def _matching(pattern: str, max_length: int = MAX_FIELD_CHARS):
    """A trimmed string that must match a pattern in full."""
    return Annotated[str, StringConstraints(
        strip_whitespace=True, max_length=max_length, pattern=rf"^(?:{pattern})$",
    )]


def _blank_to_none(value: object) -> object:
    """Treat an empty optional form field as not supplied."""
    return None if isinstance(value, str) and not value.strip() else value


_BUCKET = r"[a-z0-9][a-z0-9._-]+[a-z0-9]"
_OptionalGsUri = Annotated[
    Optional[_matching(rf"gs://{_BUCKET}(?:/[^\x00-\x1f\x7f]*)?")],
    BeforeValidator(_blank_to_none),
]


class CloudSubmitRequest(BaseModel):
    """Cloud form payload from the browser.

    Fields are held to the characters Google accepts, so a typo is
    reported here instead of after the source has been staged.
    """

    model_config = ConfigDict(extra="forbid")

    project: _matching(r"(?:[a-z0-9.-]+:)?[a-z][a-z0-9-]{4,28}[a-z0-9]")
    region: _matching(r"[a-z]+-[a-z]+[0-9]+") = "us-central1"
    staging_bucket: _matching(rf"(?:gs://)?{_BUCKET}/?")
    image_uri: _matching(r"[a-z0-9][A-Za-z0-9_./:@-]*")
    machine_type: Literal[MACHINE_TYPES] = "n1-standard-4"
    job_name: _matching(r"[A-Za-z0-9][A-Za-z0-9._-]*", 128) = "dashcam-poc"
    videos_uri: _OptionalGsUri = None
    gpx_uri: _OptionalGsUri = None


class _CloudState:
    """Latest cloud submission outcome, guarded by one lock."""

    def __init__(self):
        self._lock = threading.Lock()
        self._state = "idle"        # idle | submitting | submitted | failed
        self._detail: dict = {}
        self._error: Optional[str] = None

    def try_start(self) -> bool:
        with self._lock:
            if self._state == "submitting":
                return False
            self._state = "submitting"
            self._detail = {}
            self._error = None
            return True

    def finish(self, detail: dict):
        with self._lock:
            self._state = "submitted"
            self._detail = dict(detail)

    def fail(self, message: str):
        with self._lock:
            self._state = "failed"
            self._error = message

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "state": self._state,
                "detail": dict(self._detail),
                "error": self._error,
            }


class _LocalPanel:
    """Owns the background uvicorn thread for the main control panel."""

    def __init__(self, config_path: Path):
        self._lock = threading.Lock()
        self._config_path = config_path
        self._thread: Optional[threading.Thread] = None
        self._url: Optional[str] = None

    def start(self) -> str:
        """Start (or return the already-running) local panel.

        Returns:
            str: The panel URL to redirect the browser to.

        Raises:
            RuntimeError: If the panel does not come up, usually because
                its port is taken.
        """
        import uvicorn

        from .server import create_app

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self._url
            host, port = "127.0.0.1", 8321
            try:
                ui = Settings.load(self._config_path).ui
                host, port = ui.host, ui.port
            except (FileNotFoundError, KeyError, ValueError) as e:
                logger.warning("ui config unreadable (%s); using %s:%d",
                               e, host, port)
            server = uvicorn.Server(uvicorn.Config(
                create_app(self._config_path, allowed_hosts=loopback_only(host)),
                host=host, port=port, log_level="info", server_header=False,
            ))
            self._thread = threading.Thread(target=server.run, daemon=True)
            self._thread.start()
            deadline = time.monotonic() + PANEL_START_TIMEOUT_S
            while not server.started:
                if not self._thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError(
                        f"the control panel could not start on {host}:{port}. "
                        f"If it is already running, open http://{host}:{port}/. "
                        "Otherwise free that port or change ui.port in the config."
                    )
                time.sleep(PANEL_POLL_S)
            self._url = f"http://{host}:{port}/"
            return self._url


def _submit_worker(req: CloudSubmitRequest, state: _CloudState):
    """Background thread: run the Vertex submission."""
    from ..vertex_submit import CloudJobRequest, submit

    try:
        detail = submit(CloudJobRequest(
            project=req.project,
            region=req.region,
            staging_bucket=req.staging_bucket.removeprefix("gs://").rstrip("/"),
            image_uri=req.image_uri,
            machine_type=req.machine_type,
            job_name=req.job_name,
            videos_uri=req.videos_uri,
            gpx_uri=req.gpx_uri,
        ))
        state.finish(detail)
    except Exception as e:  # noqa: BLE001 - thread boundary
        logger.exception("Cloud submission failed")
        state.fail(str(e))


def create_app(
    config_path: Path, allowed_hosts: Optional[Sequence[str]] = None,
) -> FastAPI:
    """Build the splash app.

    Args:
        config_path (Path): Path to config.yaml (forwarded to the local
            panel when Local mode is chosen).
        allowed_hosts (Optional[Sequence[str]]): Host header values to
            accept; None accepts any.

    Returns:
        FastAPI: The configured application.
    """
    app = create_hardened_app("Cloud Optimised DashCam — Launcher", allowed_hosts)
    page = render_page("splash.html")
    cloud = _CloudState()
    panel = _LocalPanel(config_path)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return page

    @app.get("/api/options")
    def options() -> dict:
        return {"machine_types": MACHINE_TYPES}

    @app.post("/api/local/start")
    def local_start() -> dict:
        try:
            return {"url": panel.start()}
        except Exception as e:  # noqa: BLE001 - surface to browser
            logger.exception("Local panel failed to start")
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/cloud/submit")
    def cloud_submit(req: CloudSubmitRequest) -> dict:
        if not cloud.try_start():
            raise HTTPException(status_code=409,
                                detail="a submission is already in flight")
        threading.Thread(
            target=_submit_worker, args=(req, cloud), daemon=True,
        ).start()
        return {"submitting": True}

    @app.get("/api/cloud/status")
    def cloud_status() -> dict:
        return cloud.snapshot()

    return app


def main():
    """Entry point: serve the splash screen."""
    import argparse

    import uvicorn

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Local/Cloud launcher splash screen")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_SPLASH_PORT)
    args = parser.parse_args()
    if args.host not in LOOPBACK_HOSTS:
        logger.warning(
            "Listening on %s: anyone who can reach this port can submit jobs "
            "with your Google credentials", args.host,
        )
    uvicorn.run(
        create_app(args.config, loopback_only(args.host)),
        host=args.host, port=args.port, server_header=False,
    )


if __name__ == "__main__":
    main()
