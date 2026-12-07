"""Loopback console adapter; CLI and HTTP share the same Application service."""

from __future__ import annotations

import json
import secrets
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from nano_verl.application import Application
from nano_verl.checkpoint_store import CheckpointStore
from nano_verl.config import TrainConfig
from nano_verl.query import export_run

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _validate_config(value):
    config = TrainConfig.from_dict(value)
    if config.ray_address is not None:
        raise ValueError("Web only starts a private local Ray runtime")
    if config.swanlab_mode != "offline":
        raise ValueError("Web permits only offline logging")
    return config


async def _body(request):
    raw = bytearray()
    async for chunk in request.stream():
        raw.extend(chunk)
        if len(raw) > 65536:
            raise HTTPException(413, "Request exceeds 64 KiB")
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeError) as error:
        raise HTTPException(422, "Request body must be valid JSON") from error
    if not isinstance(value, dict):
        raise HTTPException(422, "Request body must be an object")
    return value


def create_app(root: Path):
    service = Application(root)
    app = FastAPI(title="nano-verl local console", docs_url=None, redoc_url=None)
    app.state.service = service
    token = secrets.token_urlsafe(32)

    @app.middleware("http")
    async def boundary(request: Request, call_next):
        if request.url.hostname not in _LOCAL_HOSTS:
            return JSONResponse({"detail": "Only loopback hosts are accepted"}, status_code=403)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            expected = f"{request.url.scheme}://{request.url.netloc}"
            if (
                request.headers.get("x-nano-verl-token") != token
                or (origin is not None and origin != expected)
                or request.headers.get("sec-fetch-site") == "cross-site"
            ):
                return JSONResponse(
                    {"detail": "Same-origin console token required"}, status_code=403
                )
        response = await call_next(request)
        response.headers.update(
            {
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
            }
        )
        return response

    @app.exception_handler(ValueError)
    async def invalid(request, error):
        return JSONResponse({"detail": str(error)}, status_code=422)

    @app.exception_handler(FileNotFoundError)
    async def missing(request, error):
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.exception_handler(RuntimeError)
    async def conflict(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/")
    def index():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/assets/{name}")
    def asset(name: str):
        if name not in {"app.js", "style.css"}:
            raise HTTPException(404, "Asset not found")
        return FileResponse(Path(__file__).parent / "static" / name)

    @app.get("/api/csrf")
    def csrf():
        return {"token": token}

    @app.post("/api/validate")
    async def validate(request: Request):
        body = await _body(request)
        return await run_in_threadpool(service.validate, _validate_config(body.get("config")))

    @app.get("/api/runs")
    def runs():
        return {"runs": service.list_runs()}

    @app.get("/api/command-state")
    def command_state():
        return {"blocker": service.command_blocker()}

    @app.post("/api/runs", status_code=201)
    async def start(request: Request):
        body = await _body(request)
        config = _validate_config(body.get("config"))
        return await run_in_threadpool(service.start, config, provenance=body.get("provenance"))

    @app.get("/api/runs/{run_id}")
    def run(run_id: str):
        path = service.path(run_id)
        return {
            "status": service.status(run_id),
            "config": json.loads((path / "config.json").read_text()),
        }

    @app.get("/api/runs/{run_id}/{kind}")
    def query(
        run_id: str,
        kind: str,
        attempt: str = "current",
        step_num: int | None = None,
        group_id: str | None = None,
        sample_id: str | None = None,
        request_id: str | None = None,
        limit: int = 100,
        cursor: str | None = None,
        snapshot_id: str | None = None,
        include_uncommitted: bool = False,
    ):
        path = service.path(run_id)
        if kind == "checkpoints":
            return {"checkpoints": CheckpointStore(path).catalog()}
        if kind == "export":
            temporary = tempfile.TemporaryDirectory(prefix="nano-verl-export-")
            target = Path(temporary.name) / (run_id + ".zip")
            try:
                export_run(path, target, snapshot_id=snapshot_id)
            except Exception:
                temporary.cleanup()
                raise
            return FileResponse(
                target,
                media_type="application/zip",
                filename=run_id + ".zip",
                background=BackgroundTask(temporary.cleanup),
            )
        if kind not in {"samples", "metrics", "events", "attempts"}:
            raise HTTPException(404, "Query not found")
        result = service.query(
            run_id,
            kind,
            attempt=attempt,
            step_num=step_num,
            group_id=group_id,
            sample_id=sample_id,
            request_id=request_id,
            limit=limit,
            cursor=cursor,
            snapshot_id=snapshot_id,
            include_uncommitted=include_uncommitted,
        )
        return {**result, kind: result["records"]}

    @app.post("/api/runs/{run_id}/stop")
    async def stop(run_id: str, request: Request):
        body = await _body(request)
        return await run_in_threadpool(service.stop, run_id, attempt_id=body.get("attempt_id"))

    @app.post("/api/runs/{run_id}/preflight")
    async def preflight(run_id: str, request: Request):
        body = await _body(request)
        saved = json.loads((service.path(run_id) / "config.json").read_text())
        _validate_config(saved)
        return await run_in_threadpool(
            service.preflight_resume,
            run_id,
            steps=body.get("steps"),
            checkpoint_id=body.get("checkpoint_id"),
            max_minutes=body.get("max_minutes"),
        )

    @app.post("/api/runs/{run_id}/resume")
    async def resume(run_id: str, request: Request):
        body = await _body(request)
        saved = json.loads((service.path(run_id) / "config.json").read_text())
        _validate_config(saved)
        return await run_in_threadpool(
            service.resume,
            run_id,
            steps=body.get("steps"),
            checkpoint_id=body.get("checkpoint_id"),
            max_minutes=body.get("max_minutes"),
            confirmed=body.get("confirmed"),
            confirmation_token=body.get("confirmation_token"),
        )

    @app.post("/api/runs/{run_id}/derive")
    async def derive(run_id: str, request: Request):
        body = await _body(request)
        return await run_in_threadpool(
            service.derive, run_id, body.get("changes"), description=body.get("description")
        )

    return app
