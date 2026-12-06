"""Loopback-only experiment console backed by the same CLI as shell users.

This is a trusted, single-user local console, not a multi-tenant service. It does
not import torch or initialize Ray in the web process.
"""

from __future__ import annotations

import json
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import uuid
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask

from nano_verl.storage import atomic_json

_RUN_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,79}$")
_TERMINAL = {"completed", "failed", "stopped", "interrupted", "cancelled"}
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_ALLOWED_CONFIG = {
    "model",
    "world_size",
    "device",
    "steps",
    "prompts_per_step",
    "group_size",
    "max_new_tokens",
    "temperature",
    "learning_rate",
    "clip_ratio",
    "seed",
    "checkpoint_every",
    "timeout_seconds",
    "data_path",
    "logging",
    "max_minutes",
    "balance",
    "ray_address",
    "threads_per_worker",
    "max_prompt_tokens",
    "gradient_clip",
    "update_epochs",
    "swanlab_project",
    "swanlab_mode",
    "reward_rule",
}


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file() or path.is_symlink():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _records(path: Path, limit: int) -> list[dict[str, Any]]:
    if not path.is_file() or path.is_symlink():
        return []
    result: deque[dict[str, Any]] = deque(maxlen=limit)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                record = json.loads(line)
            except ValueError:
                continue  # A writer may still be appending its last record.
            if isinstance(record, dict):
                result.append(record)
    return list(result)


def _validate_config(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise HTTPException(422, "config must be an object")
    if set(value) - _ALLOWED_CONFIG:
        raise HTTPException(422, "Unknown configuration field")
    ranges = {
        "world_size": (1, 8),
        "steps": (1, 1000),
        "prompts_per_step": (1, 64),
        "group_size": (2, 32),
        "max_new_tokens": (1, 1024),
        "checkpoint_every": (1, 1000),
        "seed": (0, 2**31 - 1),
        "threads_per_worker": (1, 4),
        "max_prompt_tokens": (1, 4096),
        "update_epochs": (1, 4),
    }
    for name, (low, high) in ranges.items():
        if name in value:
            item = value[name]
            if isinstance(item, bool) or not isinstance(item, int) or not low <= item <= high:
                raise HTTPException(422, f"{name} must be an integer in [{low}, {high}]")
    for name, low, high in (
        ("temperature", 0.01, 10),
        ("learning_rate", 1e-10, 1),
        ("clip_ratio", 0.001, 1),
        ("timeout_seconds", 5, 3600),
        ("max_minutes", 0.1, 240),
        ("gradient_clip", 0.001, 100),
    ):
        if name in value:
            item = value[name]
            if (
                isinstance(item, bool)
                or not isinstance(item, (int, float))
                or not low <= item <= high
            ):
                raise HTTPException(422, f"{name} must be in [{low}, {high}]")
    if value.get("device", "cpu") not in ("cpu", "cuda"):
        raise HTTPException(422, "device must be cpu or cuda")
    if value.get("logging", "local") not in ("local", "swanlab"):
        raise HTTPException(422, "logging must be local or swanlab")
    if value.get("ray_address") is not None:
        raise HTTPException(422, "The local console cannot connect to a remote Ray cluster")
    if value.get("swanlab_mode", "offline") != "offline":
        raise HTTPException(422, "The local console only permits offline SwanLab logging")
    if "model" in value:
        model = value["model"]
        if not isinstance(model, dict) or set(model) - {
            "kind",
            "path",
            "revision",
            "local_files_only",
            "hidden_size",
            "num_layers",
        }:
            raise HTTPException(422, "Unknown model configuration field")
        if model.get("kind") not in ("tiny", "hf"):
            raise HTTPException(422, "model.kind must be tiny or hf")
        if model.get("path") is not None and not isinstance(model["path"], str):
            raise HTTPException(422, "model.path must be a local path string")
        if model.get("local_files_only", True) is not True:
            raise HTTPException(422, "The local console only loads existing local models")
        for field, bound in (("hidden_size", 256), ("num_layers", 4)):
            if field in model and (type(model[field]) is not int or not 1 <= model[field] <= bound):
                raise HTTPException(422, f"model.{field} must be an integer in [1, {bound}]")
    if value.get("data_path") is not None and not isinstance(value["data_path"], str):
        raise HTTPException(422, "data_path must be a local path string")
    # Import here so displaying saved experiments never starts the ML runtime.
    try:
        from nano_verl.config import TrainConfig

        config = TrainConfig.from_dict(value)
        canonical = config.to_dict()
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(422, str(error)) from error
    if (
        canonical["prompts_per_step"] * canonical["group_size"] * canonical["max_new_tokens"]
        > 262144
    ):
        raise HTTPException(422, "Per-step generation budget exceeds 262144 tokens")
    canonical["model"]["local_files_only"] = True
    return canonical


async def _body(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if len(raw) > 65536:
        raise HTTPException(413, "Configuration request exceeds 64 KiB")
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as error:
        raise HTTPException(422, "Request body must be valid JSON") from error
    if not isinstance(value, dict):
        raise HTTPException(422, "Request body must be an object")
    return value


def create_app(root: Path) -> FastAPI:
    """Create the local console; run with uvicorn bound to 127.0.0.1."""
    root = root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="nano-verl local console", docs_url=None, redoc_url=None)
    token = secrets.token_urlsafe(32)
    launch_lock = threading.Lock()
    processes: dict[str, subprocess.Popen] = {}
    app.state.processes = processes

    @app.middleware("http")
    async def local_browser_boundary(request: Request, call_next):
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
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'self'"
        )
        return response

    def run_path(run_id: str) -> Path:
        if not _RUN_ID.fullmatch(run_id):
            raise HTTPException(404, "Run not found")
        path = root / run_id
        if path.is_symlink() or not path.is_dir() or path.resolve().parent != root:
            raise HTTPException(404, "Run not found")
        return path

    def process_stamp(pid: int) -> str | None:
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[19]
        except (OSError, IndexError):
            return None

    def reconcile(path: Path, attempt: str, exit_code: int | None = None) -> dict[str, Any]:
        record = _read_json(path / "status.json", {})
        launch = _read_json(path / ".launch.json", {})
        if launch.get("attempt") == attempt and record.get("state") not in _TERMINAL:
            record.update(
                state="failed",
                phase="failed",
                updated_at=_now(),
                error=f"Training process exited before saving a terminal state (exit={exit_code}); see console.log",
            )
            atomic_json(path / "status.json", record)
        return record

    def status(path: Path) -> dict[str, Any]:
        record = _read_json(path / "status.json", {})
        if not isinstance(record, dict):
            record = {}
        record["run_id"] = path.name
        launch = _read_json(path / ".launch.json", {})
        process = processes.get(path.name)
        if process is not None and process.poll() is not None:
            record = reconcile(path, launch.get("attempt", ""), process.returncode)
        elif process is None and launch.get("pid") and record.get("state") not in _TERMINAL:
            if (
                process_stamp(launch["pid"]) != launch.get("process_stamp")
                or process_stamp(launch["pid"]) is None
            ):
                record = reconcile(path, launch.get("attempt", ""))
        return {**record, "run_id": path.name}

    def require_idle() -> None:
        import fcntl

        if any(process.poll() is None for process in processes.values()):
            raise HTTPException(409, "Another training process is active in this console")
        with (root / ".active.lock").open("a+") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise HTTPException(
                    409, "Another CLI or console training task is active"
                ) from error
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def spawn(path: Path, arguments: list[str]) -> subprocess.Popen:
        attempt = uuid.uuid4().hex
        record = _read_json(path / "status.json", {})
        record.update(
            state="queued", phase="starting", error=None, updated_at=_now(), attempt=attempt
        )
        atomic_json(path / "status.json", record)
        with (path / "console.log").open("ab") as output:
            try:
                process = subprocess.Popen(
                    [sys.executable, "-m", "nano_verl.cli", *arguments],
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
            except OSError as error:
                record.update(
                    state="failed",
                    phase="failed",
                    error="Could not start the training subprocess",
                    updated_at=_now(),
                )
                atomic_json(path / "status.json", record)
                raise HTTPException(500, "Could not start the training subprocess") from error
        atomic_json(
            path / ".launch.json",
            {"attempt": attempt, "pid": process.pid, "process_stamp": process_stamp(process.pid)},
        )
        processes[path.name] = process

        def supervise():
            code = process.wait()
            reconcile(path, attempt, code)

        if hasattr(process, "wait"):
            threading.Thread(target=supervise, daemon=True, name=f"watch-{path.name}").start()
        return process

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
        return {"config": _validate_config(body.get("config"))}

    @app.get("/api/runs")
    def runs():
        rows = []
        for path in root.iterdir():
            if path.is_dir() and not path.is_symlink() and _RUN_ID.fullmatch(path.name):
                rows.append(status(path))
        return {"runs": sorted(rows, key=lambda row: row.get("created_at", ""), reverse=True)}

    @app.post("/api/runs", status_code=201)
    async def create_run(request: Request):
        body = await _body(request)
        config = _validate_config(body.get("config"))
        with launch_lock:
            require_idle()
            run_id = f"run-{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
            path = root / run_id
            path.mkdir()
            (path / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            initial = {
                "run_id": run_id,
                "state": "queued",
                "step": 0,
                "total_steps": config["steps"],
                "phase": "starting",
                "created_at": _now(),
                "updated_at": _now(),
                "error": None,
            }
            (path / "status.json").write_text(json.dumps(initial), encoding="utf-8")
            process = spawn(
                path,
                [
                    "train",
                    "--config",
                    str(path / "config.json"),
                    "--output",
                    str(root),
                    "--run-id",
                    run_id,
                ],
            )
        return {"run_id": run_id, "pid": process.pid}

    @app.get("/api/runs/{run_id}")
    def run(run_id: str):
        path = run_path(run_id)
        return {"status": status(path), "config": _read_json(path / "config.json", {})}

    @app.get("/api/runs/{run_id}/metrics")
    def metrics(run_id: str, limit: int = 200):
        return {"metrics": _records(run_path(run_id) / "metrics.jsonl", max(1, min(limit, 1000)))}

    @app.get("/api/runs/{run_id}/samples")
    def samples(run_id: str, limit: int = 50):
        return {"samples": _records(run_path(run_id) / "samples.jsonl", max(1, min(limit, 200)))}

    @app.get("/api/runs/{run_id}/checkpoints")
    def checkpoints(run_id: str):
        checkpoint_root = run_path(run_id) / "checkpoints"
        items = []
        if checkpoint_root.is_dir() and not checkpoint_root.is_symlink():
            for directory in sorted(checkpoint_root.iterdir()):
                if (
                    re.fullmatch(r"step_\d{6,}", directory.name)
                    and directory.is_dir()
                    and not directory.is_symlink()
                ):
                    manifest = _read_json(directory / "manifest.json")
                    if isinstance(manifest, dict):
                        items.append({"name": directory.name, "manifest": manifest})
        return {"checkpoints": items}

    @app.post("/api/runs/{run_id}/stop")
    def stop(run_id: str):
        path = run_path(run_id)
        if status(path).get("state") in _TERMINAL:
            raise HTTPException(409, "Run is already terminal")
        marker = path / "stop.request"
        if marker.is_symlink():
            raise HTTPException(409, "Invalid stop marker")
        marker.write_text("Requested from local console\n", encoding="utf-8")
        return {"run_id": run_id, "state": "stop_requested"}

    @app.post("/api/runs/{run_id}/resume")
    async def resume(run_id: str, request: Request):
        path = run_path(run_id)
        body = await _body(request)
        steps = body.get("steps")
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 1000:
            raise HTTPException(422, "steps must be an integer in [1, 1000]")
        with launch_lock:
            require_idle()
            if status(path).get("state") not in _TERMINAL:
                raise HTTPException(409, "Only terminal runs can be resumed")
            if steps <= status(path).get("step", 0):
                raise HTTPException(422, "Target steps must exceed the saved run progress")
            saved_config = _read_json(path / "config.json")
            _validate_config(saved_config)
            if (
                saved_config.get("model", {}).get("kind") == "hf"
                and saved_config["model"].get("local_files_only") is not True
            ):
                raise HTTPException(
                    422,
                    "Resume this experiment from CLI or use an explicitly local-only model configuration",
                )
            checkpoint_root = path / "checkpoints"
            if checkpoint_root.is_symlink() or not any(
                entry.is_dir() and not entry.is_symlink() and (entry / "manifest.json").is_file()
                for entry in checkpoint_root.glob("step_*")
            ):
                raise HTTPException(409, "No completed checkpoint is available")
            process = spawn(path, ["resume", "--run-dir", str(path), "--steps", str(steps)])
        return {"run_id": run_id, "pid": process.pid}

    @app.get("/api/runs/{run_id}/export")
    def export(run_id: str):
        path = run_path(run_id)
        from nano_verl.cli import export_run

        temporary = tempfile.TemporaryDirectory(prefix="nano-verl-export-")
        archive_path = Path(temporary.name) / f"{run_id}.zip"
        try:
            export_run(path, archive_path)
        except Exception:
            temporary.cleanup()
            raise
        return FileResponse(
            archive_path,
            media_type="application/zip",
            filename=f"{run_id}.zip",
            background=BackgroundTask(temporary.cleanup),
        )

    return app
