"""Owned loopback servers and reproducible evidence for acceptance commands."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
import shlex
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import httpx

from nano_verl.evidence import validate_evidence

ROOT = Path(__file__).resolve().parents[2]


def instant():
    return datetime.now(UTC).isoformat()


def percentile(values, fraction=0.95):
    if not values or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("percentiles require finite nonnegative observations")
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)]


def distribution(values):
    return {
        "count": len(values),
        "p50_s": percentile(values, 0.5),
        "p95_s": percentile(values),
        "max_s": max(values),
        "mean_s": sum(values) / len(values),
    }


def source_revision():
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
    if dirty:
        raise RuntimeError("Commit source changes before recording acceptance evidence")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def environment(
    *, model="No model: synthetic query fixture", data="Synthetic, not training history"
):
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.machine(),
    )
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "dependencies": ", ".join(
            f"{name}=={version(name)}" for name in ["ray", "torch", "fastapi", "uvicorn", "httpx"]
        ),
        "hardware": f"{cpu}; {os.cpu_count()} logical CPUs; local filesystem",
        "model": model,
        "data": data,
    }


def execution(commit, started, *, seed=42, run_id=None, attempt_id=None, limitations, env=None):
    if source_revision() != commit:
        raise RuntimeError("Repository changed during acceptance measurement")
    return {
        "commit": commit,
        "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
        "environment": env or environment(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "exit_code": 0,
        "started_at": started,
        "finished_at": instant(),
        "seed": seed,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "limitations": limitations,
    }


def save_evidence(path, kind, criteria, result, run, *, passed):
    value = {
        "schema_version": 1,
        "evidence_kind": kind,
        "status": "passed" if passed else "failed",
        "criteria": criteria,
        "result": result,
        "execution": {**run, "exit_code": 0 if passed else 1},
    }
    validate_evidence(value)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return value


@contextlib.contextmanager
def console(root, output):
    """The parent holds the socket until the owned child has inherited it."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as listener, (output / "console.log").open("xb") as log:
        listener.bind(("127.0.0.1", 0))
        listener.listen(128)
        address = f"http://127.0.0.1:{listener.getsockname()[1]}"
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0",
            "RAY_USAGE_STATS_ENABLED": "0",
            "OMP_NUM_THREADS": "1",
        }
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "scripts.acceptance.server",
                str(Path(root).resolve()),
                str(listener.fileno()),
            ],
            cwd=ROOT,
            env=env,
            pass_fds=(listener.fileno(),),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 30
            with httpx.Client(trust_env=False, timeout=1) as client:
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError("Owned console exited; see console.log")
                    try:
                        if client.get(address + "/api/csrf").status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.05)
                else:
                    raise TimeoutError("Owned console did not become ready")
            yield address, process.pid
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
