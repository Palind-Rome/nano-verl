#!/usr/bin/env python3
"""Verify the built wheel and sdist in separate, locked CPU environments."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import shlex
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    "/": "index.html",
    "/assets/app.js": "app.js",
    "/assets/style.css": "style.css",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def artifact(directory, pattern):
    matches = list(directory.glob(pattern))
    require(len(matches) == 1, f"Expected one {pattern} in {directory}")
    return matches[0]


def check_manifest(directory):
    packages = {"wheel": artifact(directory, "*.whl"), "sdist": artifact(directory, "*.tar.gz")}
    manifest_file = directory / "build-manifest.json"
    manifest = json.loads(manifest_file.read_text())
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(
        manifest["schema_version"] == 1
        and manifest["source_commit"] == head
        and manifest["source_dirty"] is False,
        f"Verify a clean build from this checkout ({head})",
    )
    inputs = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", "pyproject.toml", "uv.lock"],
        cwd=ROOT,
        check=False,
    )
    require(inputs.returncode == 0, "The dependency files differ from the build's source commit")
    digests = {path.name: sha256(path) for path in packages.values()}
    require(manifest["artifacts"] == digests, "Package digest differs from build-manifest.json")
    digests[manifest_file.name] = sha256(manifest_file)
    sums = {
        name: digest
        for digest, name in (
            line.split(maxsplit=1) for line in (directory / "SHA256SUMS").read_text().splitlines()
        )
    }
    require(sums == digests, "SHA256SUMS differs from the package and manifest bytes")
    return head, packages, digests


def get_local(port, path):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def check_console(entrypoint, package_dir, cwd, env):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]

    log_path = cwd / "console.log"
    with log_path.open("w", encoding="utf-8") as log:
        server = subprocess.Popen(
            [str(entrypoint), "serve", "--root", str(cwd / "console-runs"), "--port", str(port)],
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    status, body = get_local(port, "/api/runs")
                except OSError:
                    time.sleep(0.1)
                    continue
                require(
                    status == 200 and json.loads(body) == {"runs": []},
                    "Unexpected console response",
                )
                break
            else:
                raise RuntimeError(f"Installed console did not start. See {log_path}")

            observed = {}
            for path, filename in ASSETS.items():
                status, body = get_local(port, path)
                require(
                    status == 200 and body == (package_dir / "static" / filename).read_bytes(),
                    f"HTTP response for {path} differs from the installed static asset",
                )
                observed[path] = hashlib.sha256(body).hexdigest()
            return observed
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=5)


def verify_install(kind, package, output):
    output.mkdir()
    environment = output / "venv"
    installed_python = environment / "bin" / "python"
    entrypoint = environment / "bin" / "nano-verl"
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    env.update(
        UV_PROJECT_ENVIRONMENT=str(environment),
        UV_NO_PROGRESS="1",
        PYTHONPATH="",
        PYTHONNOUSERSITE="1",
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    sync = [
        "uv",
        "sync",
        "--locked",
        "--extra",
        "cpu",
        "--no-dev",
        "--no-install-project",
        "--python",
        sys.executable,
    ]
    install = ["uv", "pip", "install", "--python", str(installed_python), "--no-deps"]
    if kind == "sdist":
        sync.extend(["--group", "build"])
        install.append("--no-build-isolation")
    subprocess.run(sync, cwd=ROOT, env=env, check=True)
    subprocess.run([*install, str(package)], cwd=output, env=env, check=True)
    subprocess.run(
        ["uv", "pip", "check", "--python", str(installed_python)], cwd=output, env=env, check=True
    )
    identity = json.loads(
        subprocess.check_output(
            [
                str(installed_python),
                "-c",
                "import json, platform, nano_verl; from importlib.metadata import version; "
                "print(json.dumps(dict(package=nano_verl.__file__, "
                "python=platform.python_version(), version=version('nano-verl-course'), "
                "torch=version('torch'), ray=version('ray'))))",
            ],
            cwd=output,
            env=env,
            text=True,
        )
    )
    loaded = Path(identity.pop("package")).resolve()
    require(
        loaded.is_relative_to(environment.resolve()),
        f"Package resolved outside the new env: {loaded}",
    )
    help_text = subprocess.check_output([str(entrypoint), "--help"], cwd=output, env=env, text=True)
    require(
        "validate" in help_text and "serve" in help_text,
        "Installed CLI did not print expected commands",
    )
    (output / "cli-help.txt").write_text(help_text, encoding="utf-8")
    assets = check_console(entrypoint, loaded.parent, output, env)
    demo = output / "demo"
    with (output / "demo.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            [str(installed_python), str(ROOT / "scripts" / "demo_cpu.py"), "--output", str(demo)],
            cwd=output,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return {
        "artifact": package.name,
        "installed_module": str(loaded.relative_to(environment)),
        "dependencies": identity,
        "dependency_check": "passed",
        "cli_help": "passed",
        "http_assets_sha256": assets,
        "demo": json.loads((demo / "demo-summary.json").read_text()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    parser.add_argument("--output", type=Path, required=True, help="empty or new local directory")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    require(not any(output.iterdir()), f"Choose an empty verification directory: {output}")
    source, packages, digests = check_manifest(args.dist.resolve())
    started = datetime.now(UTC)
    results = {
        kind: verify_install(kind, package, output / kind) for kind, package in packages.items()
    }
    report = {
        "schema_version": 1,
        "status": "passed",
        "scope": "local wheel and sdist installation plus Tiny CPU demonstration",
        "source_commit": source,
        "uv_lock_sha256": sha256(ROOT / "uv.lock"),
        "sha256sums": digests,
        "platform": platform.platform(),
        "uv": subprocess.check_output(["uv", "--version"], text=True).strip(),
        "command": shlex.join(sys.argv),
        "exit_code": 0,
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "installations": results,
    }
    destination = output / "verification.json"
    destination.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wheel and sdist passed CLI, HTTP assets and Tiny CPU checks: {destination}")


if __name__ == "__main__":
    main()
