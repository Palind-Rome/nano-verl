"""Atomic run records and committed multi-rank checkpoints."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RUN_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,79}$")


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class RunStore:
    def __init__(self, run_dir: str | Path):
        self.path = Path(run_dir).expanduser().resolve()
        if not RUN_ID.fullmatch(self.path.name):
            raise ValueError("run id must contain only lowercase letters, digits, and hyphens")
        self.path.mkdir(parents=True, exist_ok=True)
        self.run_id = self.path.name

    def read_status(self) -> dict[str, Any]:
        path = self.path / "status.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def status(self, **updates: Any) -> dict[str, Any]:
        previous = self.read_status()
        now = datetime.now(UTC).isoformat()
        value = {
            "run_id": self.run_id,
            "created_at": previous.get("created_at", now),
            **previous,
            **updates,
            "updated_at": now,
        }
        atomic_json(self.path / "status.json", value)
        return value

    def append(self, name: str, records: list[dict[str, Any]]) -> None:
        if name not in {"metrics", "samples", "events"}:
            raise ValueError("unknown run record")
        with (self.path / f"{name}.jsonl").open("a", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def event(self, event: str, **fields: Any) -> None:
        self.append("events", [{"event": event, "time": time.time(), **fields}])

    @contextlib.contextmanager
    def lock(self):
        """One active experiment per runs root, including CLI and web launches."""
        import fcntl

        lock_path = self.path.parent / ".active.lock"
        with lock_path.open("a+") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(
                    "another training task is active in this runs directory"
                ) from error
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def trim_after(self, step: int) -> None:
        """Discard rolled-back samples/metrics, preserving append-only failure events."""
        for name in ("metrics", "samples"):
            source = self.path / f"{name}.jsonl"
            if not source.exists():
                continue
            temporary = source.with_suffix(".tmp")
            with source.open(encoding="utf-8") as inp, temporary.open("w", encoding="utf-8") as out:
                for line in inp:
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if item.get("step", 0) <= step:
                        out.write(json.dumps(item, ensure_ascii=False) + "\n")
                out.flush()
                os.fsync(out.fileno())
            os.replace(temporary, source)

    def save_checkpoint(self, group: Any, step: int, metadata: dict[str, Any]) -> Path:
        directory = self.path / "checkpoints"
        directory.mkdir(exist_ok=True)
        final = directory / f"step_{step:06d}"
        staging = directory / f".step_{step:06d}.{os.getpid()}.pending"
        if final.exists():
            existing = self.load_checkpoint(final)
            if (
                existing["step"] != step
                or existing["world_size"] != group.world_size
                or any(existing.get(k) != v for k, v in metadata.items())
            ):
                raise ValueError("checkpoint collision")
            atomic_json(directory / "latest.json", {"directory": final.name})
            return final
        staging.mkdir()
        try:
            # Workers write their own complete state; controller never materializes all models.
            names = group.save(str(staging), step)
            expected = [f"rank_{i}.pt" for i in range(group.world_size)]
            if sorted(names) != sorted(expected):
                raise RuntimeError("checkpoint does not contain every rank")
            hashes = {name: file_hash(staging / name) for name in expected}
            manifest = {
                "schema": 1,
                "step": step,
                "world_size": group.world_size,
                **metadata,
                "files": hashes,
            }
            atomic_json(staging / "manifest.json", manifest)
            os.replace(staging, final)
            atomic_json(directory / "latest.json", {"directory": final.name})
            return final
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def load_checkpoint(self, directory: Path | None = None) -> dict[str, Any]:
        base = (self.path / "checkpoints").resolve()
        if directory is None:
            pointer = json.loads((base / "latest.json").read_text())
            name = pointer.get("directory", "")
            if not re.fullmatch(r"step_\d{6,}", name):
                raise ValueError("invalid checkpoint pointer")
            directory = base / name
        directory = directory.resolve()
        if directory.parent != base:
            raise ValueError("checkpoint must belong to this run")
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest.get("schema") != 1:
            raise ValueError("unsupported checkpoint schema")
        world = manifest.get("world_size")
        if type(world) is not int or not 1 <= world <= 64:
            raise ValueError("invalid checkpoint world size")
        expected = {f"rank_{i}.pt" for i in range(world)}
        if set(manifest.get("files", {})) != expected:
            raise ValueError("incomplete checkpoint rank list")
        for name, digest in manifest["files"].items():
            file = directory / name
            if file.is_symlink() or not file.is_file() or file_hash(file) != digest:
                raise ValueError(f"checkpoint integrity failure: {name}")
        return {**manifest, "directory": str(directory)}
