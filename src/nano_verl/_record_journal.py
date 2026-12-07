"""Append-only schema-2 journal; SQLite indexes are derived from these bytes."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any


class RecordStoreError(ValueError):
    """Invalid record operation, incompatible schema, or corrupt journal."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RecordStoreError(message)


def identifier(value: Any, name: str) -> None:
    require(
        isinstance(value, str) and bool(value) and not any(c.isspace() for c in value),
        f"{name} must be a nonempty identifier without whitespace",
    )


def integer(value: Any, name: str, minimum: int = 0) -> None:
    require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")


def canonical(value: Any) -> bytes:
    def keys(item):
        if isinstance(item, dict):
            require(all(isinstance(k, str) for k in item), "JSON object keys must be strings")
            for child in item.values():
                keys(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                keys(child)

    keys(value)
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as error:
        raise RecordStoreError(f"record must contain finite JSON values: {error}") from error


def decode(value: str | bytes):
    def pairs(items):
        result = {}
        for key, item in items:
            require(key not in result, f"duplicate JSON field: {key}")
            result[key] = item
        return result

    def invalid_constant(value):
        raise RecordStoreError(f"invalid JSON constant: {value}")

    try:
        return json.loads(value, object_pairs_hook=pairs, parse_constant=invalid_constant)
    except (ValueError, UnicodeError) as error:
        raise RecordStoreError(f"invalid JSON: {error}") from error


def regular(path: Path) -> None:
    require(not path.is_symlink() and path.is_file(), f"expected a regular file: {path.name}")


def sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def make_directory(path: Path) -> None:
    if path.exists():
        require(not path.is_symlink() and path.is_dir(), f"expected directory: {path}")
        return
    make_directory(path.parent)
    try:
        path.mkdir()
    except FileExistsError:
        require(not path.is_symlink() and path.is_dir(), f"expected directory: {path}")
    sync_directory(path.parent)


class Journal:
    def __init__(self, root: Path, header: dict):
        self.path = root / "record-log"
        require(self.path.is_dir() and not self.path.is_symlink(), "record-log directory missing")
        self.genesis = hashlib.sha256(canonical(header)).hexdigest()

    def paths(self) -> list[Path]:
        paths = sorted(self.path.glob("*.jsonl"))
        for number, path in enumerate(paths, 1):
            require(path.name == f"{number:08d}.jsonl", "invalid or missing journal segment")
            regular(path)
        return paths

    def signature(self) -> str:
        entries = []
        for path in self.paths():
            info = path.stat()
            entries.append(
                [path.name, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
            )
        return hashlib.sha256(canonical(entries)).hexdigest()

    def scan(
        self,
        *,
        through: int | None = None,
        warnings: list | None = None,
        paths: list[Path] | None = None,
    ) -> Iterator[dict]:
        seq, previous = 0, self.genesis
        if through == 0:
            return
        for path in self.paths() if paths is None else paths:
            regular(path)
            with path.open("rb") as stream:
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        if warnings is not None:
                            warnings.append(
                                {"kind": "incomplete_tail", "segment": path.name, "after_seq": seq}
                            )
                        break  # Preserve the tail. Later writes use another segment.
                    try:
                        frame = decode(line)
                        require(
                            isinstance(frame, dict)
                            and set(frame) == {"seq", "previous_hash", "payload", "digest"},
                            "invalid journal frame fields",
                        )
                        integer(frame["seq"], "journal seq", 1)
                        require(
                            frame["seq"] == seq + 1 and frame["previous_hash"] == previous,
                            "corrupt journal sequence or hash chain",
                        )
                        require(isinstance(frame["payload"], dict), "invalid event payload")
                        body = {k: frame[k] for k in ("seq", "previous_hash", "payload")}
                        require(
                            hashlib.sha256(canonical(body)).hexdigest() == frame["digest"],
                            "corrupt journal checksum",
                        )
                    except RecordStoreError as error:
                        raise RecordStoreError(f"{path.name}: {error}") from error
                    seq, previous = frame["seq"], frame["digest"]
                    yield frame
                    if seq == through:
                        return
        require(through is None or seq >= through, "snapshot journal prefix is missing")

    @staticmethod
    def frame(seq: int, previous: str, payload: dict) -> dict:
        body = {"seq": seq, "previous_hash": previous, "payload": payload}
        return {**body, "digest": hashlib.sha256(canonical(body)).hexdigest()}

    def append(self, frame: dict) -> None:
        paths = self.paths()
        path = paths[-1] if paths else self.path / "00000001.jsonl"
        if paths and path.stat().st_size:
            with path.open("rb") as stream:
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b"\n":
                    path = self.path / f"{len(paths) + 1:08d}.jsonl"
        created = not path.exists()
        descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "ab") as stream:
            stream.write(canonical(frame) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        if created:
            sync_directory(self.path)
