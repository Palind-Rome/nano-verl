"""Complete rank-state publication and strict, repeatable recovery preflight."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
import re
import shutil
import time
import uuid
from pathlib import Path

from nano_verl._record_journal import canonical, decode, make_directory, sync_directory
from nano_verl.record_store import RecordStore
from nano_verl.storage import atomic_json, file_hash


class CheckpointError(ValueError):
    pass


HASH_FIELDS = ("config_hash", "code_hash", "data_hash", "model_hash", "tokenizer_hash")
COMPONENTS = ("model", "optimizer", "rng")


def require(condition, message):
    if not condition:
        raise CheckpointError(message)


def checkpoint_id(value):
    require(
        isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value),
        "invalid checkpoint_id",
    )


def metadata_check(value):
    require(isinstance(value, dict), "checkpoint metadata must be an object")
    for name in HASH_FIELDS:
        require(
            isinstance(value.get(name), str) and re.fullmatch(r"[a-f0-9]{64}", value[name]),
            f"metadata.{name} must be a SHA256 digest",
        )
    require(
        type(value.get("data_cursor")) is int and value["data_cursor"] >= 0,
        "metadata.data_cursor must be a nonnegative integer",
    )
    canonical(value)


def expected_files(world):
    return {"cursor.json"} | {
        f"rank_{rank:04d}/{name}"
        for rank in range(world)
        for name in ("model.pt", "optimizer.pt", "rng.pt", "state.json")
    }


class CheckpointStore:
    def __init__(self, run_dir):
        records = RecordStore(run_dir)
        self.run_id = records.run_id
        self.root = records.path / "checkpoints"
        require(not self.root.is_symlink(), "checkpoint root cannot be a symlink")
        make_directory(self.root)

    @contextlib.contextmanager
    def _lock(self):
        descriptor = os.open(
            self.root / ".publish.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
        )
        with os.fdopen(descriptor, "r+b") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def _directory(self, name):
        checkpoint_id(name)
        directory = self.root / name
        require(
            not directory.is_symlink() and directory.resolve().parent == self.root.resolve(),
            "checkpoint directory must belong to this Run",
        )
        return directory

    def _header(self, name):
        directory = self._directory(name)
        path = directory / "manifest.json"
        require(path.is_file() and not path.is_symlink(), f"{name}: published manifest missing")
        manifest = decode(path.read_bytes())
        keys = {
            "schema_version",
            "checkpoint_id",
            "run_id",
            "source_attempt_id",
            "step_num",
            "policy_version",
            "world_size",
            "metadata",
            "files",
            "publish_seq",
            "created_ns",
        }
        require(
            isinstance(manifest, dict) and set(manifest) == keys,
            "invalid checkpoint manifest fields",
        )
        require(
            type(manifest["schema_version"]) is int and manifest["schema_version"] == 2,
            "unsupported checkpoint schema",
        )
        require(
            manifest["checkpoint_id"] == name and manifest["run_id"] == self.run_id,
            "checkpoint identity mismatch",
        )
        for field, minimum in [
            ("step_num", 0),
            ("policy_version", 0),
            ("world_size", 1),
            ("publish_seq", 1),
            ("created_ns", 1),
        ]:
            require(type(manifest[field]) is int and manifest[field] >= minimum, f"invalid {field}")
        require(manifest["world_size"] <= 64, "invalid world_size")
        require(
            manifest["policy_version"] == manifest["step_num"], "checkpoint policy version mismatch"
        )
        require(
            isinstance(manifest["source_attempt_id"], str)
            and bool(manifest["source_attempt_id"].strip()),
            "missing source_attempt_id",
        )
        metadata_check(manifest["metadata"])
        files = manifest["files"]
        require(
            isinstance(files, dict) and set(files) == expected_files(manifest["world_size"]),
            "incomplete rank component list",
        )
        for name, entry in files.items():
            require(
                isinstance(entry, dict) and set(entry) == {"sha256", "size"},
                f"invalid inventory for {name}",
            )
            require(
                isinstance(entry["sha256"], str) and re.fullmatch(r"[a-f0-9]{64}", entry["sha256"]),
                f"invalid digest: {name}",
            )
            require(type(entry["size"]) is int and entry["size"] >= 0, f"invalid size: {name}")
        return {**manifest, "directory": str(directory)}

    @staticmethod
    def _rank_metadata(directory, rank, step):
        path = directory / f"rank_{rank:04d}" / "state.json"
        value = decode(path.read_bytes())
        require(isinstance(value, dict), f"invalid rank metadata: {path.name}")
        for name, expected in [
            ("schema_version", 2),
            ("rank", rank),
            ("step_num", step),
            ("policy_version", step),
        ]:
            require(
                type(value.get(name)) is int and value[name] == expected,
                f"rank {rank}: invalid {name}",
            )
        components = value.get("components")
        require(
            isinstance(components, list)
            and all(isinstance(x, str) for x in components)
            and sorted(components) == sorted(COMPONENTS),
            f"rank {rank}: incomplete components",
        )

    def open(self, name):
        try:
            manifest = self._header(name)
            directory = Path(manifest["directory"])
            for relative, entry in manifest["files"].items():
                file = directory / relative
                require(
                    file.is_file() and not file.is_symlink() and not file.parent.is_symlink(),
                    f"missing/unsafe state file: {relative}",
                )
                require(
                    file.stat().st_size == entry["size"] and file_hash(file) == entry["sha256"],
                    f"checkpoint integrity failure: {relative}",
                )
            for rank in range(manifest["world_size"]):
                self._rank_metadata(directory, rank, manifest["step_num"])
            cursor = decode((directory / "cursor.json").read_bytes())
            require(
                isinstance(cursor, dict)
                and set(cursor) == {"data_cursor"}
                and type(cursor["data_cursor"]) is int
                and cursor["data_cursor"] == manifest["metadata"]["data_cursor"],
                "data cursor differs from manifest",
            )
            return {**manifest, "integrity_checked": True}
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise CheckpointError(f"{name}: {error}") from error

    def catalog(self):
        """Read published headers cheaply; callers must preflight before loading."""
        result = []
        for directory in self.root.iterdir():
            if directory.name.startswith(".") or not directory.is_dir():
                continue
            try:
                result.append({**self._header(directory.name), "integrity_checked": False})
            except (OSError, ValueError, TypeError, KeyError):
                continue
        return sorted(result, key=lambda m: (m["publish_seq"], m["checkpoint_id"]))

    def discover(self):
        result = []
        for header in self.catalog():
            try:
                result.append(self.open(header["checkpoint_id"]))
            except CheckpointError:
                continue
        return result

    def latest(self):
        # The pointer is a hint, not evidence. Ordering remains valid after rollback.
        for header in reversed(self.catalog()):
            try:
                return self.open(header["checkpoint_id"])
            except CheckpointError:
                continue
        raise CheckpointError("no complete, valid checkpoint exists")

    def publish(self, name, *, source_attempt_id, step_num, world_size, metadata, writer):
        checkpoint_id(name)
        require(type(step_num) is int and step_num >= 0, "invalid step_num")
        require(type(world_size) is int and 1 <= world_size <= 64, "invalid world_size")
        require(
            isinstance(source_attempt_id, str) and bool(source_attempt_id.strip()),
            "missing source_attempt_id",
        )
        require(callable(writer), "writer must be callable")
        metadata = decode(canonical(metadata))
        metadata_check(metadata)
        desired = {
            "source_attempt_id": source_attempt_id,
            "step_num": step_num,
            "world_size": world_size,
            "metadata": metadata,
        }
        with self._lock():
            final = self._directory(name)
            if final.exists():
                previous = self.open(name)
                require(
                    all(previous[k] == v for k, v in desired.items()), "checkpoint_id collision"
                )
                return previous
            staging = self.root / f".pending-{name}-{uuid.uuid4().hex}"
            make_directory(staging)
            try:
                writer(staging)
                atomic_json(staging / "cursor.json", {"data_cursor": metadata["data_cursor"]})
                files = set()
                for path in staging.rglob("*"):
                    require(not path.is_symlink(), f"symlink in checkpoint: {path.name}")
                    if path.is_file():
                        files.add(path.relative_to(staging).as_posix())
                require(
                    files == expected_files(world_size), "missing or unexpected checkpoint files"
                )
                for rank in range(world_size):
                    self._rank_metadata(staging, rank, step_num)
                inventory = {}
                for relative in sorted(files):
                    path = staging / relative
                    with path.open("rb") as stream:
                        os.fsync(stream.fileno())
                    inventory[relative] = {"sha256": file_hash(path), "size": path.stat().st_size}
                catalog = self.catalog()
                sequence = max((m["publish_seq"] for m in catalog), default=0) + 1
                manifest = {
                    "schema_version": 2,
                    "checkpoint_id": name,
                    "run_id": self.run_id,
                    **desired,
                    "policy_version": step_num,
                    "files": inventory,
                    "publish_seq": sequence,
                    "created_ns": time.time_ns(),
                }
                pending = staging / "manifest.pending"
                with pending.open("xb") as stream:
                    stream.write(canonical(manifest))
                    stream.flush()
                    os.fsync(stream.fileno())
                for directory in sorted(
                    (p for p in staging.rglob("*") if p.is_dir()),
                    key=lambda p: len(p.parts),
                    reverse=True,
                ):
                    sync_directory(directory)
                sync_directory(staging)
                os.rename(staging, final)
                sync_directory(self.root)
                os.replace(final / "manifest.pending", final / "manifest.json")
                sync_directory(final)
                sync_directory(self.root)
                atomic_json(
                    self.root / "latest.json", {"checkpoint_id": name, "publish_seq": sequence}
                )
                sync_directory(self.root)
                return {**manifest, "directory": str(final), "integrity_checked": True}
            except BaseException as error:
                # Remove only this invocation's unpublished files. Never delete a
                # manifest that may already have been durably published.
                for directory in (staging, final):
                    if directory.exists() and not (directory / "manifest.json").exists():
                        try:
                            require(not directory.is_symlink(), "unsafe staging directory")
                            shutil.rmtree(directory)
                            sync_directory(self.root)
                        except Exception as cleanup_error:
                            error.add_note(f"partial checkpoint cleanup failed: {cleanup_error}")
                raise

    def preflight(self, name, *, expected, world_size, target_steps, cleanup_status):
        errors = []
        result = {"checkpoint_id": name, "valid": False, "errors": errors}
        if cleanup_status != "succeeded":
            errors.append(
                {
                    "field": "cleanup_status",
                    "message": "previous resources have not been confirmed clean",
                }
            )
        try:
            manifest = self.open(name)
        except CheckpointError as error:
            errors.append({"field": "checkpoint", "message": str(error)})
            return result
        if type(world_size) is not int or world_size != manifest["world_size"]:
            errors.append({"field": "world_size", "message": "world_size differs from checkpoint"})
        if type(target_steps) is not int or target_steps <= manifest["step_num"]:
            errors.append(
                {"field": "target_steps", "message": "target must exceed checkpoint step"}
            )
        for field in HASH_FIELDS:
            if not isinstance(expected, dict) or expected.get(field) != manifest["metadata"].get(
                field
            ):
                errors.append({"field": field, "message": f"{field} differs from checkpoint"})
        stable = {k: v for k, v in manifest.items() if k not in {"directory", "integrity_checked"}}
        result.update(
            valid=not errors,
            source_attempt_id=manifest["source_attempt_id"],
            recoverable_step=manifest["step_num"],
            replay_from=manifest["step_num"] + 1,
            policy_version=manifest["policy_version"],
            metadata=manifest["metadata"],
            directory=manifest["directory"],
            fingerprint=hashlib.sha256(canonical(stable)).hexdigest(),
        )
        return result
