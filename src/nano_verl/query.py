"""Snapshot-bound exports and offline archive reads; never weights or secrets."""

import base64
import hashlib
import json
import zipfile
from pathlib import Path

from nano_verl._record_journal import canonical, identifier, integer
from nano_verl.checkpoint_store import CheckpointStore
from nano_verl.record_store import RecordStore

EXPORT_SCHEMA_VERSION = 2
ARCHIVE_FILES = {
    "config.json",
    "events.jsonl",
    "export.json",
    "journal.jsonl",
    "metrics.jsonl",
    "run.json",
    "samples.jsonl",
    "attempts.jsonl",
    "checkpoints.jsonl",
    "status.json",
}
ARCHIVE_KINDS = ("samples", "metrics", "events", "attempts", "checkpoints")


class TraceQuery:
    """Read only persisted data; CLI and HTTP use the identical page contract."""

    def __init__(self, run_dir):
        self.records = RecordStore(run_dir)

    def page(self, kind="samples", **filters):
        return self.records.query(kind, **filters)

    def metadata(self, snapshot_id=None):
        summary = self.records.summary(snapshot_id)
        page = self.records.query(
            "attempts", attempt="all", snapshot_id=summary["snapshot_id"], limit=1000
        )
        return {**summary, "attempts": page["records"], "next_cursor": page["next_cursor"]}


def _checkpoint_ids(records, snapshot_id):
    referenced, published = set(), set()
    for payload in records.iter_snapshot(snapshot_id):
        if payload.get("kind") == "attempt_started":
            source = payload.get("source_checkpoint")
            if isinstance(source, dict) and isinstance(source.get("checkpoint_id"), str):
                referenced.add(source["checkpoint_id"])
        elif payload.get("kind") == "event" and payload.get("event") == "checkpoint_published":
            details = payload.get("details")
            if isinstance(details, dict) and isinstance(details.get("checkpoint_id"), str):
                published.add(details["checkpoint_id"])
    return referenced | published


def _checkpoint_manifests(path, checkpoint_ids):
    if not checkpoint_ids:
        return []
    root = path / "checkpoints"
    if root.is_symlink() or not root.is_dir():
        raise ValueError("snapshot references checkpoints but the checkpoint directory is missing")
    catalog = {item["checkpoint_id"]: item for item in CheckpointStore(path).catalog()}
    missing = sorted(checkpoint_ids - set(catalog))
    if missing:
        raise ValueError("snapshot references missing checkpoint: " + ", ".join(missing))
    ordered = sorted(checkpoint_ids, key=lambda name: (catalog[name]["publish_seq"], name))
    return [
        {
            key: value
            for key, value in catalog[name].items()
            if key not in {"directory", "integrity_checked"}
        }
        for name in ordered
    ]


def _write_rows(archive, name, rows):
    with archive.open(name, "w") as stream:
        for row in rows:
            stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())


def export_run(run_dir, destination, *, snapshot_id=None):
    path, destination = Path(run_dir), Path(destination)
    if path.is_symlink() or not path.is_dir():
        raise ValueError("not a local experiment directory")
    if destination.exists():
        raise FileExistsError("export destination already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    legacy = not (path / RecordStore.HEADER).exists()
    records = None if legacy else RecordStore(path)
    snapshot = None if legacy else records.summary(snapshot_id)
    checkpoints = (
        []
        if legacy
        else _checkpoint_manifests(path, _checkpoint_ids(records, snapshot["snapshot_id"]))
    )
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ["config.json", "run.json"]:
            file = path / name
            if file.is_file() and not file.is_symlink():
                archive.write(file, name)
        if legacy:
            for name in ["metrics.jsonl", "samples.jsonl", "events.jsonl", "status.json"]:
                file = path / name
                if file.is_file() and not file.is_symlink():
                    archive.write(file, name)
        else:
            sid = snapshot["snapshot_id"]
            for kind in ["samples", "metrics", "events", "attempts"]:
                with archive.open(kind + ".jsonl", "w") as stream:
                    cursor = None
                    while True:
                        page = records.query(
                            kind,
                            attempt="all",
                            snapshot_id=sid,
                            cursor=cursor,
                            limit=1000,
                            include_uncommitted=True,
                        )
                        for row in page["records"]:
                            stream.write(
                                (
                                    json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                                ).encode()
                            )
                        cursor = page["next_cursor"]
                        if not cursor:
                            break
            _write_rows(archive, "checkpoints.jsonl", checkpoints)
            # Includes uncommitted diagnostics and exact Step commit evidence.
            with archive.open("journal.jsonl", "w") as stream:
                for payload in records.iter_snapshot(sid):
                    stream.write(
                        (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode()
                    )
        archive.writestr(
            "export.json",
            json.dumps(
                {
                    "export_schema_version": EXPORT_SCHEMA_VERSION,
                    "record_schema_version": 1 if legacy else 2,
                    "legacy_read_only": legacy,
                    "snapshot": snapshot,
                    "checkpoints": {"count": len(checkpoints), "cutoff": "record-journal"},
                    "scope": (
                        "records, checkpoint manifests and provenance; "
                        "no weights, credentials, runtime registry or logs"
                    ),
                },
                ensure_ascii=False,
            ),
        )
    return {
        "destination": str(destination.resolve()),
        "snapshot_id": snapshot["snapshot_id"] if snapshot else None,
        "legacy": legacy,
    }


def _read_jsonl(raw, name):
    rows = []
    for number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except (ValueError, UnicodeError) as error:
            raise ValueError(f"{name}:{number}: invalid JSON: {error}") from error
    return rows


class ArchiveQuery:
    """Read one fixed export ZIP with the same page fields as TraceQuery."""

    def __init__(self, path):
        self.path = Path(path).expanduser()
        if self.path.is_symlink() or not self.path.is_file():
            raise ValueError("not a local export archive")
        with zipfile.ZipFile(self.path) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise ValueError("archive contains duplicate members")
            for info in infos:
                name = info.filename
                parts = Path(name).parts
                if name.startswith("/") or ".." in parts or "\\" in name:
                    raise ValueError(f"unsafe archive path: {name}")
                if name not in ARCHIVE_FILES:
                    raise ValueError(f"unexpected archive member: {name}")
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError(f"symbolic link in archive: {name}")
            if "export.json" not in names:
                raise ValueError("export.json is missing")
            self.export = json.loads(archive.read("export.json"))
            if not isinstance(self.export, dict):
                raise ValueError("invalid export.json")
            version = self.export.get("export_schema_version", 1)
            if version not in (1, EXPORT_SCHEMA_VERSION):
                raise ValueError("unsupported export schema")
            self.legacy = bool(self.export.get("legacy_read_only"))
            self.snapshot = self.export.get("snapshot")
            if not self.legacy and (
                not isinstance(self.snapshot, dict)
                or not isinstance(self.snapshot.get("snapshot_id"), str)
            ):
                raise ValueError("schema 2 export has no snapshot anchor")
            self.rows = {
                kind: _read_jsonl(archive.read(kind + ".jsonl"), kind + ".jsonl")
                if kind + ".jsonl" in names
                else []
                for kind in ARCHIVE_KINDS
            }

    def page(
        self,
        kind="samples",
        *,
        attempt="current",
        step_num=None,
        group_id=None,
        sample_id=None,
        request_id=None,
        snapshot_id=None,
        cursor=None,
        limit=100,
        include_uncommitted=False,
    ):
        if self.legacy:
            raise ValueError("legacy export has no snapshot index")
        if kind not in ARCHIVE_KINDS:
            raise ValueError("unknown query kind")
        identifier(attempt, "attempt selector")
        integer(limit, "limit", 1)
        if limit > 1000:
            raise ValueError("limit must be <= 1000")
        if type(include_uncommitted) is not bool:
            raise ValueError("include_uncommitted must be boolean")
        if include_uncommitted and attempt == "current":
            raise ValueError("uncommitted diagnostics require an explicit Attempt or all")
        if step_num is not None:
            integer(step_num, "step_num", 1)
        for name, value in (("group_id", group_id), ("sample_id", sample_id)):
            if value is not None:
                identifier(value, name)
                if kind != "samples":
                    raise ValueError("group/sample filters require samples")
        if request_id is not None:
            identifier(request_id, "request_id")
            if kind != "events":
                raise ValueError("request_id filter requires events")
        if kind == "attempts" and step_num is not None:
            raise ValueError("attempt metadata has no step filter")
        if kind == "checkpoints" and step_num is not None:
            raise ValueError("checkpoint metadata has no step filter")
        expected = self.snapshot["snapshot_id"]
        if snapshot_id is not None and snapshot_id != expected:
            raise ValueError("archive snapshot mismatch")
        query_hash = hashlib.sha256(
            canonical(
                [kind, attempt, step_num, group_id, sample_id, request_id, include_uncommitted]
            )
        ).hexdigest()
        last = 0
        if cursor is not None:
            if not isinstance(cursor, str) or len(cursor) > 4096:
                raise ValueError("invalid cursor")
            try:
                value = json.loads(base64.urlsafe_b64decode(cursor.encode()))
                if not isinstance(value, dict) or set(value) != {"snapshot", "query", "last"}:
                    raise ValueError("invalid cursor fields")
                if value["query"] != query_hash:
                    raise ValueError("cursor belongs to a different query")
                if value["snapshot"] != expected:
                    raise ValueError("cursor snapshot mismatch")
                last = value["last"]
                integer(last, "cursor position", 0)
            except (ValueError, TypeError, UnicodeError) as error:
                raise ValueError(f"invalid cursor: {error}") from error
        current = self.snapshot.get("attempt_id")
        source = self.rows[kind]
        if kind == "checkpoints":
            selected = source
        else:
            if kind in ("samples", "metrics") and not include_uncommitted:
                source = [row for row in source if row.get("validity") != "uncommitted"]
            if attempt == "current":
                if kind in ("samples", "metrics"):
                    selected = [row for row in source if row.get("validity") == "current"]
                else:
                    selected = [row for row in source if row.get("attempt_id") == current]
            elif attempt == "all":
                selected = source
            else:
                selected = [row for row in source if row.get("attempt_id") == attempt]
            if step_num is not None:
                selected = [row for row in selected if row.get("step_num") == step_num]
            if group_id is not None:
                selected = [row for row in selected if row.get("group_id") == group_id]
            if sample_id is not None:
                selected = [row for row in selected if row.get("sample_id") == sample_id]
            if request_id is not None:
                selected = [
                    row
                    for row in selected
                    if isinstance(row.get("details"), dict)
                    and row["details"].get("request_id") == request_id
                ]
        window = selected[last : last + limit]
        more = len(selected) > last + limit
        missing = None
        if not window:
            known = {row.get("attempt_id") for row in self.rows["attempts"]}
            if attempt == "current" and not known:
                missing = "no_attempt"
            elif attempt not in ("current", "all") and attempt not in known:
                missing = "attempt_not_found"
            elif kind in ("samples", "metrics") and step_num is not None:
                if not include_uncommitted and any(
                    row.get("validity") == "uncommitted"
                    and row.get("step_num") == step_num
                    and (
                        attempt == "all"
                        or row.get("attempt_id") == (current if attempt == "current" else attempt)
                    )
                    for row in self.rows[kind]
                ):
                    missing = "step_uncommitted"
                else:
                    missing = "record_not_found"
            else:
                missing = "record_not_found"
        return {
            "schema_version": 2,
            "run_id": self.snapshot.get("run_id"),
            "snapshot_id": expected,
            "records": window,
            "next_cursor": base64.urlsafe_b64encode(
                canonical({"snapshot": expected, "query": query_hash, "last": last + limit})
            ).decode()
            if more
            else None,
            "validity": "uncommitted"
            if missing == "step_uncommitted"
            else "current"
            if attempt == "current"
            else "history",
            "missing_reason": missing,
            "warnings": self.snapshot.get("warnings", []),
        }
