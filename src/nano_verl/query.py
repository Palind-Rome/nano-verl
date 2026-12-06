"""Snapshot-bound exports; only records and manifests, never runtime secrets/weights."""

import json
import zipfile
from pathlib import Path

from nano_verl.record_store import RecordStore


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
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ["config.json", "run.json"]:
            file = path / name
            if file.is_file() and not file.is_symlink():
                archive.write(file, name)
        archive.writestr(
            "export.json",
            json.dumps(
                {
                    "schema_version": 1 if legacy else 2,
                    "legacy_read_only": legacy,
                    "snapshot": snapshot,
                    "scope": "records and provenance; no weights, credentials, runtime registry or logs",
                },
                ensure_ascii=False,
            ),
        )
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
                            kind, attempt="all", snapshot_id=sid, cursor=cursor, limit=1000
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
            # Includes uncommitted diagnostics and exact Step commit evidence.
            with archive.open("journal.jsonl", "w") as stream:
                for payload in records.iter_snapshot(sid):
                    stream.write(
                        (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode()
                    )
    return {
        "destination": str(destination.resolve()),
        "snapshot_id": snapshot["snapshot_id"] if snapshot else None,
        "legacy": legacy,
    }
