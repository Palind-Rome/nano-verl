"""Export immutable schema 2 snapshots and preserve read-only legacy records."""

import json
import zipfile

import pytest

from nano_verl.query import export_run
from nano_verl.record_store import RecordStore


def test_export_is_fixed_snapshot_and_excludes_secrets_and_weights(tmp_path):
    path = tmp_path / "run"
    records = RecordStore.create(path, run_id="run")
    records.begin_attempt("A0")
    records.prepare_step(
        "A0", 1, samples=[{"sample_id": "s", "group_id": "g"}], metrics={"loss": 1}
    )
    records.commit_step("A0", 1)
    snapshot = records.snapshot()
    records.prepare_step(
        "A0", 2, samples=[{"sample_id": "s", "group_id": "g"}], metrics={"loss": 2}
    )
    records.commit_step("A0", 2)
    (path / "config.json").write_text("{}")
    (path / "ray.auth").write_text("SECRET")
    (path / "weights.pt").write_bytes(b"WEIGHTS")
    target = tmp_path / "export.zip"
    result = export_run(path, target, snapshot_id=snapshot)
    assert result["snapshot_id"] == snapshot
    with zipfile.ZipFile(target) as archive:
        assert set(archive.namelist()) == {
            "config.json",
            "export.json",
            "samples.jsonl",
            "metrics.jsonl",
            "events.jsonl",
            "attempts.jsonl",
            "checkpoints.jsonl",
            "journal.jsonl",
        }
        rows = [json.loads(line) for line in archive.read("samples.jsonl").splitlines()]
        assert [r["step_num"] for r in rows] == [1]
        manifest = json.loads(archive.read("export.json"))
        assert manifest["snapshot"]["completed_step"] == 1
        assert manifest["export_schema_version"] == 2
        assert manifest["checkpoints"] == {"count": 0, "cutoff": "record-journal"}
        assert not any(b"SECRET" in archive.read(name) for name in archive.namelist())
    with pytest.raises(FileExistsError):
        export_run(path, target)


def test_legacy_export_does_not_follow_external_symlinks(tmp_path):
    path = tmp_path / "old"
    path.mkdir()
    original = b'{"step":6}\n'
    (path / "samples.jsonl").write_bytes(original)
    secret = tmp_path / "secret"
    secret.write_text("SECRET")
    (path / "config.json").symlink_to(secret)
    target = tmp_path / "old.zip"
    export_run(path, target)
    with zipfile.ZipFile(target) as archive:
        assert set(archive.namelist()) == {"export.json", "samples.jsonl"}
        assert archive.read("samples.jsonl") == original
        assert json.loads(archive.read("export.json"))["legacy_read_only"]
    assert (path / "samples.jsonl").read_bytes() == original
