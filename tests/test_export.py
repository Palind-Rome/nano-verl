"""Fixed-snapshot exports and offline archive reads with real files."""

import json
import zipfile

import pytest

from nano_verl.checkpoint_store import CheckpointStore
from nano_verl.cli import main
from nano_verl.query import ArchiveQuery, export_run
from nano_verl.record_store import CheckpointRef, RecordStore


def checkpoint_metadata(cursor=4):
    return {
        **{
            name: "a" * 64
            for name in ["config_hash", "code_hash", "data_hash", "model_hash", "tokenizer_hash"]
        },
        "data_cursor": cursor,
    }


def checkpoint_writer(step=5, world=2):
    def write(directory):
        for rank in range(world):
            folder = directory / f"rank_{rank:04d}"
            folder.mkdir()
            for component in ["model", "optimizer", "rng"]:
                (folder / f"{component}.pt").write_bytes(
                    f"checkpoint fixture {rank} {component} {step}".encode()
                )
            (folder / "state.json").write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "rank": rank,
                        "step_num": step,
                        "policy_version": step,
                        "components": ["model", "optimizer", "rng"],
                    }
                )
            )

    return write


def publish_checkpoint(path, name, attempt, step):
    manifest = CheckpointStore(path).publish(
        name,
        source_attempt_id=attempt,
        step_num=step,
        world_size=2,
        metadata=checkpoint_metadata(cursor=step - 1),
        writer=checkpoint_writer(step=step),
    )
    RecordStore(path).append_event(
        attempt,
        "checkpoint_published",
        step_num=step or None,
        details={"checkpoint_id": manifest["checkpoint_id"], "checkpoint_step": step},
    )
    return manifest


def complete_step(records, attempt, step):
    records.prepare_step(
        attempt,
        step,
        samples=[
            {"group_id": "G1", "sample_id": f"S{index}", "record_status": "complete"}
            for index in range(2)
        ],
        metrics={"step": step},
    )
    records.commit_step(attempt, step)


def read_rows(archive, name):
    return [json.loads(line) for line in archive.read(name).splitlines() if line.strip()]


def test_export_binds_checkpoint_manifests_to_record_snapshot(tmp_path):
    path = tmp_path / "run"
    records = RecordStore.create(path, run_id="run")
    records.begin_attempt("A0")
    complete_step(records, "A0", 1)
    first = publish_checkpoint(path, "C1", "A0", 1)
    snapshot = records.snapshot()
    complete_step(records, "A0", 2)
    second = publish_checkpoint(path, "C2", "A0", 2)

    target = tmp_path / "fixed.zip"
    export_run(path, target, snapshot_id=snapshot)
    with zipfile.ZipFile(target) as archive:
        rows = read_rows(archive, "checkpoints.jsonl")
        assert [row["checkpoint_id"] for row in rows] == ["C1"]
        assert rows[0]["publish_seq"] == first["publish_seq"]
        assert "directory" not in rows[0] and "integrity_checked" not in rows[0]
        assert all(not name.startswith("/") and ".." not in name for name in rows[0]["files"])
        assert not any(b"checkpoint fixture" in archive.read(name) for name in archive.namelist())

    latest = tmp_path / "latest.zip"
    export_run(path, latest)
    with zipfile.ZipFile(latest) as archive:
        rows = read_rows(archive, "checkpoints.jsonl")
        assert [row["checkpoint_id"] for row in rows] == ["C1", "C2"]
        assert [row["publish_seq"] for row in rows] == [
            first["publish_seq"],
            second["publish_seq"],
        ]

    with pytest.raises(FileExistsError):
        export_run(path, latest)


def test_export_preserves_uncommitted_failure_diagnostics(tmp_path):
    path = tmp_path / "run"
    records = RecordStore.create(path, run_id="run")
    records.begin_attempt("A0")
    complete_step(records, "A0", 1)
    records.prepare_step(
        "A0",
        2,
        samples=[
            {
                "group_id": "G1",
                "sample_id": "S0",
                "record_status": "incomplete",
                "missing_fields": ["old_logprob"],
            }
        ],
        metrics={"error": "capture failed"},
    )
    snapshot = records.snapshot()
    target = tmp_path / "failed.zip"
    export_run(path, target, snapshot_id=snapshot)

    query = ArchiveQuery(target)
    missing = query.page(step_num=2)
    assert missing["records"] == [] and missing["missing_reason"] == "step_uncommitted"
    diagnostic = query.page(attempt="A0", step_num=2, include_uncommitted=True)
    row = diagnostic["records"][0]
    assert row["validity"] == "uncommitted"
    assert row["committed_seq"] is None
    assert row["missing_fields"] == ["old_logprob"]
    assert "old_logprob" not in row


def test_archive_reads_a0_and_a1_at_the_same_snapshot(tmp_path):
    path = tmp_path / "run"
    records = RecordStore.create(path, run_id="run")
    records.begin_attempt("A0")
    for step in range(1, 7):
        complete_step(records, "A0", step)
    publish_checkpoint(path, "C5", "A0", 5)
    records.finish_attempt("A0", "failed", reason="rollback")
    records.begin_attempt("A1", source_checkpoint=CheckpointRef("C5", "A0", 5))
    complete_step(records, "A1", 6)
    records.finish_attempt("A1", "completed")
    snapshot = records.snapshot()

    target = tmp_path / "history.zip"
    export_run(path, target, snapshot_id=snapshot)
    archive = ArchiveQuery(target)
    for attempt in ["A0", "A1"]:
        live = records.query("samples", attempt=attempt, step_num=6, snapshot_id=snapshot)
        offline = archive.page(attempt=attempt, step_num=6)
        assert offline == live
    assert archive.page(attempt="A0", step_num=6)["records"][0]["validity"] == "historical"
    assert archive.page(attempt="A1", step_num=6)["records"][0]["validity"] == "current"
    current_six = [row for row in archive.page(limit=1000)["records"] if row["step_num"] == 6]
    assert {row["attempt_id"] for row in current_six} == {"A1"}
    attempts = archive.page("attempts", attempt="all")["records"]
    assert [(row["attempt_id"], row["state"]) for row in attempts] == [
        ("A0", "failed"),
        ("A1", "completed"),
    ]
    assert [row["checkpoint_id"] for row in archive.page("checkpoints")["records"]] == ["C5"]


def test_archive_rejects_traversal_and_symbolic_links(tmp_path):
    traversal = tmp_path / "traversal.zip"
    with zipfile.ZipFile(traversal, "w") as archive:
        archive.writestr("export.json", json.dumps({"export_schema_version": 2}))
        archive.writestr("../secret", "x")
    with pytest.raises(ValueError, match="unsafe archive path"):
        ArchiveQuery(traversal)

    link = tmp_path / "link.zip"
    with zipfile.ZipFile(link, "w") as archive:
        archive.writestr("export.json", json.dumps({"export_schema_version": 2}))
        info = zipfile.ZipInfo("samples.jsonl")
        info.external_attr = 0o120777 << 16
        archive.writestr(info, "target")
    with pytest.raises(ValueError, match="symbolic link"):
        ArchiveQuery(link)


def test_cli_reads_archive_without_a_run_directory(tmp_path, capsys):
    path = tmp_path / "run"
    records = RecordStore.create(path, run_id="run")
    records.begin_attempt("A0")
    complete_step(records, "A0", 1)
    publish_checkpoint(path, "C1", "A0", 1)
    target = tmp_path / "run.zip"
    export_run(path, target)

    assert (
        main(
            [
                "trace",
                "--archive",
                str(target),
                "--attempt",
                "A0",
                "--step",
                "1",
                "--json",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result == ArchiveQuery(target).page(attempt="A0", step_num=1)

    assert main(["trace", "--archive", str(target), "--kind", "checkpoints", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert [row["checkpoint_id"] for row in result["records"]] == ["C1"]


def test_archive_filters_events_by_request_id(tmp_path):
    path = tmp_path / "run"
    records = RecordStore.create(path, run_id="run")
    records.begin_attempt("A0")
    complete_step(records, "A0", 1)
    records.append_event(
        "A0", "stage_enter", step_num=1, details={"request_id": "req-1", "stage": "rollout"}
    )
    records.append_event(
        "A0", "stage_enter", step_num=1, details={"request_id": "req-2", "stage": "rollout"}
    )
    target = tmp_path / "run.zip"
    export_run(path, target)

    archive = ArchiveQuery(target)
    rows = archive.page("events", attempt="A0", request_id="req-1")["records"]
    assert len(rows) == 1 and rows[0]["details"]["request_id"] == "req-1"
    with pytest.raises(ValueError, match="requires events"):
        archive.page("samples", request_id="req-1")
