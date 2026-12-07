"""Application metadata failure boundaries without launching training."""

import json
import os
import time

import pytest

from nano_verl.application import Application
from nano_verl.lifecycle_io import write_json
from nano_verl.record_store import RecordStore
from nano_verl.supervisor import ProcessIdentity


def test_abandoned_launch_without_identity_cannot_stay_queued_forever(tmp_path):
    app = Application(tmp_path)
    path = tmp_path / "abandoned"
    records = RecordStore.create(path, run_id="abandoned")
    records.begin_attempt("A0")
    write_json(
        path / "attempts" / "A0" / "launch.json",
        {"controller": None, "launch_deadline": time.time() - 20},
    )
    write_json(path / "status.json", {"state": "queued"})
    status = app.status("abandoned")
    assert status["state"] == "failed" and status["cleanup_status"] == "succeeded"
    app._reconcile_records("abandoned")
    assert records.query("attempts")["records"][0]["state"] == "failed"


def test_unstarted_supervisor_keeps_occupancy_and_blocks_new_work(tmp_path):
    app = Application(tmp_path)
    path = tmp_path / "pending"
    records = RecordStore.create(path, run_id="pending")
    records.begin_attempt("A0")
    # Mismatched birth marker is deliberately unverifiable, never a signal target.
    identity = {**vars(ProcessIdentity.capture(os.getpid())), "start_ticks": 0}
    directory = path / "attempts" / "A0"
    write_json(
        directory / "supervisor.json",
        {
            "schema_version": 1,
            "nonce": "n",
            "state": "starting",
            "cleanup_status": "pending",
            "controller": identity,
        },
    )
    write_json(directory / "occupied.json", {"nonce": "n"})
    write_json(path / "status.json", {"state": "queued"})
    status = app.status("pending")
    assert status["state"] == "failed" and status["cleanup_status"] == "failed"
    with pytest.raises(RuntimeError, match="cleanup"):
        app._require_idle()


def test_snapshot_summary_uses_commits_and_historical_state(tmp_path):
    records = RecordStore.create(tmp_path / "records", run_id="records")
    records.begin_attempt("A0")
    snapshot = records.snapshot()
    records.prepare_step("A0", 1, samples=[{"sample_id": "s", "group_id": "g"}], metrics={})
    assert records.summary()["pending_step"] == 1
    assert records.summary()["completed_step"] == 0
    records.commit_step("A0", 1)
    records.finish_attempt("A0", "completed")
    assert records.summary()["completed_step"] == 1
    assert records.summary()["state"] == "completed"
    assert records.summary(snapshot)["state"] == "open"
    assert records.summary(snapshot)["completed_step"] == 0


def test_stop_legacy_does_not_modify_files(tmp_path):
    app = Application(tmp_path)
    path = tmp_path / "legacy"
    path.mkdir()
    original = json.dumps({"state": "completed", "step": 6})
    (path / "status.json").write_text(original)
    with pytest.raises(ValueError, match="read-only"):
        app.stop("legacy")
    assert (path / "status.json").read_text() == original
