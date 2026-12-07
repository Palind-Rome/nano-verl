"""One persisted query contract, shared by CLI and real HTTP, without Workers."""

import json
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from nano_verl.cli import main
from nano_verl.query import TraceQuery
from nano_verl.record_store import CheckpointRef, RecordStore
from nano_verl.web import create_app


@pytest.fixture
def history(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    records = RecordStore.create(root / "sample-run", run_id="sample-run")
    records.begin_attempt("A0")
    for step in [1, 2]:
        records.prepare_step(
            "A0",
            step,
            samples=[
                {
                    "group_id": "G1",
                    "sample_id": f"S{i}",
                    "record_status": "complete",
                    "reward": float(i == 0),
                }
                for i in range(3)
            ],
            metrics={"step": step},
        )
        records.commit_step("A0", step)
    records.prepare_step(
        "A0",
        3,
        samples=[
            {
                "group_id": "G1",
                "sample_id": "S0",
                "record_status": "incomplete",
                "missing_fields": ["old_logprob"],
                "failure_stage": "capture",
            }
        ],
        metrics={"error": "capture failed"},
    )
    records.append_event(
        "A0",
        "stage_enter",
        step_num=2,
        details={"stage": "rollout", "request_id": "rollout-1", "rank": 1},
    )
    records.append_event(
        "A0",
        "stage_exit",
        step_num=2,
        details={"stage": "rollout", "request_id": "rollout-1", "rank": 1, "duration_s": 0.25},
    )
    records.append_event(
        "A0",
        "stage_enter",
        step_num=2,
        details={"stage": "update", "request_id": "update-1", "rank": 0},
    )
    records.finish_attempt("A0", "failed", reason="capture failed")
    records.begin_attempt("A1", source_checkpoint=CheckpointRef("C1", "A0", 1))
    records.prepare_step(
        "A1",
        2,
        samples=[{"group_id": "G1", "sample_id": "S0", "reward": 0.0, "record_status": "complete"}],
        metrics={"step": 2},
    )
    records.commit_step("A1", 2)
    records.finish_attempt("A1", "completed")
    (records.path / "config.json").write_text("{}")
    (records.path / "status.json").write_text('{"state":"completed","cleanup_status":"succeeded"}')
    return root, records


def test_cli_http_and_query_share_same_snapshot_and_fields(history, capsys):
    root, records = history
    args = [
        "trace",
        "--run-dir",
        str(records.path),
        "--attempt",
        "A0",
        "--step",
        "2",
        "--group",
        "G1",
        "--sample",
        "S0",
        "--json",
    ]
    assert main(args) == 0
    cli = json.loads(capsys.readouterr().out)
    with TestClient(create_app(root), base_url="http://127.0.0.1") as client:
        web = client.get(
            "/api/runs/sample-run/samples",
            params={
                "attempt": "A0",
                "step_num": 2,
                "group_id": "G1",
                "sample_id": "S0",
                "snapshot_id": cli["snapshot_id"],
            },
        ).json()
    assert {k: v for k, v in web.items() if k != "samples"} == cli
    assert cli["records"][0]["validity"] == "historical"
    assert cli["records"][0]["reward"] == 1.0
    assert TraceQuery(records.path).metadata(cli["snapshot_id"])["completed_step"] == 2


def test_uncommitted_capture_is_opt_in_and_does_not_invent_zero(history, capsys):
    _, records = history
    assert not records.query(attempt="A0", step_num=3)["records"]
    page = records.query(attempt="A0", step_num=3, include_uncommitted=True)
    row = page["records"][0]
    assert row["validity"] == "uncommitted" and row["committed_seq"] is None
    assert row["record_status"] == "incomplete" and row["missing_fields"] == ["old_logprob"]
    assert "old_logprob" not in row and "reward" not in row
    with pytest.raises(ValueError, match="explicit Attempt"):
        records.query(include_uncommitted=True)
    assert (
        main(
            [
                "trace",
                "--run-dir",
                str(records.path),
                "--attempt",
                "A0",
                "--step",
                "3",
                "--include-uncommitted",
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == page


def test_cli_http_event_request_filter_is_identical(history, capsys):
    root, records = history
    args = [
        "trace",
        "--run-dir",
        str(records.path),
        "--kind",
        "events",
        "--attempt",
        "A0",
        "--step",
        "2",
        "--request",
        "rollout-1",
        "--json",
    ]
    assert main(args) == 0
    cli = json.loads(capsys.readouterr().out)
    with TestClient(create_app(root), base_url="http://127.0.0.1") as client:
        web = client.get(
            "/api/runs/sample-run/events",
            params={
                "attempt": "A0",
                "step_num": 2,
                "request_id": "rollout-1",
                "snapshot_id": cli["snapshot_id"],
            },
        ).json()
    assert {k: v for k, v in web.items() if k != "events"} == cli
    assert [row["event"] for row in cli["records"]] == ["stage_enter", "stage_exit"]


def test_diagnostic_snapshot_stays_uncommitted_after_later_commit(tmp_path):
    records = RecordStore.create(tmp_path / "run", run_id="run")
    records.begin_attempt("A0")
    records.prepare_step("A0", 1, samples=[{"group_id": "G", "sample_id": "S"}], metrics={})
    snapshot = records.snapshot()
    records.commit_step("A0", 1)
    old = records.query(attempt="A0", include_uncommitted=True, snapshot_id=snapshot)["records"][0]
    assert old["validity"] == "uncommitted" and old["committed_seq"] is None
    assert records.query()["records"][0]["validity"] == "current"


def test_pages_survive_index_rebuild_and_append_without_mixing(history):
    _, records = history
    query = TraceQuery(records.path)
    first = query.page(attempt="all", limit=2, include_uncommitted=True)
    records.rebuild_index()
    records.begin_attempt("A2", source_checkpoint=CheckpointRef("C2", "A1", 2))
    records.prepare_step("A2", 3, samples=[{"group_id": "new", "sample_id": "new"}], metrics={})
    records.commit_step("A2", 3)
    all_rows = list(first["records"])
    cursor = first["next_cursor"]
    while cursor:
        page = query.page(attempt="all", limit=2, cursor=cursor, include_uncommitted=True)
        assert page["snapshot_id"] == first["snapshot_id"]
        all_rows.extend(page["records"])
        cursor = page["next_cursor"]
    assert len(all_rows) == 8
    assert not any(row["attempt_id"] == "A2" for row in all_rows)
    with pytest.raises(ValueError, match="different query"):
        query.page(attempt="all", cursor=first["next_cursor"])
    assert query.page(attempt="unknown")["missing_reason"] == "attempt_not_found"


def test_query_does_not_import_model_or_ray_runtime(history):
    _, records = history
    program = 'import json,sys; from nano_verl.query import TraceQuery; q=TraceQuery(sys.argv[1]); print(len(q.page()["records"])); assert "torch" not in sys.modules and "ray" not in sys.modules'
    result = subprocess.run(
        [sys.executable, "-c", program, str(records.path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "4"
