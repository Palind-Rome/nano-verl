"""Real-file contracts for append-only history, lineage and fixed snapshots."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from nano_verl.record_store import CheckpointRef, RecordStore, RecordStoreError


@pytest.fixture
def store(tmp_path):
    return RecordStore.create(tmp_path / "run", run_id="R1")


def sample(number=0):
    return {
        "group_id": "G1",
        "sample_id": f"S{number}",
        "reward": number % 2,
        "advantage": -1.0 if number % 2 == 0 else 1.0,
    }


def complete(store, attempt, step, count=2):
    store.prepare_step(
        attempt, step, samples=[sample(i) for i in range(count)], metrics={"loss": float(step)}
    )
    return store.commit_step(attempt, step)


def six_steps(store):
    store.begin_attempt("A0")
    for step in range(1, 7):
        complete(store, "A0", step)


def test_recovery_keeps_old_bytes_and_selects_new_step_six(store):
    six_steps(store)
    before = {p.name: p.read_bytes() for p in store.journal_paths()}
    store.append_event("A0", "failed", step_num=7, details={"rank": 1, "error": "worker exited"})
    store.finish_attempt("A0", "failed", reason="step 7 failed")
    store.begin_attempt("A1", source_checkpoint=CheckpointRef("C5", "A0", 5))
    complete(store, "A1", 6)
    page = store.query()
    assert [(r["attempt_id"], r["step_num"]) for r in page["records"]] == [
        ("A0", s) for s in range(1, 6) for _ in range(2)
    ] + [("A1", 6)] * 2
    old = store.query(attempt="A0", step_num=6)
    assert len(old["records"]) == 2
    assert {r["validity"] for r in old["records"]} == {"historical"}
    assert store.query(attempt="A0", step_num=5)["records"][0]["validity"] == "current"
    events = store.query("events", attempt="all")["records"]
    assert any(r.get("event") == "failed" and r["attempt_id"] == "A0" for r in events)
    for path in store.journal_paths():
        if path.name in before:
            assert path.read_bytes().startswith(before[path.name])


def test_uncommitted_step_is_not_visible(store):
    store.begin_attempt("A0")
    store.prepare_step("A0", 1, samples=[sample()], metrics={"loss": 1})
    page = store.query(step_num=1)
    assert page["records"] == []
    assert page["missing_reason"] == "step_uncommitted"
    store.commit_step("A0", 1)
    assert len(store.query(step_num=1)["records"]) == 1


def test_torn_tail_is_preserved_and_next_write_rolls_to_new_segment(store):
    store.begin_attempt("A0")
    store.prepare_step("A0", 1, samples=[sample()], metrics={})
    path = store.journal_paths()[-1]
    with path.open("ab") as out:
        out.write(b'{"seq":3,"payload":{"kind":"step_committed"')
        out.flush()
        os.fsync(out.fileno())
    damaged = path.read_bytes()
    reopened = RecordStore(store.path)
    page = reopened.query(step_num=1)
    assert page["records"] == []
    assert page["warnings"][0]["kind"] == "incomplete_tail"
    reopened.finish_attempt("A0", "failed", reason="interrupted write")
    assert path.read_bytes() == damaged
    assert len(reopened.journal_paths()) == 2
    assert RecordStore(store.path).query(step_num=1)["records"] == []


def test_reopen_and_rebuild_index_preserve_queries_and_snapshots(store):
    six_steps(store)
    snapshot = store.snapshot()
    original = store.query(snapshot_id=snapshot)
    before = {p.name: p.read_bytes() for p in store.journal_paths()}
    store.index_path.unlink()
    reopened = RecordStore(store.path)
    assert reopened.query(snapshot_id=snapshot) == original
    reopened.rebuild_index()
    assert reopened.query(snapshot_id=snapshot) == original
    assert {p.name: p.read_bytes() for p in reopened.journal_paths()} == before


def test_pagination_keeps_snapshot_during_appends_and_recovery(store):
    store.begin_attempt("A0")
    complete(store, "A0", 1, 3)
    first = store.query(limit=1)
    complete(store, "A0", 2, 3)
    store.finish_attempt("A0", "failed", reason="later failure")
    store.begin_attempt("A1", source_checkpoint=CheckpointRef("C1", "A0", 1))
    complete(store, "A1", 2, 3)
    records = first["records"][:]
    cursor = first["next_cursor"]
    while cursor:
        page = store.query(limit=1, cursor=cursor)
        assert page["snapshot_id"] == first["snapshot_id"]
        records.extend(page["records"])
        cursor = page["next_cursor"]
    assert [(r["attempt_id"], r["step_num"], r["sample_id"]) for r in records] == [
        ("A0", 1, f"S{i}") for i in range(3)
    ]
    assert len(store.query()["records"]) == 6


def test_snapshot_export_includes_both_attempts_and_does_not_grow(store):
    six_steps(store)
    store.finish_attempt("A0", "failed", reason="failure")
    store.begin_attempt("A1", source_checkpoint=CheckpointRef("C5", "A0", 5))
    complete(store, "A1", 6)
    snapshot = store.snapshot()
    exported = list(store.iter_snapshot(snapshot))
    complete(store, "A1", 7)
    assert list(store.iter_snapshot(snapshot)) == exported
    prepared = [e for e in exported if e["kind"] == "step_prepared" and e["step_num"] == 6]
    assert {e["attempt_id"] for e in prepared} == {"A0", "A1"}
    assert any(e["kind"] == "attempt_finished" and e["state"] == "failed" for e in exported)


def test_multi_generation_lineage_and_explicit_attempt_metadata(store):
    six_steps(store)
    store.finish_attempt("A0", "failed", reason="first")
    store.begin_attempt("A1", source_checkpoint=CheckpointRef("C4", "A0", 4))
    complete(store, "A1", 5)
    complete(store, "A1", 6)
    store.finish_attempt("A1", "stopped")
    store.begin_attempt("A2", source_checkpoint=CheckpointRef("C5-new", "A1", 5))
    complete(store, "A2", 6)
    records = store.query("metrics")["records"]
    assert [(r["step_num"], r["attempt_id"]) for r in records] == [
        (1, "A0"),
        (2, "A0"),
        (3, "A0"),
        (4, "A0"),
        (5, "A1"),
        (6, "A2"),
    ]
    attempts = store.query("attempts", attempt="all")["records"]
    assert attempts[-1]["source_checkpoint"] == {
        "checkpoint_id": "C5-new",
        "attempt_id": "A1",
        "step_num": 5,
    }


def test_same_step_never_overwrites_and_commit_is_idempotent(store):
    store.begin_attempt("A0")
    snap = complete(store, "A0", 1)
    before = [p.read_bytes() for p in store.journal_paths()]
    assert store.commit_step("A0", 1) == snap
    assert [p.read_bytes() for p in store.journal_paths()] == before
    with pytest.raises(RecordStoreError):
        store.prepare_step("A0", 1, samples=[sample()], metrics={})
    with pytest.raises(RecordStoreError):
        store.commit_step("A0", 1, evidence={"different": True})


def test_snapshot_before_commit_never_exposes_later_commit(store):
    store.begin_attempt("A0")
    store.prepare_step("A0", 1, samples=[sample()], metrics={})
    before = store.snapshot()
    store.commit_step("A0", 1)
    assert store.query(step_num=1, snapshot_id=before)["missing_reason"] == "step_uncommitted"
    assert len(store.query(step_num=1)["records"]) == 1


@pytest.mark.parametrize(
    "operation",
    [
        "duplicate-attempt",
        "second-root",
        "missing-checkpoint-step",
        "skip-step",
        "commit-before-prepare",
        "duplicate-sample",
        "identity-conflict",
    ],
)
def test_invalid_operation_does_not_append(store, operation):
    store.begin_attempt("A0")
    before = store.snapshot()
    with pytest.raises(RecordStoreError):
        if operation == "duplicate-attempt":
            store.begin_attempt("A0")
        elif operation == "second-root":
            store.begin_attempt("A1")
        elif operation == "missing-checkpoint-step":
            store.begin_attempt("A1", source_checkpoint=CheckpointRef("C5", "A0", 5))
        elif operation == "skip-step":
            complete(store, "A0", 2)
        elif operation == "commit-before-prepare":
            store.commit_step("A0", 1)
        elif operation == "duplicate-sample":
            store.prepare_step("A0", 1, samples=[sample(), sample()], metrics={})
        else:
            store.prepare_step("A0", 1, samples=[{**sample(), "attempt_id": "wrong"}], metrics={})
    assert store.snapshot() == before


def test_finished_attempt_rejects_late_commit_but_keeps_diagnostics(store):
    store.begin_attempt("A0")
    store.prepare_step("A0", 1, samples=[sample()], metrics={})
    store.finish_attempt("A0", "failed", reason="timeout")
    with pytest.raises(RecordStoreError):
        store.commit_step("A0", 1)
    store.append_event("A0", "late_ack", step_num=1, details={"rank": 1})
    assert store.query("events", attempt="A0")["records"][-1]["event"] == "late_ack"


def test_legacy_directory_is_rejected_without_modification(tmp_path):
    path = tmp_path / "legacy"
    path.mkdir()
    (path / "samples.jsonl").write_text('{"step":6,"sample_id":"old"}\n')
    original = (path / "samples.jsonl").read_bytes()
    with pytest.raises(RecordStoreError, match="schema|legacy|empty"):
        RecordStore.create(path, run_id="R1")
    with pytest.raises(RecordStoreError, match="schema|legacy"):
        RecordStore(path)
    assert (path / "samples.jsonl").read_bytes() == original


def test_complete_corrupt_line_is_not_silently_skipped(store):
    store.begin_attempt("A0")
    path = store.journal_paths()[0]
    with path.open("ab") as stream:
        stream.write(b'{"corrupt":true}\n')
    with pytest.raises(RecordStoreError, match="corrupt|invalid|fields"):
        RecordStore(store.path).query()


def test_finite_json_and_identity_validation(store):
    store.begin_attempt("A0")
    for metrics in [{"loss": float("nan")}, {"loss": float("inf")}, {1: "ambiguous"}]:
        with pytest.raises(RecordStoreError):
            store.prepare_step("A0", 1, samples=[sample()], metrics=metrics)


def test_snapshot_and_cursor_are_bound_to_store_and_query(store, tmp_path):
    store.begin_attempt("A0")
    complete(store, "A0", 1, 3)
    first = store.query(limit=1)
    other = RecordStore.create(tmp_path / "other", run_id="R2")
    with pytest.raises(RecordStoreError):
        other.query(snapshot_id=first["snapshot_id"])
    with pytest.raises(RecordStoreError):
        store.query(cursor=first["next_cursor"], group_id="other")
    with pytest.raises(RecordStoreError):
        store.query(cursor="broken")
    for limit in [0, -1, True, 1001]:
        with pytest.raises(RecordStoreError):
            store.query(limit=limit)


def test_missing_queries_are_explicit(store):
    assert store.query()["missing_reason"] == "no_attempt"
    store.begin_attempt("A0")
    assert store.query(attempt="absent")["missing_reason"] == "attempt_not_found"
    assert store.query(step_num=1)["missing_reason"] == "step_not_recorded"
    complete(store, "A0", 1)
    assert store.query(step_num=1, sample_id="absent")["missing_reason"] == "record_not_found"


def test_two_instances_serialize_real_event_appends(store):
    store.begin_attempt("A0")
    second = RecordStore(store.path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(s.append_event, "A0", "observed", details={"i": i})
            for i, s in enumerate([store, second] * 8)
        ]
        for result in futures:
            result.result(timeout=10)
    events = store.query("events", attempt="all")["records"]
    assert sorted(e["details"]["i"] for e in events if e.get("event") == "observed") == list(
        range(16)
    )
    store.index_path.unlink()
    assert store.query("events", attempt="all")["records"] == events


def test_event_request_filter_keeps_journal_order(store):
    store.begin_attempt("A0")
    store.append_event(
        "A0",
        "stage_enter",
        step_num=1,
        details={"request_id": "rollout-a", "monotonic_ns": 900, "local_seq": 1},
    )
    store.append_event(
        "A0",
        "stage_enter",
        step_num=1,
        details={"request_id": "rollout-b", "monotonic_ns": 100, "local_seq": 1},
    )
    store.append_event(
        "A0",
        "stage_exit",
        step_num=1,
        details={"request_id": "rollout-a", "monotonic_ns": 50, "local_seq": 2},
    )
    page = store.query("events", attempt="A0", request_id="rollout-a")
    assert [row["event"] for row in page["records"]] == ["stage_enter", "stage_exit"]
    assert {row["details"]["request_id"] for row in page["records"]} == {"rollout-a"}
    store.index_path.unlink()
    assert store.query("events", attempt="A0", request_id="rollout-a") == page
    with pytest.raises(RecordStoreError, match="events"):
        store.query(request_id="rollout-a")
    with pytest.raises(RecordStoreError, match="request_id"):
        store.query("events", request_id="")


def test_reopen_from_another_process(store):
    store.begin_attempt("A0")
    complete(store, "A0", 1)
    code = "import json,sys; from nano_verl.record_store import RecordStore; print(json.dumps(RecordStore(sys.argv[1]).query()))"
    result = subprocess.run(
        [sys.executable, "-c", code, str(store.path)], text=True, capture_output=True, check=True
    )
    assert json.loads(result.stdout) == store.query()


def test_corrupt_cache_is_rebuilt_without_touching_journal(store):
    six_steps(store)
    expected = store.query()
    before = [p.read_bytes() for p in store.journal_paths()]
    store.index_path.write_bytes(b"not a SQLite database")
    assert RecordStore(store.path).query() == expected
    assert [p.read_bytes() for p in store.journal_paths()] == before


def test_cursor_survives_index_rebuild_and_deferred_export(store):
    store.begin_attempt("A0")
    complete(store, "A0", 1, 4)
    page = store.query(limit=2)
    export = store.iter_snapshot(page["snapshot_id"])
    expected_export = list(store.iter_snapshot(page["snapshot_id"]))
    complete(store, "A0", 2)
    store.index_path.unlink()
    next_page = store.query(limit=2, cursor=page["next_cursor"])
    assert [r["sample_id"] for r in next_page["records"]] == ["S2", "S3"]
    assert next_page["next_cursor"] is None
    assert list(export) == expected_export


def test_attempt_state_is_evaluated_at_snapshot(store):
    store.begin_attempt("A0")
    snapshot = store.snapshot()
    store.finish_attempt("A0", "failed", reason="later failure")
    old = store.query("attempts", snapshot_id=snapshot)["records"][0]
    assert old["state"] == "open" and old["reason"] is None
    assert store.query("attempts")["records"][0]["state"] == "failed"


@pytest.mark.parametrize("reserved", ["current", "all"])
def test_reserved_attempt_ids_are_rejected(store, reserved):
    with pytest.raises(RecordStoreError, match="reserved"):
        store.begin_attempt(reserved)
    assert store.query()["missing_reason"] == "no_attempt"


@pytest.mark.parametrize(
    "source", [CheckpointRef("C5", "A0", 5), CheckpointRef("C0", "unknown", 0)]
)
def test_invalid_checkpoint_reference_does_not_create_attempt(store, source):
    store.begin_attempt("A0")
    complete(store, "A0", 1)
    store.finish_attempt("A0", "failed", reason="failed")
    before = store.snapshot()
    with pytest.raises(RecordStoreError):
        store.begin_attempt("A1", source_checkpoint=source)
    assert store.snapshot() == before
    assert len(store.query("attempts", attempt="all")["records"]) == 1


def test_generic_event_cannot_publish_a_step(store):
    store.begin_attempt("A0")
    store.prepare_step("A0", 1, samples=[sample()], metrics={})
    with pytest.raises(RecordStoreError, match="dedicated API"):
        store.append_event("A0", "step_committed", step_num=1)
    assert store.query(step_num=1)["missing_reason"] == "step_uncommitted"


def test_foreign_commit_evidence_is_rejected(store):
    store.begin_attempt("A0")
    store.prepare_step("A0", 1, samples=[sample()], metrics={})
    with pytest.raises(RecordStoreError, match="conflicting run_id"):
        store.commit_step(
            "A0",
            1,
            evidence={
                "token": {"run_id": "other", "attempt_id": "A0", "step_num": 1, "policy_version": 0}
            },
        )
    assert store.query(step_num=1)["missing_reason"] == "step_uncommitted"


def test_inherited_step_and_all_attempt_filter_explain_missing_records(store):
    store.begin_attempt("A0")
    complete(store, "A0", 1)
    store.finish_attempt("A0", "stopped")
    store.begin_attempt("A1", source_checkpoint=CheckpointRef("C1", "A0", 1))
    assert store.query(attempt="A1", step_num=1)["missing_reason"] == "step_inherited"
    assert (
        store.query(attempt="all", step_num=1, sample_id="absent")["missing_reason"]
        == "record_not_found"
    )


def test_caller_mutation_cannot_change_stored_records(store):
    store.begin_attempt("A0")
    record = {**sample(), "tokens": [1, 2, 3]}
    store.prepare_step("A0", 1, samples=[record], metrics={})
    record["tokens"].append(4)
    store.commit_step("A0", 1)
    first = store.query()["records"][0]
    first["tokens"].clear()
    assert store.query()["records"][0]["tokens"] == [1, 2, 3]


def test_checksum_detects_changed_complete_record(store):
    store.begin_attempt("A0")
    complete(store, "A0", 1)
    path = store.journal_paths()[0]
    original = path.read_bytes()
    assert b'"reward":0' in original
    path.write_bytes(original.replace(b'"reward":0', b'"reward":9', 1))
    with pytest.raises(RecordStoreError, match="checksum"):
        store.query()


def test_abrupt_writer_exit_preserves_incomplete_tail(store):
    store.begin_attempt("A0")
    path = store.journal_paths()[0]
    code = "import os,sys; f=os.open(sys.argv[1],os.O_WRONLY|os.O_APPEND); os.write(f,b'{\"seq\":2'); os.fsync(f); os._exit(91)"
    result = subprocess.run([sys.executable, "-c", code, str(path)], check=False)
    assert result.returncode == 91
    before = path.read_bytes()
    reopened = RecordStore(store.path)
    assert reopened.query()["warnings"][0]["kind"] == "incomplete_tail"
    reopened.finish_attempt("A0", "failed", reason="writer process exited")
    assert path.read_bytes() == before
    assert len(reopened.journal_paths()) == 2


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses Unix file mode permissions")
def test_real_append_permission_failure_rolls_back_cache(store):
    store.begin_attempt("A0")
    path = store.journal_paths()[0]
    before = path.read_bytes()
    snapshot = store.snapshot()
    path.chmod(0o400)
    try:
        with pytest.raises(PermissionError):
            store.append_event("A0", "must_not_appear")
        assert store.snapshot() == snapshot
        assert path.read_bytes() == before
    finally:
        path.chmod(0o600)
    store.append_event("A0", "actual_event")
    assert not any(r.get("event") == "must_not_appear" for r in store.query("events")["records"])


def test_empty_snapshot_is_valid_after_later_writes(store):
    snapshot = store.snapshot()
    store.begin_attempt("A0")
    complete(store, "A0", 1)
    assert list(store.iter_snapshot(snapshot)) == []
    assert store.query(snapshot_id=snapshot)["missing_reason"] == "no_attempt"


def test_checkpoint_id_cannot_change_source(store):
    six_steps(store)
    store.finish_attempt("A0", "failed", reason="first failure")
    store.begin_attempt("A1", source_checkpoint=CheckpointRef("C5", "A0", 5))
    store.finish_attempt("A1", "failed", reason="load failed")
    before = store.snapshot()
    with pytest.raises(RecordStoreError, match="different source"):
        store.begin_attempt("A2", source_checkpoint=CheckpointRef("C5", "A0", 4))
    assert store.snapshot() == before
    store.begin_attempt("A2", source_checkpoint=CheckpointRef("C5", "A0", 5))
    assert len(store.query()["records"]) == 10


@pytest.mark.parametrize("state", ["stopped", "completed"])
def test_uncommitted_step_cannot_be_reported_as_normal_completion(store, state):
    store.begin_attempt("A0")
    store.prepare_step("A0", 1, samples=[sample()], metrics={})
    with pytest.raises(RecordStoreError, match="uncommitted"):
        store.finish_attempt("A0", state)
    assert store.query("attempts")["records"][0]["state"] == "open"


def test_changed_run_header_cannot_reuse_an_old_index(store):
    store.begin_attempt("A0")
    complete(store, "A0", 1)
    path = store.path / "record-store.json"
    header = json.loads(path.read_text())
    header["run_id"] = "a-different-run"
    path.write_text(json.dumps(header))
    with pytest.raises(RecordStoreError, match="hash chain"):
        RecordStore(store.path).query()


def test_checkpoint_cannot_predate_the_attempt_that_produced_it(store):
    six_steps(store)
    store.finish_attempt("A0", "failed", reason="failure")
    store.begin_attempt("A1", source_checkpoint=CheckpointRef("C5", "A0", 5))
    store.finish_attempt("A1", "failed", reason="load failure")
    with pytest.raises(RecordStoreError, match="predates"):
        store.begin_attempt("A2", source_checkpoint=CheckpointRef("impossible-C4", "A1", 4))
    store.begin_attempt("A2", source_checkpoint=CheckpointRef("original-C4", "A0", 4))
    assert len(store.query()["records"]) == 8


def test_failure_target_is_scoped_to_attempt_and_snapshot(store):
    store.begin_attempt("first")
    complete(store, "first", 1)
    store.append_event("first", "ack_rejected", step_num=2, details={"reason": "bad id"})
    store.append_event("first", "fail", step_num=2, details={"stage": "update", "request_id": "r"})
    before = store.append_event("first", "fail", step_num=1, details={"stage": "update"})
    store.finish_attempt("first", "failed", reason="bad id")
    assert "failure_event" not in store.query("attempts", snapshot_id=before)["records"][0]
    store.begin_attempt("second", source_checkpoint=CheckpointRef("C1", "first", 1))
    store.finish_attempt("second", "failed", reason="no evidence")
    first, second = store.query("attempts", attempt="all")["records"]
    assert first["failure_event"]["step_num"] == 2
    assert first["failure_event"]["event"] == "ack_rejected"
    assert second["failure_event"] is None


def test_stage_failure_without_rejection(store):
    store.begin_attempt("A0")
    store.append_event("A0", "fail", step_num=1, details={"stage": "rollout", "duration_s": 1})
    store.finish_attempt("A0", "failed", reason="timeout")
    fault = store.query("attempts")["records"][0]["failure_event"]
    assert fault["details"]["stage"] == "rollout"
