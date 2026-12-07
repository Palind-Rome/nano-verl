"""Real local subprocess + Ray/Gloo lifecycle; no mocked Worker or process success."""

import json
import time

import pytest

from nano_verl.application import Application
from nano_verl.checkpoint_store import CheckpointStore
from nano_verl.query import ArchiveQuery, export_run
from nano_verl.record_store import RecordStore
from nano_verl.supervisor import ProcessIdentity

pytestmark = pytest.mark.integration


def config(**updates):
    return {
        "model": {"kind": "tiny", "hidden_size": 8},
        "world_size": 2,
        "device": "cpu",
        "prompts_per_step": 2,
        "group_size": 2,
        "max_new_tokens": 3,
        "steps": 2,
        "checkpoint_every": 1,
        **updates,
    }


@pytest.fixture
def app(tmp_path):
    service = Application(tmp_path / "runs")
    yield service
    for run in service.list_runs():
        if not run.get("attempt_id"):
            continue
        supervisor = service._supervisor(service.path(run["run_id"]), run["attempt_id"])
        if supervisor and supervisor.read()["state"] != "finished":
            supervisor.finish("failed", "test teardown after assertion failure")
            supervisor.wait(40)


def assert_clean(app, run, state):
    status = app.wait(run, 240)
    assert status["state"] == state, status
    assert status["cleanup_status"] == "succeeded", status
    path = app.path(run)
    supervisor = app._supervisor(path, status["attempt_id"])
    value = supervisor.read()
    assert not (supervisor.path.parent / "occupied.json").exists()
    assert all(
        ProcessIdentity(**p["identity"]).status() == "exited" for p in value["processes"].values()
    )
    assert ProcessIdentity(**value["controller"]).status() == "exited"
    return status


def observe_failed_attempt(app, run, fault_clock):
    # These are observations by this pytest process, on one monotonic clock.
    deadline = time.monotonic() + 240
    while not app.status(run).get("error"):
        if time.monotonic() >= deadline:
            pytest.fail(f"{run} did not report a fault")
        time.sleep(0.05)
    fault_clock("t_detect")
    failed = assert_clean(app, run, "failed")
    fault_clock("t_clean")
    return failed


def test_real_training_rolls_back_to_c5_without_deleting_a0_step6(
    app, tmp_path, fault_clock, request
):
    training = config(steps=15, checkpoint_every=5)
    first = app.start(
        training,
        run_id="lineage",
        fault_plan={"kind": "stale_ack", "step": 7, "rank": 1},
    )
    request.node.user_properties.extend(
        [("run_id", first["run_id"]), ("attempt_id", first["attempt_id"])]
    )
    failed = observe_failed_attempt(app, "lineage", fault_clock)
    assert failed["completed_step"] == 6
    records = RecordStore(app.path("lineage"))
    old = records.query(attempt=first["attempt_id"], step_num=6)["records"]
    assert len(old) == 4
    assert records.query(step_num=7)["missing_reason"] == "step_uncommitted"
    before = {p: p.read_bytes() for p in records.journal_paths()}
    plan = app.preflight_resume("lineage", steps=15)
    assert plan["valid"] and plan["recoverable_step"] == 5 and plan["replay_from"] == 6
    with pytest.raises(ValueError, match="confirmation"):
        app.resume("lineage", steps=15, confirmed=True)
    second = app.resume(
        "lineage", steps=15, confirmed=True, confirmation_token=plan["confirmation_token"]
    )
    request.node.user_properties.append(("recovered_attempt_id", second["attempt_id"]))
    assert second["attempt_id"] != first["attempt_id"]
    done = assert_clean(app, "lineage", "completed")
    assert done["completed_step"] == 15 and done["dropped_events"] == 0
    for path, raw in before.items():
        assert path.read_bytes().startswith(raw)
    historical = records.query(attempt=first["attempt_id"], step_num=6)["records"]
    assert [{k: v for k, v in row.items() if k != "validity"} for row in historical] == [
        {k: v for k, v in row.items() if k != "validity"} for row in old
    ]
    assert {r["validity"] for r in historical} == {"historical"}
    current = records.query()["records"]
    assert [(r["step_num"], r["attempt_id"]) for r in current] == [
        (step, first["attempt_id"] if step <= 5 else second["attempt_id"])
        for step in range(1, 16)
        for _ in range(4)
    ]
    for row in current:
        assert len(row["token_ids"]) == len(row["response_mask"]) == len(row["old_logprob"])
        assert row["sampling_version"] == row["step_num"] - 1
        assert row["record_status"] == "complete"
    commits = [p for p in records.iter_snapshot() if p["kind"] == "step_committed"]
    assert all(len(p["evidence"]["acknowledgements"]) == 2 for p in commits)

    snapshot = records.snapshot()
    failed_events = records.query(
        "events", attempt=first["attempt_id"], step_num=7, snapshot_id=snapshot
    )
    assert any(
        row.get("event") == "ack_rejected"
        and row["details"]["ack"]["rank"] == 1
        and row["details"]["reason"] == "unexpected attempt_id"
        for row in failed_events["records"]
    )
    assert any(
        row.get("event") == "fail" and row["details"]["stage"] == "update"
        for row in failed_events["records"]
    )
    current_six = records.query(step_num=6, snapshot_id=snapshot)
    archive_path = tmp_path / "lineage.zip"
    assert export_run(records.path, archive_path, snapshot_id=snapshot)["snapshot_id"] == snapshot
    detached = tmp_path / "detached-run"
    records.path.rename(detached)
    try:
        offline = ArchiveQuery(archive_path)
        assert offline.page(step_num=6) == current_six
        replayed = offline.page(attempt=second["attempt_id"], step_num=6)["records"]
        assert replayed == current_six["records"]
        assert offline.page(attempt=first["attempt_id"], step_num=6)["records"] == historical
        assert offline.page("events", attempt=first["attempt_id"], step_num=7) == failed_events
    finally:
        detached.rename(records.path)

    control = app.start(training, run_id="lineage-control")
    request.node.user_properties.extend(
        [("control_run_id", control["run_id"]), ("control_attempt_id", control["attempt_id"])]
    )
    uninterrupted = assert_clean(app, "lineage-control", "completed")
    assert uninterrupted["completed_step"] == 15
    metrics = app.query(
        "lineage-control", "metrics", attempt="all", snapshot_id=uninterrupted["snapshot_id"]
    )["records"]
    assert [(r["step_num"], r["attempt_id"]) for r in metrics] == [
        (step, control["attempt_id"]) for step in range(1, 16)
    ]
    archive_path = tmp_path / "lineage-control.zip"
    export_run(app.path("lineage-control"), archive_path, snapshot_id=uninterrupted["snapshot_id"])
    assert ArchiveQuery(archive_path).page("metrics")["records"] == metrics


def test_partial_save_preserves_c5_while_control_publishes_c6(app, fault_clock, request):
    training = config(steps=6, checkpoint_every=1)
    started = app.start(
        training, run_id="partial-save", fault_plan={"kind": "partial_save", "step": 6, "rank": 0}
    )
    request.node.user_properties.extend(
        [("run_id", started["run_id"]), ("attempt_id", started["attempt_id"])]
    )
    failed = observe_failed_attempt(app, "partial-save", fault_clock)
    assert failed["completed_step"] == 6
    assert "after Rank 0 state" in failed["error"]
    store = CheckpointStore(app.path("partial-save"))
    assert [item["step_num"] for item in store.discover()] == list(range(6))
    assert store.latest()["step_num"] == 5
    plan = app.preflight_resume("partial-save", steps=7)
    assert plan["valid"] and plan["recoverable_step"] == 5 and plan["replay_from"] == 6
    events = app.query("partial-save", "events", attempt=started["attempt_id"], step_num=6)
    assert any(
        row.get("event") == "fail" and row["details"]["stage"] == "checkpoint"
        for row in events["records"]
    )
    assert not any(row.get("event") == "checkpoint_published" for row in events["records"])

    control = app.start(training, run_id="save-control")
    request.node.user_properties.extend(
        [("control_run_id", control["run_id"]), ("control_attempt_id", control["attempt_id"])]
    )
    assert assert_clean(app, "save-control", "completed")["completed_step"] == 6
    store = CheckpointStore(app.path("save-control"))
    assert [item["step_num"] for item in store.discover()] == list(range(7))
    latest = store.latest()
    assert latest["source_attempt_id"] == control["attempt_id"] and latest["step_num"] == 6


def test_stop_ack_is_fast_idempotent_and_cleanup_gates_new_attempt(app):
    started = app.start(config(), run_id="stop")
    begin = time.perf_counter()
    first = app.stop("stop", attempt_id=started["attempt_id"])
    assert time.perf_counter() - begin < 2
    assert first["state"] == "stopping"
    assert app.stop("stop")["state"] == "stopping"
    with pytest.raises(RuntimeError, match="active|cleanup"):
        app.start(config(), run_id="blocked")
    stopped = assert_clean(app, "stop", "stopped")
    assert stopped["step"] == 0
    plan = app.preflight_resume("stop", steps=2)
    assert plan["recoverable_step"] == 0
    app.resume("stop", steps=2, confirmed=True, confirmation_token=plan["confirmation_token"])
    with pytest.raises(ValueError, match="stale Attempt"):
        app.stop("stop", attempt_id=started["attempt_id"])
    assert assert_clean(app, "stop", "completed")["step"] == 2
    assert not app.path("blocked", must_exist=False).exists()


@pytest.mark.parametrize("fault", ["controller_exit", "actor_create_failure", "disk_full"])
def test_real_failure_paths_release_only_registered_resources(app, fault):
    app.start(config(), run_id="fault", fault_plan={"kind": fault, "step": 1})
    status = assert_clean(app, "fault", "failed")
    checkpoints = CheckpointStore(app.path("fault")).discover()
    if fault == "actor_create_failure":
        assert not checkpoints
    else:
        assert [item["step_num"] for item in checkpoints] == [0]
    if fault == "disk_full":
        assert status["step"] == 1
        assert (
            "ENOSPC" in status["error"]
            or "No space" in status["error"]
            or "Errno 28" in status["error"]
        )
    if fault == "controller_exit":
        assert status["step"] == 0
        assert "controller_exited" in status["error"]
        assert status["timing"]["t_clean"] - status["timing"]["t_detect"] < 30


def test_cli_uses_same_status_and_explicit_resume_confirmation(app, capsys):
    from nano_verl.cli import main

    app.start(config(steps=1), run_id="cli")
    status = assert_clean(app, "cli", "completed")
    directory = str(app.path("cli"))
    assert main(["status", "--run-dir", directory]) == 0
    assert json.loads(capsys.readouterr().out)["attempt_id"] == status["attempt_id"]
    assert main(["resume", "--run-dir", directory, "--steps", "2"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["valid"]
    assert app.status("cli")["attempt_id"] == status["attempt_id"]
    assert main(["trace", "--run-dir", directory, "--step", "1", "--json"]) == 0
    page = json.loads(capsys.readouterr().out)
    assert page == app.trace("cli", step_num=1)


def test_reward_derivation_creates_an_independent_real_run(app):
    app.start(config(steps=1), run_id="baseline")
    assert_clean(app, "baseline", "completed")
    baseline = app.path("baseline")
    journal = {path: path.read_bytes() for path in RecordStore(baseline).journal_paths()}
    snapshot = RecordStore(baseline).snapshot()
    config_before = (baseline / "config.json").read_bytes()

    draft = app.derive(
        "baseline", {"reward_rule": "exact_match"}, description="compare reward rules"
    )
    assert draft["baseline_run_id"] == "baseline"
    assert draft["changes"] == [
        {"field": "reward_rule", "before": "numeric_answer", "after": "exact_match"}
    ]
    app.start(draft["config"], run_id="variant", provenance=draft)
    assert_clean(app, "variant", "completed")

    assert app.status("baseline")["state"] == "completed"
    assert RecordStore(baseline).snapshot() == snapshot
    assert {path: path.read_bytes() for path in RecordStore(baseline).journal_paths()} == journal
    assert (baseline / "config.json").read_bytes() == config_before
    provenance = json.loads((app.path("variant") / "run.json").read_text())["provenance"]
    assert provenance["baseline_run_id"] == "baseline"
    assert provenance["changes"] == draft["changes"]
    variant = json.loads((app.path("variant") / "config.json").read_text())
    assert variant["reward_rule"] == "exact_match"
