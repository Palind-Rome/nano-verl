"""Observe the course runtime faults through real Ray, Gloo and Linux processes."""

import json
import os
import signal
import subprocess
import sys
import time
import uuid

import pytest

from nano_verl.application import Application
from nano_verl.checkpoint_store import CheckpointStore
from nano_verl.record_store import RecordStore
from nano_verl.supervisor import ProcessIdentity, Supervisor

pytestmark = pytest.mark.integration
POLL_S = 0.025
CONFIG = {
    "model": {"kind": "tiny", "hidden_size": 8},
    "device": "cpu",
    "world_size": 2,
    "prompts_per_step": 2,
    "group_size": 2,
    "max_new_tokens": 3,
    "steps": 1,
    "checkpoint_every": 5,
    "seed": 42,
    "phase_timeout_s": 7,
    "timeout_seconds": 60,
}


def wait_for(read, predicate, timeout):
    deadline = time.monotonic() + timeout
    value = None
    while time.monotonic() < deadline:
        value = read()
        if predicate(value):
            return value
        time.sleep(POLL_S)
    pytest.fail(f"condition not observed within {timeout} s: {value}")


@pytest.fixture
def applications(tmp_path):
    created = []

    def create(name):
        app = Application(tmp_path / name)
        created.append(app)
        return app

    yield create

    for app in created:
        for run in app.list_runs():
            if not run.get("attempt_id"):
                continue
            supervisor = app._supervisor(app.path(run["run_id"]), run["attempt_id"])
            if supervisor:
                registry = supervisor.read()
                if registry["state"] == "monitoring":
                    supervisor.finish("failed", "isolated test teardown")
                if registry["state"] != "finished":
                    supervisor.wait(40)


def start(app, *, name, config=CONFIG, fault=None):
    launch = app.start(config, run_id=name, fault_plan=fault)
    registry = app.path(name) / "attempts" / launch["attempt_id"] / "supervisor.json"
    wait_for(registry.exists, bool, timeout=20)
    return Supervisor(registry, json.loads(registry.read_text())["nonce"])


def observe(supervisor, *, fault=False, stop=None):
    readings = dict.fromkeys(("t_fault", "t_detect", "t_terminate", "t_clean"))
    update_heartbeats = {}
    stop_ms = None
    end = time.monotonic() + 160
    while time.monotonic() < end:
        state = supervisor.read()
        now = time.monotonic_ns()
        if state["phase"] == "update" and state["state"] == "monitoring":
            update_heartbeats.setdefault(state["heartbeat_seq"], now)
        if state.get("fault_injection") and readings["t_fault"] is None:
            readings["t_fault"] = now
            if stop:
                before = time.monotonic_ns()
                acknowledgement = stop()
                stop_ms = (time.monotonic_ns() - before) / 1_000_000
                assert acknowledgement["state"] == "stopping", acknowledgement
                assert stop_ms < 2_000
        if state["state"] in {"cleaning", "finished"}:
            if (
                state["reason"]
                and (state.get("fault_injection") or {}).get("kind") != "cleanup_identity_mismatch"
            ):
                if readings["t_detect"] is None:
                    readings["t_detect"] = now
                if (
                    state["timing"].get("t_terminate") is not None
                    and readings["t_terminate"] is None
                ):
                    readings["t_terminate"] = now
            if state["state"] == "finished":
                if readings["t_detect"] is None and state["cleanup_status"] == "failed":
                    readings["t_detect"] = now
                readings["t_clean"] = now
                break
        time.sleep(POLL_S)
    else:
        pytest.fail(f"cleanup observation timed out for {supervisor.path}")

    if fault:
        assert readings["t_fault"] is not None, state
        assert readings["t_detect"] is not None, state
        assert readings["t_clean"] - readings["t_fault"] < 40_000_000_000
        if readings["t_terminate"] is not None:
            assert 0 <= readings["t_terminate"] - readings["t_detect"] <= 2_000_000_000
    return state, readings, update_heartbeats, stop_ms


def resource_status(supervisor, state, *, except_id=None):
    assert ProcessIdentity(**state["watcher"]).pid != state["controller"]["pid"]
    results = {"controller": ProcessIdentity(**state["controller"]).status()}
    for key, entry in state["processes"].items():
        if key != except_id:
            results[key] = ProcessIdentity(**entry["identity"]).status()
    assert all(value == "exited" for value in results.values()), results
    assert state["signals"].keys() <= results.keys()
    for signals in state["signals"].values():
        if "sigkill" in signals and "sigterm" in signals:
            assert signals["sigkill"] - signals["sigterm"] >= state["policy"]["terminate_grace_s"]
    if except_id is None:
        assert state["cleanup_status"] == "succeeded"
        assert not (supervisor.path.parent / "occupied.json").exists()
    else:
        assert state["cleanup_status"] == "failed"
        assert (supervisor.path.parent / "occupied.json").is_file()
    return results


def record(request, state, observations, resources, **extra):
    timing = {
        "clock": "monotonic_ns",
        "observer": f"pytest pid={os.getpid()} poll={POLL_S}s {request.node.nodeid}",
        **observations,
    }
    if any(value is None for value in observations.values()):
        timing["unobserved_reason"] = (
            "Control has no fault to detect. For cleanup identity mismatch, no signal may "
            "be sent to the unconfirmed identity, so fault termination is inapplicable."
        )
    request.node.user_properties.extend(
        [
            ("fault_timing", json.dumps(timing)),
            (
                "runtime_result",
                json.dumps(
                    {
                        "run_id": state["run_id"],
                        "attempt_id": state["attempt_id"],
                        "fault": state.get("fault_injection"),
                        "failure": state.get("failure"),
                        "reason": state["reason"],
                        "cleanup_status": state["cleanup_status"],
                        "terminal": state["result"],
                        "namespace": (state["ray"] or {}).get("namespace"),
                        "actors": state["actors"],
                        "processes": resources,
                        "process_pids": {
                            "controller": state["controller"]["pid"],
                            **{
                                key: resource["identity"]["pid"]
                                for key, resource in state["processes"].items()
                            },
                        },
                        "watcher_timing": state["timing"],
                        "watcher_signals": state.get("signals", {}),
                        **extra,
                    }
                ),
            ),
        ]
    )


def assert_no_step(app, state):
    path = app.path(state["run_id"])
    assert RecordStore(path).summary()["completed_step"] == 0
    assert not any(row["kind"] == "step_committed" for row in RecordStore(path).iter_snapshot())
    assert not any(item["step_num"] > 0 for item in CheckpointStore(path).catalog())


def test_second_actor_failure_cleans_first_and_preserves_shared_ray(applications, request):
    import ray
    from ray.util import placement_group_table

    namespace = f"nano-test-control-{uuid.uuid4().hex}"
    ray.init(
        address="local",
        num_cpus=2,
        namespace=namespace,
        include_dashboard=False,
        log_to_driver=False,
        object_store_memory=128 * 1024 * 1024,
    )

    @ray.remote(num_cpus=0, max_restarts=0)
    class Sentinel:
        def ping(self):
            return os.getpid()

    try:
        sentinel = Sentinel.remote()
        sentinel_pid = ray.get(sentinel.ping.remote(), timeout=20)
        config = {**CONFIG, "ray_address": ray.get_runtime_context().gcs_address}
        app = applications("shared")
        control = start(app, name="f01-control", config=config)
        control_state, control_times, _, _ = observe(control)
        control_resources = resource_status(control, control_state)
        assert app.status("f01-control")["completed_step"] == 1
        assert control_state["result"] == "completed" and len(control_state["actors"]) == 2
        record(request, control_state, control_times, control_resources, role="control")

        attempt = start(
            app,
            name="f01-second-actor",
            config=config,
            fault={"kind": "actor_create_failure", "step": 1, "rank": 1},
        )
        state, timing, _, _ = observe(attempt, fault=True)
        resources = resource_status(attempt, state)
        assert timing["t_terminate"] is not None
        assert timing["t_detect"] - timing["t_fault"] <= 10_000_000_000
        assert timing["t_clean"] - timing["t_detect"] <= 30_000_000_000
        assert state["result"] == "failed"
        assert state["failure"]["stage"] == "workers_initializing"
        assert state["failure"]["rank"] == 1
        assert "creating the second Actor failed" in state["reason"]
        (rank0,) = state["actors"]
        assert rank0["rank"] == 0 and resources[rank0["id"]] == "exited"
        assert state["ray"]["namespace"] != namespace and not state["ray"]["owned"]
        actor_state = ray._private.state.actors(rank0["id"])["State"]
        (placement_id,) = state["placements"]
        placement_state = placement_group_table()[placement_id]["state"]
        assert actor_state == "DEAD" and placement_state == "REMOVED"
        assert ray.get(sentinel.ping.remote(), timeout=10) == sentinel_pid
        assert_no_step(app, state)
        record(
            request,
            state,
            timing,
            resources,
            role="fault",
            shared_sentinel_alive=True,
            actor_state=actor_state,
            placement_state=placement_state,
        )
    finally:
        ray.shutdown()


@pytest.fixture(scope="module")
def private_control(tmp_path_factory):
    app = Application(tmp_path_factory.mktemp("runtime-control"))
    supervisor = start(app, name="f02-f06-control")
    state, timing, heartbeats, _ = observe(supervisor)
    resources = resource_status(supervisor, state)
    assert state["result"] == "completed"
    commits = [
        row
        for row in RecordStore(app.path(state["run_id"])).iter_snapshot()
        if row["kind"] == "step_committed"
    ]
    assert len(commits) == 1
    assert {ack["rank"] for ack in commits[0]["evidence"]["acknowledgements"]} == {0, 1}
    return state, timing, resources, heartbeats


@pytest.mark.parametrize(
    "kind", ["worker_exit", "phase_stall", "controller_exit", "cleanup_identity_mismatch"]
)
def test_runtime_fault_against_completed_control(applications, private_control, request, kind):
    control, control_timing, control_resources, _ = private_control
    record(request, control, control_timing, control_resources, role="control")
    app = applications(kind)
    name = kind.replace("_", "-")
    attempt = start(app, name=name, fault={"kind": kind, "step": 1, "rank": 1})
    state, timing, heartbeats, stop_ms = observe(
        attempt,
        fault=True,
        stop=(lambda: app.stop(name, attempt_id=attempt.read()["attempt_id"]))
        if kind == "phase_stall"
        else None,
    )
    status = app.status(name)
    assert state["result"] == status["state"] == "failed"
    assert len(state["actors"]) == 2 and len(state["placements"]) == 1
    assert state["ray"]["owned"]
    assert state["policy"]["terminate_grace_s"] == 5
    assert state["policy"]["cleanup_timeout_s"] == 30
    assert state["fault_injection"]["kind"] == kind

    if kind == "cleanup_identity_mismatch":
        suspect = "injected-unverifiable"
        resources = resource_status(attempt, state, except_id=suspect)
        assert state["outcomes"][suspect] == "identity_mismatch"
        assert suspect not in state["signals"]
        assert timing["t_clean"] - timing["t_fault"] <= 30_000_000_000
        assert status["cleanup_status"] == "failed"
        with pytest.raises(RuntimeError, match="unconfirmed cleanup"):
            app.start(CONFIG, run_id="rejected")
        assert not app.path("rejected", must_exist=False).exists()
        plan = app.preflight_resume(name, steps=2)
        assert not plan["valid"] and plan["cleanup_status"] == "failed"
        with pytest.raises(RuntimeError, match="unconfirmed cleanup"):
            app.resume(name, steps=2, confirmed=True, confirmation_token=plan["confirmation_token"])
        assert len(RecordStore(app.path(name)).query("attempts", attempt="all")["records"]) == 1
    else:
        resources = resource_status(attempt, state)
        assert timing["t_terminate"] is not None
        assert timing["t_clean"] - timing["t_detect"] <= 30_000_000_000
        assert_no_step(app, state)
        if kind == "worker_exit":
            assert timing["t_detect"] - timing["t_fault"] <= 10_000_000_000
            assert status["failure_stage"] == "update" and status["failure_rank"] == 1
            assert "exited" in state["reason"] or "ActorDiedError" in state["reason"]
        elif kind == "controller_exit":
            assert timing["t_detect"] - timing["t_fault"] <= 10_000_000_000
            assert state["reason"] == "controller_exited"
        else:
            assert (
                len([seq for seq in heartbeats if seq > state["fault_injection"]["heartbeat_seq"]])
                >= 2
            )
            phase_seconds = (timing["t_detect"] - min(heartbeats.values())) / 1_000_000_000
            assert 6.75 <= phase_seconds <= 8.5
            assert (
                "phase_timeout:update" == state["reason"]
                or "operation deadline exceeded" in state["reason"]
            )
            assert status["failure_stage"] == "update"
            assert status["failure_rank"] == 1 and stop_ms is not None

    record(
        request,
        state,
        timing,
        resources,
        role="fault",
        update_heartbeats=heartbeats,
        stop_ack_ms=stop_ms,
        completed_step=status["completed_step"],
        checkpoint_steps=[item["step_num"] for item in CheckpointStore(app.path(name)).catalog()],
        retained_occupancy=(attempt.path.parent / "occupied.json").exists(),
    )


def test_stop_acknowledges_in_two_seconds_and_saves_safe_boundary(applications, request):
    app = applications("stop")
    supervisor = start(app, name="stop", config={**CONFIG, "steps": 1000})
    wait_for(lambda: app.status("stop"), lambda s: s["completed_step"] >= 1, timeout=120)
    before = time.monotonic_ns()
    acknowledgement = app.stop("stop", attempt_id=supervisor.read()["attempt_id"])
    elapsed = (time.monotonic_ns() - before) / 1_000_000
    assert acknowledgement["state"] == "stopping" and elapsed < 2_000
    state, timing, _, _ = observe(supervisor)
    resources = resource_status(supervisor, state)
    stopped = app.status("stop")
    assert stopped["state"] == "stopped" and state["result"] == "stopped"
    step = stopped["completed_step"]
    assert 1 <= step < 1000
    store = CheckpointStore(app.path("stop"))
    assert store.latest()["step_num"] == step
    record(request, state, timing, resources, stop_ack_ms=elapsed, saved_step=step)


def test_supervisor_waits_five_seconds_before_escalating(tmp_path, request):
    code = """
import signal
import time
signal.signal(signal.SIGTERM, lambda *_: print("term", flush=True))
print("ready", flush=True)
time.sleep(120)
"""
    with subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, text=True
    ) as worker:
        try:
            assert worker.stdout.readline().strip() == "ready"
            supervisor = Supervisor.start(
                tmp_path, run_id="grace", attempt_id="A0", controller_pid=os.getpid()
            )
            supervisor.register_process("term-resistant", worker.pid)
            supervisor.finish("failed", "test termination request")
            state = supervisor.wait(timeout=32)
            assert worker.wait(timeout=2) == -signal.SIGKILL
            assert worker.stdout.readline().strip() == "term"
            signals = state["signals"]["term-resistant"]
            assert 5 <= signals["sigkill"] - signals["sigterm"] < 30
            assert state["cleanup_status"] == "succeeded"
            assert (
                ProcessIdentity(**state["processes"]["term-resistant"]["identity"]).status()
                == "exited"
            )
            request.node.user_properties.append(("termination", json.dumps(signals)))
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait(timeout=3)
