"""Real independent processes; no mocked PID tables or cleanup responses."""

import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, replace

import pytest

from nano_verl.lifecycle_io import file_lock, write_json
from nano_verl.supervisor import ProcessIdentity, Supervisor, SupervisorError, SupervisorPolicy


@pytest.fixture
def processes():
    tracked = []

    def spawn(ignore_term=False):
        code = "import signal,time; "
        if ignore_term:
            code += "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        code += "print('ready',flush=True); time.sleep(60)"
        process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        assert process.stdout.readline().strip() == "ready"
        tracked.append(process)
        return process

    def start(path, **kwargs):
        result = Supervisor.start(path, run_id="R1", attempt_id="A0", **kwargs)
        tracked.append(result.process)
        return result

    yield spawn, start
    for process in reversed(tracked):
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)


def fast_policy():
    return SupervisorPolicy(
        heartbeat_timeout_s=0.3, terminate_grace_s=0.08, cleanup_timeout_s=1.5, poll_interval_s=0.01
    )


def test_controller_exit_is_detected_by_independent_process(tmp_path, processes):
    spawn, start = processes
    controller, worker = spawn(), spawn()
    supervisor = start(tmp_path, controller_pid=controller.pid)
    supervisor.register_process("worker-0", worker.pid)
    assert supervisor.process.pid != controller.pid
    fault = time.monotonic()
    controller.kill()
    controller.wait(timeout=2)
    result = supervisor.wait()
    worker.wait(timeout=3)
    assert result["result"] == "failed"
    assert result["cleanup_status"] == "succeeded"
    assert result["reason"] == "controller_exited"
    assert result["timing"]["t_detect"] - fault < 10
    assert result["timing"]["t_terminate"] - result["timing"]["t_detect"] < 2
    assert result["timing"]["t_clean"] - result["timing"]["t_terminate"] < 30
    assert not (tmp_path / "occupied.json").exists()


def test_missing_heartbeat_terminates_only_registered_processes(tmp_path, processes):
    spawn, start = processes
    controller, worker, unrelated = spawn(), spawn(), spawn()
    supervisor = start(
        tmp_path, controller_pid=controller.pid, controller_owned=True, policy=fast_policy()
    )
    supervisor.register_process("worker-0", worker.pid)
    result = supervisor.wait(timeout=5)
    assert result["reason"] == "controller_heartbeat_timeout"
    assert result["cleanup_status"] == "succeeded"
    assert controller.wait(timeout=2) < 0
    assert worker.wait(timeout=2) < 0
    assert unrelated.poll() is None


def test_phase_timeout_is_independent_of_healthy_heartbeats(tmp_path, processes):
    spawn, start = processes
    controller, worker = spawn(), spawn()
    supervisor = start(tmp_path, controller_pid=controller.pid, policy=fast_policy())
    supervisor.register_process("worker-0", worker.pid)
    deadline = time.monotonic() + 0.25
    while supervisor.read()["state"] == "monitoring":
        try:
            supervisor.heartbeat(phase="update", deadline=deadline)
        except SupervisorError:
            break
        time.sleep(0.025)
    result = supervisor.wait(timeout=5)
    assert result["reason"] == "phase_timeout:update"
    assert result["cleanup_status"] == "succeeded"
    assert controller.poll() is None  # External caller was deliberately not owned.


def test_term_resistant_worker_is_killed_after_grace(tmp_path, processes):
    spawn, start = processes
    controller, worker = spawn(), spawn(ignore_term=True)
    policy = fast_policy()
    supervisor = start(tmp_path, controller_pid=controller.pid, policy=policy)
    supervisor.register_process("worker-0", worker.pid)
    supervisor.finish("stopped")
    result = supervisor.wait(timeout=5)
    assert worker.wait(timeout=2) == -signal.SIGKILL
    assert result["timing"]["t_clean"] - result["timing"]["t_terminate"] >= policy.terminate_grace_s
    assert result["cleanup_status"] == "succeeded"


def test_wrong_birth_identity_is_not_signalled_and_occupancy_remains(tmp_path, processes):
    spawn, start = processes
    controller, unrelated = spawn(), spawn()
    supervisor = start(tmp_path, controller_pid=controller.pid, policy=fast_policy())
    supervisor.register_process("bad-registration", unrelated.pid)
    with file_lock(supervisor.path.with_suffix(".lock")):
        data = supervisor.read()
        data["processes"]["bad-registration"]["identity"]["start_ticks"] += 1
        write_json(supervisor.path, data)
    supervisor.finish("failed", "ownership test")
    result = supervisor.wait(timeout=5)
    assert result["cleanup_status"] == "failed"
    assert result["outcomes"]["bad-registration"] == "identity_mismatch"
    assert unrelated.poll() is None
    assert (tmp_path / "occupied.json").is_file()


def test_duplicate_registration_and_finish_are_idempotent(tmp_path, processes):
    spawn, start = processes
    controller, worker = spawn(), spawn()
    supervisor = start(tmp_path, controller_pid=controller.pid, policy=fast_policy())
    first = supervisor.register_process("worker-0", worker.pid)
    assert supervisor.register_process("worker-0", worker.pid) == first
    supervisor.finish("completed")
    supervisor.finish("completed")
    result = supervisor.wait(timeout=5)
    assert result["result"] == "completed"
    assert len(result["processes"]) == 1


def test_registered_identity_cannot_be_replaced(tmp_path, processes):
    spawn, start = processes
    controller, worker, unrelated = spawn(), spawn(), spawn()
    supervisor = start(tmp_path, controller_pid=controller.pid, policy=fast_policy())
    supervisor.register_process("worker-0", worker.pid)
    with pytest.raises(SupervisorError):
        supervisor.register_process("worker-0", unrelated.pid)
    supervisor.finish("stopped")
    assert supervisor.wait(timeout=5)["cleanup_status"] == "succeeded"
    assert unrelated.poll() is None


def test_pidfd_guard_refuses_current_process_and_wrong_identity():
    current = ProcessIdentity.capture(os.getpid())
    assert current.send_signal(signal.SIGTERM) == "ownership_rejected"
    assert (
        replace(current, start_ticks=current.start_ticks + 1).send_signal(signal.SIGTERM)
        == "identity_mismatch"
    )


def test_policy_defaults_and_invalid_limits():
    assert asdict(SupervisorPolicy()) == dict(
        heartbeat_timeout_s=10, terminate_grace_s=5, cleanup_timeout_s=30, poll_interval_s=0.05
    )
    for kwargs in [
        {"heartbeat_timeout_s": 0},
        {"cleanup_timeout_s": 4},
        {"poll_interval_s": float("nan")},
    ]:
        with pytest.raises(SupervisorError):
            SupervisorPolicy(**kwargs)


def test_normal_owned_controller_must_exit_before_release(tmp_path, processes):
    spawn, start = processes
    controller = spawn()
    supervisor = start(
        tmp_path, controller_pid=controller.pid, controller_owned=True, policy=fast_policy()
    )
    supervisor.finish("completed")
    time.sleep(0.1)
    assert (tmp_path / "occupied.json").exists()
    assert controller.poll() is None
    controller.terminate()
    controller.wait(timeout=2)
    assert supervisor.wait(timeout=5)["cleanup_status"] == "succeeded"


def test_supervisor_process_itself_is_not_a_resource(tmp_path, processes):
    spawn, start = processes
    controller = spawn()
    supervisor = start(tmp_path, controller_pid=controller.pid, policy=fast_policy())
    with pytest.raises(SupervisorError):
        supervisor.register_process("wrong", supervisor.process.pid)
    supervisor.finish("stopped")
    assert supervisor.wait(timeout=5)["cleanup_status"] == "succeeded"


def test_registry_nonce_change_fails_without_following_new_records(tmp_path, processes):
    spawn, start = processes
    controller = spawn()
    supervisor = start(tmp_path, controller_pid=controller.pid, policy=fast_policy())
    with file_lock(supervisor.path.with_suffix(".lock")):
        state = supervisor.read()
        state["nonce"] = "changed"
        write_json(supervisor.path, state)
    with pytest.raises(SupervisorError, match="identity changed"):
        supervisor.read()
    assert controller.poll() is None


def test_wrong_occupancy_is_not_released_or_used_to_kill(tmp_path, processes):
    spawn, start = processes
    controller, worker = spawn(), spawn()
    supervisor = start(tmp_path, controller_pid=controller.pid, policy=fast_policy())
    supervisor.register_process("worker", worker.pid)
    write_json(tmp_path / "occupied.json", {"nonce": "another-attempt"})
    supervisor.finish("failed", "test")
    result = supervisor.wait(timeout=5)
    assert result["cleanup_status"] == "failed"
    assert "occupancy" in result["reason"]
    assert worker.poll() is None
    assert (tmp_path / "occupied.json").exists()


def test_failed_ownership_does_not_prevent_cleaning_known_resources(tmp_path, processes):
    spawn, start = processes
    controller, known, unknown = spawn(), spawn(ignore_term=True), spawn()
    supervisor = start(tmp_path, controller_pid=controller.pid, policy=fast_policy())
    supervisor.register_process("known", known.pid)
    supervisor.register_process("unknown", unknown.pid)
    with file_lock(supervisor.path.with_suffix(".lock")):
        value = supervisor.read()
        value["processes"]["unknown"]["identity"]["start_ticks"] += 1
        write_json(supervisor.path, value)
    supervisor.finish("failed", "test")
    result = supervisor.wait(timeout=5)
    assert result["cleanup_status"] == "failed"
    assert known.wait(timeout=2) == -signal.SIGKILL
    assert unknown.poll() is None


def test_repeated_start_preserves_existing_registry(tmp_path, processes):
    spawn, start = processes
    controller = spawn()
    supervisor = start(tmp_path, controller_pid=controller.pid, policy=fast_policy())
    with pytest.raises(SupervisorError):
        start(tmp_path, controller_pid=controller.pid, policy=fast_policy())
    assert supervisor.read()["nonce"] == supervisor.nonce
    supervisor.finish("stopped")
    assert supervisor.wait(timeout=5)["cleanup_status"] == "succeeded"


def test_parent_and_creator_cannot_be_registered_as_resources(tmp_path, processes):
    spawn, start = processes
    controller = spawn()
    supervisor = start(tmp_path, controller_pid=controller.pid, policy=fast_policy())
    for pid in [os.getpid(), os.getppid()]:
        with pytest.raises(SupervisorError):
            supervisor.register_process("outside", pid)
    supervisor.finish("stopped")
    assert supervisor.wait(timeout=5)["cleanup_status"] == "succeeded"
