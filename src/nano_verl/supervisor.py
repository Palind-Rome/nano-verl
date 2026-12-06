"""Independent Linux process supervisor with birth-identity checked cleanup."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from nano_verl.lifecycle_io import file_lock, fsync_directory, write_json


class SupervisorError(RuntimeError):
    pass


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    start_ticks: int
    uid: int
    boot_id: str

    @classmethod
    def capture(cls, pid: int):
        if type(pid) is not int or pid <= 0:
            raise SupervisorError("invalid PID")
        proc = Path(f"/proc/{pid}")
        stat = (proc / "stat").read_text()
        fields = stat[stat.rfind(")") + 2 :].split()
        return cls(
            pid,
            int(fields[19]),
            proc.stat().st_uid,
            Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        )

    def status(self) -> str:
        try:
            current = self.capture(self.pid)
            if current != self:
                return "identity_mismatch"
            stat = Path(f"/proc/{self.pid}/stat").read_text()
            state = stat[stat.rfind(")") + 2 :].split()[0]
            return "exited" if state in {"Z", "X"} else "running"
        except FileNotFoundError:
            return "exited"
        except (PermissionError, OSError, ValueError):
            return "unverifiable"

    def send_signal(self, sig: int) -> str:
        state = self.status()
        if state != "running":
            return state
        if self.uid != os.getuid() or self.pid == os.getpid():
            return "ownership_rejected"
        try:
            descriptor = os.pidfd_open(self.pid)
            try:
                state = self.status()  # Check again after obtaining a stable kernel handle.
                if state != "running":
                    return state
                signal.pidfd_send_signal(descriptor, sig)
                return "sent"
            finally:
                os.close(descriptor)
        except ProcessLookupError:
            return "exited"
        except OSError as error:
            return f"signal_error:{error.errno}"

    def descends_from(self, roots: list[ProcessIdentity]) -> bool:
        ancestors = {identity.pid: identity for identity in roots}
        pid, seen = self.pid, set()
        while pid > 1 and pid not in seen:
            seen.add(pid)
            try:
                if pid in ancestors and ProcessIdentity.capture(pid) == ancestors[pid]:
                    return True
                stat = Path(f"/proc/{pid}/stat").read_text()
                pid = int(stat[stat.rfind(")") + 2 :].split()[1])
            except (OSError, ValueError):
                return False
        return False


@dataclass(frozen=True)
class SupervisorPolicy:
    heartbeat_timeout_s: float = 10.0
    terminate_grace_s: float = 5.0
    cleanup_timeout_s: float = 30.0
    poll_interval_s: float = 0.05

    def __post_init__(self):
        for name, value in asdict(self).items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise SupervisorError(f"{name} must be positive and finite")
        if self.cleanup_timeout_s <= self.terminate_grace_s:
            raise SupervisorError("cleanup timeout must exceed termination grace")


class Supervisor:
    """Handle to a detached watcher. Only registered process identities are signalled."""

    def __init__(self, path: str | Path, nonce: str):
        self.path = Path(path).resolve()
        self.nonce = nonce
        self.process: subprocess.Popen | None = None

    @classmethod
    def start(
        cls,
        directory: str | Path,
        *,
        run_id: str,
        attempt_id: str,
        controller_pid: int,
        controller_owned: bool = False,
        policy: SupervisorPolicy | None = None,
    ):
        directory = Path(directory).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "supervisor.json"
        if path.exists():
            raise SupervisorError("Attempt supervisor already exists")
        identity = ProcessIdentity.capture(controller_pid)
        if identity.uid != os.getuid() or identity.status() != "running":
            raise SupervisorError("controller ownership cannot be verified")
        nonce = uuid.uuid4().hex
        value = {
            "schema_version": 1,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "nonce": nonce,
            "controller": asdict(identity),
            "creator": asdict(ProcessIdentity.capture(os.getpid())),
            "controller_owned": controller_owned,
            "policy": asdict(policy or SupervisorPolicy()),
            "processes": {},
            "actors": [],
            "placements": [],
            "ray": None,
            "heartbeat_seq": 0,
            "phase": "initializing",
            "deadline": None,
            "request": None,
            "state": "starting",
            "cleanup_status": "pending",
            "reason": None,
            "outcomes": {},
            "timing": {},
        }
        with file_lock(path.with_suffix(".lock")):
            if path.exists() or (directory / "occupied.json").exists():
                raise SupervisorError("Attempt supervisor or occupancy already exists")
            write_json(path, value)
            write_json(
                directory / "occupied.json",
                {"run_id": run_id, "attempt_id": attempt_id, "nonce": nonce},
            )
        result = cls(path, nonce)
        with (directory / "supervisor.log").open("ab") as log:
            result.process = subprocess.Popen(
                [sys.executable, "-m", "nano_verl.supervisor", "watch", str(path), nonce],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            state = result.read()
            if state["state"] != "starting":
                return result
            if result.process.poll() is not None:
                raise SupervisorError(
                    f"supervisor exited during startup; see {directory / 'supervisor.log'}"
                )
            time.sleep(0.02)
        raise SupervisorError("supervisor startup timed out; occupancy retained")

    def read(self):
        if self.path.is_symlink():
            raise SupervisorError("registry cannot be a symlink")
        value = json.loads(self.path.read_text())
        if value.get("schema_version") != 1 or value.get("nonce") != self.nonce:
            raise SupervisorError("registry identity changed")
        return value

    def _change(self, update):
        with file_lock(self.path.with_suffix(".lock")):
            value = self.read()
            update(value)
            write_json(self.path, value)
            return value

    def heartbeat(self, *, phase: str = "running", deadline: float | None = None):
        if deadline is not None and (
            type(deadline) not in (float, int) or not math.isfinite(deadline)
        ):
            raise SupervisorError("invalid phase deadline")

        def update(value):
            if value["state"] not in {"starting", "monitoring"}:
                raise SupervisorError("Attempt is no longer running")
            value["heartbeat_seq"] += 1
            value["phase"], value["deadline"] = phase, deadline

        self._change(update)

    def register_process(self, resource_id: str, pid: int, *, kind: str = "worker"):
        if not isinstance(resource_id, str) or not resource_id.strip():
            raise SupervisorError("resource_id must be nonempty text")
        identity = ProcessIdentity.capture(pid)
        if identity.uid != os.getuid() or identity.status() != "running":
            raise SupervisorError("process ownership cannot be verified")

        def update(value):
            if value["state"] not in {"starting", "monitoring", "cleaning"}:
                raise SupervisorError("Attempt no longer accepts resources")
            if pid in {
                value["controller"]["pid"],
                value["creator"]["pid"],
                value.get("watcher", {}).get("pid"),
            }:
                raise SupervisorError("controller/creator/watcher cannot be registered as a worker")
            if kind == "ray-worker":
                import ray

                if (
                    pid != os.getpid()
                    or not ray.is_initialized()
                    or ray.get_runtime_context().get_actor_id() != resource_id
                ):
                    raise SupervisorError("Ray worker must register its own actor identity")
                if (
                    not value["ray"]
                    or ray.get_runtime_context().namespace != value["ray"]["namespace"]
                ):
                    raise SupervisorError("Ray worker namespace mismatch")
                if resource_id not in {item["id"] for item in value["actors"]}:
                    raise SupervisorError("Ray actor must be registered before its process")
            elif not identity.descends_from(
                [
                    ProcessIdentity(**value[k])
                    for k in ("creator", "controller", "watcher")
                    if k in value
                ]
            ):
                raise SupervisorError("process is outside this Attempt's owned process tree")
            record = {"identity": asdict(identity), "kind": kind}
            previous = value["processes"].get(resource_id)
            if previous is not None and previous != record:
                raise SupervisorError("resource identity cannot be replaced")
            value["processes"][resource_id] = record

        self._change(update)
        return identity

    def register_ray(self, *, address: str, namespace: str):
        def update(value):
            new = {"address": address, "namespace": namespace}
            if value["ray"] is not None and value["ray"] != new:
                raise SupervisorError("Ray context cannot be replaced")
            value["ray"] = new

        self._change(update)

    def register_actor(self, name: str, actor_id: str):
        def update(value):
            if not value["ray"] or value["state"] not in {"monitoring", "cleaning"}:
                raise SupervisorError("Ray context not ready for registration")
            record = {"name": name, "id": actor_id}
            if record not in value["actors"]:
                value["actors"].append(record)

        self._change(update)

    def register_placement(self, group_id: str):
        def update(value):
            if not value["ray"] or value["state"] not in {"monitoring", "cleaning"}:
                raise SupervisorError("Ray context not ready for registration")
            if group_id not in value["placements"]:
                value["placements"].append(group_id)

        self._change(update)

    def finish(self, state: str = "completed", reason: str | None = None):
        if state not in {"completed", "stopped", "failed"}:
            raise SupervisorError("invalid finish state")
        if state == "failed" and (not isinstance(reason, str) or not reason.strip()):
            raise SupervisorError("failed attempt needs a reason")

        def update(value):
            request = {"state": state, "reason": reason}
            if value["request"] is not None and value["request"] != request:
                raise SupervisorError("conflicting finish request")
            value["request"] = request

        self._change(update)

    def wait(self, timeout: float = 40):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = self.read()
            if value["state"] == "finished":
                if self.process is not None:
                    self.process.wait(timeout=max(0.1, deadline - time.monotonic()))
                return value
            watcher = value.get("watcher")
            if watcher and ProcessIdentity(**watcher).status() != "running":
                raise SupervisorError(
                    "supervisor exited without cleanup confirmation; occupancy retained"
                )
            time.sleep(0.02)
        raise TimeoutError("cleanup not confirmed before deadline")


def _ray_cleanup(supervisor: Supervisor):
    os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
    import ray
    from ray.util.placement_group import (
        PlacementGroup,
        placement_group_table,
        remove_placement_group,
    )

    value = supervisor.read()
    context = value["ray"]
    if not context:
        return
    ray.init(address=context["address"], namespace=context["namespace"], log_to_driver=False)
    try:
        for actor in value["actors"]:
            try:
                handle = ray.get_actor(actor["name"], namespace=context["namespace"])
            except ValueError:
                continue
            if handle._actor_id.hex() != actor["id"]:
                raise SupervisorError("actor identity mismatch; refusing to terminate it")
            ray.kill(handle, no_restart=True)
        for group_id in value["placements"]:
            group = PlacementGroup(ray.PlacementGroupID.from_hex(group_id))
            remove_placement_group(group)
            end = time.monotonic() + 5
            while time.monotonic() < end:
                table = placement_group_table(group)
                if not table or table.get("state") == "REMOVED":
                    break
                time.sleep(0.05)
            else:
                raise SupervisorError("placement group removal not confirmed")
    finally:
        ray.shutdown()  # This helper only connected as a client; it never owns the cluster.


def _cleanup(supervisor: Supervisor, reason: str | None, terminal: str):
    started = time.monotonic()
    value = supervisor.read()
    policy = SupervisorPolicy(**value["policy"])
    marker = supervisor.path.parent / "occupied.json"
    if marker.is_symlink() or json.loads(marker.read_text()).get("nonce") != supervisor.nonce:
        raise SupervisorError("occupancy identity mismatch; refusing cleanup")

    def begin(v):
        v.update(state="cleaning", cleanup_status="pending", reason=reason)
        v["timing"].update(t_detect=started, t_terminate=time.monotonic())

    supervisor._change(begin)
    outcomes, term_sent, kill_sent = {}, set(), set()
    ray_process = None
    ray_log = None
    if value["ray"] and (value["actors"] or value["placements"]):
        ray_log = (supervisor.path.parent / "ray-cleanup.log").open("ab")
        ray_process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "nano_verl.supervisor",
                "ray-cleanup",
                str(supervisor.path),
                supervisor.nonce,
            ],
            stdin=subprocess.DEVNULL,
            stdout=ray_log,
            stderr=ray_log,
        )
    success = False
    try:
        while True:
            value = supervisor.read()
            resources = dict(value["processes"])
            if value["controller_owned"]:
                resources["controller"] = {"identity": value["controller"], "kind": "controller"}
            now = time.monotonic()
            for key, entry in resources.items():
                identity = ProcessIdentity(**entry["identity"])
                status = identity.status()
                normal_controller = key == "controller" and terminal in {"completed", "stopped"}
                if status == "running" and not normal_controller:
                    if key not in term_sent:
                        status = identity.send_signal(signal.SIGTERM)
                        term_sent.add(key)
                    if now - started >= policy.terminate_grace_s and key not in kill_sent:
                        status = identity.send_signal(signal.SIGKILL)
                        kill_sent.add(key)
                    if status == "sent":
                        status = identity.status()
                outcomes[key] = status
            ray_done = ray_process is None or ray_process.poll() == 0
            if all(state == "exited" for state in outcomes.values()) and ray_done:
                success = True
                break
            if ray_process is not None and ray_process.poll() not in (None, 0):
                outcomes["ray"] = "cleanup_error; see ray-cleanup.log"
                break
            if not any(state == "running" for state in outcomes.values()) and ray_done:
                break
            if now - started >= policy.cleanup_timeout_s:
                if not ray_done:
                    outcomes["ray"] = "cleanup_timeout"
                break
            time.sleep(policy.poll_interval_s)
    finally:
        if ray_process is not None and ray_process.poll() is None:
            ray_process.kill()
            ray_process.wait(timeout=5)
        if ray_log is not None:
            ray_log.close()

    def end(v):
        nonlocal success
        # Registration and final release share the same lock: a late resource
        # cannot be omitted from a successful cleanup report.
        for key, resource in v["processes"].items():
            outcomes[key] = ProcessIdentity(**resource["identity"]).status()
        success = success and all(state == "exited" for state in outcomes.values())
        if success:
            owned = json.loads(marker.read_text())
            if marker.is_symlink() or owned.get("nonce") != supervisor.nonce:
                success = False
                outcomes["occupancy"] = "identity_mismatch"
            else:
                marker.unlink()
                fsync_directory(marker.parent)
        v.update(
            state="finished",
            result=terminal if success else "failed",
            cleanup_status="succeeded" if success else "failed",
            outcomes=outcomes,
        )
        v["timing"]["t_clean"] = time.monotonic()

    supervisor._change(end)


def watch(supervisor: Supervisor):
    policy = SupervisorPolicy(**supervisor.read()["policy"])
    supervisor._change(
        lambda v: v.update(state="monitoring", watcher=asdict(ProcessIdentity.capture(os.getpid())))
    )
    last_seq = supervisor.read()["heartbeat_seq"]
    last_heartbeat = time.monotonic()
    while True:
        value = supervisor.read()
        now = time.monotonic()
        if value["request"] is not None:
            request = value["request"]
            _cleanup(supervisor, request["reason"], request["state"])
            return
        status = ProcessIdentity(**value["controller"]).status()
        if status != "running":
            _cleanup(supervisor, f"controller_{status}", "failed")
            return
        if value["heartbeat_seq"] != last_seq:
            last_seq, last_heartbeat = value["heartbeat_seq"], now
        if now - last_heartbeat >= policy.heartbeat_timeout_s:
            _cleanup(supervisor, "controller_heartbeat_timeout", "failed")
            return
        if value["deadline"] is not None and now >= value["deadline"]:
            _cleanup(supervisor, f"phase_timeout:{value['phase']}", "failed")
            return
        time.sleep(policy.poll_interval_s)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["watch", "ray-cleanup"])
    parser.add_argument("registry")
    parser.add_argument("nonce")
    args = parser.parse_args()
    supervisor = Supervisor(args.registry, args.nonce)
    if args.mode == "watch":
        try:
            watch(supervisor)
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
            try:
                supervisor._change(
                    lambda v, failure=failure: v.update(
                        state="finished",
                        result="failed",
                        cleanup_status="failed",
                        reason=failure,
                    )
                )
            except Exception:
                pass  # Original exception remains in the log; occupancy is retained.
            raise
    else:
        _ray_cleanup(supervisor)


if __name__ == "__main__":
    main()
