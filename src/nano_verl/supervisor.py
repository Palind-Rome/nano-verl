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
                + [
                    ProcessIdentity(**item["identity"])
                    for item in value["processes"].values()
                    if item["kind"] == "ray-host"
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

    def register_ray(self, *, address: str, namespace: str, owned=False, token_path=None):
        def update(value):
            if owned and not any(
                r["kind"] == "ray-host" and r["identity"]["pid"] == os.getpid()
                for r in value["processes"].values()
            ):
                raise SupervisorError("only the registered Ray host may claim cluster ownership")
            new = {
                "address": address,
                "namespace": namespace,
                "owned": owned,
                "token_path": token_path,
            }
            if value["ray"] is not None and value["ray"] != new:
                raise SupervisorError("Ray context cannot be replaced")
            value["ray"] = new

        self._change(update)

    def bind_records(self, run_dir):
        from nano_verl.record_store import RecordStore

        store = RecordStore(run_dir)
        state = self.read()
        if (
            store.run_id != state["run_id"]
            or not store.query("attempts", attempt=state["attempt_id"])["records"]
        ):
            raise SupervisorError("record store does not contain this Run/Attempt")
        self._change(lambda value: value.update(run_store=str(store.path)))

    def register_actor(self, name: str, actor_id: str, *, rank: int | None = None):
        def update(value):
            if not value["ray"] or value["state"] not in {"monitoring", "cleaning"}:
                raise SupervisorError("Ray context not ready for registration")
            record = {"name": name, "id": actor_id}
            if rank is not None:
                record["rank"] = rank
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

    def record_fault(self, kind: str, *, step: int, rank: int | None = None):
        def update(value):
            if value["state"] != "monitoring" or value.get("fault_injection"):
                raise SupervisorError("Attempt cannot record another fault injection")
            value["fault_injection"] = {
                "kind": kind,
                "phase": value["phase"],
                "step": step,
                "rank": rank,
                "heartbeat_seq": value["heartbeat_seq"],
            }

        self._change(update)

    def finish(self, state: str = "completed", reason: str | None = None, *, rank=None):
        if state not in {"completed", "stopped", "failed"}:
            raise SupervisorError("invalid finish state")
        if state == "failed" and (not isinstance(reason, str) or not reason.strip()):
            raise SupervisorError("failed attempt needs a reason")

        def update(value):
            request = {"state": state, "reason": reason}
            if rank is not None:
                request["rank"] = rank
            if value["state"] == "finished":
                if state == value.get("result"):
                    return
                raise SupervisorError("Attempt is already terminal")
            if value["request"] is not None and value["request"] != request:
                if state == "failed" and value["request"]["state"] == "failed":
                    additional = value.setdefault("additional_errors", [])
                    if reason not in additional and len(additional) < 16:
                        additional.append(reason)
                    return
                if (
                    state != "failed"
                    or value["request"]["state"] == "failed"
                    or value["state"] == "finished"
                ):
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
    context = supervisor.read()["ray"]
    if context and context.get("token_path"):
        os.environ.pop("RAY_AUTH_TOKEN", None)
        os.environ["RAY_AUTH_TOKEN_PATH"] = context["token_path"]
        os.environ["RAY_AUTH_MODE"] = "token"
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


def _cleanup(supervisor: Supervisor, reason: str | None, terminal: str, *, rank=None):
    started = time.monotonic()
    value = supervisor.read()
    policy = SupervisorPolicy(**value["policy"])
    marker = supervisor.path.parent / "occupied.json"
    if marker.is_symlink() or json.loads(marker.read_text()).get("nonce") != supervisor.nonce:
        raise SupervisorError("occupancy identity mismatch; refusing cleanup")

    def begin(v):
        v.update(state="cleaning", cleanup_status="pending", reason=reason)
        v["timing"]["t_detect"] = started
        if terminal == "failed":
            fault = v.get("fault_injection")
            affected = rank
            if fault and fault["phase"] == v["phase"] and fault["rank"] is not None:
                affected = fault["rank"]
            v["failure"] = {"stage": v["phase"], "rank": affected}

    def record_termination(at):
        supervisor._change(lambda v: v["timing"].setdefault("t_terminate", at))

    supervisor._change(begin)
    outcomes, term_attempts, kill_attempts, signals = {}, {}, set(), {}
    termination_sent = False
    ray_process = None
    ray_log = None
    success = False
    try:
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
            record_termination(time.monotonic())
            termination_sent = True
        while True:
            value = supervisor.read()
            # A private runtime may be halfway through startup when its owner
            # fails. Capture only descendants of the registered private host.
            hosts = [
                ProcessIdentity(**r["identity"])
                for r in value["processes"].values()
                if r["kind"] == "ray-host"
            ]
            if hosts:
                known = {r["identity"]["pid"] for r in value["processes"].values()}
                additions = {}
                for path in Path("/proc").iterdir():
                    if not path.name.isdigit() or int(path.name) in known:
                        continue
                    try:
                        identity = ProcessIdentity.capture(int(path.name))
                        if identity.uid == os.getuid() and identity.descends_from(hosts):
                            additions[f"ray-service-{identity.pid}-{identity.start_ticks}"] = {
                                "identity": asdict(identity),
                                "kind": "ray-service",
                            }
                    except (OSError, ValueError):
                        continue
                if additions:
                    value = supervisor._change(
                        lambda v, additions=additions: v["processes"].update(additions)
                    )
            resources = dict(value["processes"])
            if value["controller_owned"]:
                resources["controller"] = {"identity": value["controller"], "kind": "controller"}
            now = time.monotonic()
            helper_budget = max(
                0.1, min(10.0, policy.cleanup_timeout_s - policy.terminate_grace_s - 0.1)
            )
            if (
                ray_process is not None
                and ray_process.poll() is None
                and now - started >= helper_budget
            ):
                ray_process.kill()
                ray_process.wait(timeout=1)
                supervisor._change(
                    lambda v: v.update(
                        ray_cleanup_warning="Ray cleanup helper exceeded its bounded budget; see ray-cleanup.log"
                    )
                )
            ray_finished = ray_process is None or ray_process.poll() is not None
            for key, entry in resources.items():
                identity = ProcessIdentity(**entry["identity"])
                status = identity.status()
                requested_failure = bool(value["request"] and value["request"]["state"] == "failed")
                normal_controller = (
                    key == "controller"
                    and terminal in {"completed", "stopped"}
                    and not requested_failure
                )
                waiting_for_ray = entry["kind"] in {"ray-host", "ray-service"} and not ray_finished
                if status == "running" and not normal_controller and not waiting_for_ray:
                    sent = None
                    if key not in term_attempts:
                        status = identity.send_signal(signal.SIGTERM)
                        at = term_attempts[key] = time.monotonic()
                        sent = "sigterm"
                    elif (
                        now - term_attempts[key] >= policy.terminate_grace_s
                        and key not in kill_attempts
                    ):
                        status = identity.send_signal(signal.SIGKILL)
                        kill_attempts.add(key)
                        at = time.monotonic()
                        sent = "sigkill"
                    if sent is not None and status == "sent":
                        signals.setdefault(key, {})[sent] = at
                        if not termination_sent:
                            record_termination(at)
                            termination_sent = True
                        status = identity.status()
                outcomes[key] = status
            private_runtime = bool(hosts)
            ray_done = (
                ray_process is None or ray_process.poll() == 0 or (private_runtime and ray_finished)
            )
            if all(state == "exited" for state in outcomes.values()) and ray_done:
                success = True
                break
            if (
                ray_process is not None
                and ray_process.poll() not in (None, 0)
                and not private_runtime
            ):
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
        requested_failure = bool(v["request"] and v["request"]["state"] == "failed")
        final_terminal = "failed" if requested_failure else terminal
        final_reason = reason or (v["request"]["reason"] if requested_failure else None)
        # Registration and final release share the same lock: a late resource
        # cannot be omitted from a successful cleanup report.
        for key, resource in v["processes"].items():
            outcomes[key] = ProcessIdentity(**resource["identity"]).status()
        success = success and all(state == "exited" for state in outcomes.values())
        if success and (
            marker.is_symlink() or json.loads(marker.read_text()).get("nonce") != supervisor.nonce
        ):
            success = False
            outcomes["occupancy"] = "identity_mismatch"
        if final_terminal == "failed" and not v.get("failure"):
            v["failure"] = {"stage": v["phase"], "rank": v["request"].get("rank")}
        if not success and not final_reason:
            final_reason = "resource cleanup failed"
            v["failure"] = {"stage": "cleanup", "rank": None}
        if v.get("run_store"):
            try:
                from nano_verl.record_store import RecordStore

                records = RecordStore(v["run_store"])
                attempt = records.query("attempts", attempt=v["attempt_id"])["records"][0]
                final_state = final_terminal if success else "failed"
                records.append_event(
                    v["attempt_id"],
                    "cleanup_finished",
                    details={
                        "cleanup_status": "succeeded" if success else "failed",
                        "outcomes": outcomes,
                        "reason": final_reason,
                        "failure": v.get("failure"),
                        "timing": v["timing"],
                    },
                )
                if attempt["state"] == "open":
                    records.finish_attempt(v["attempt_id"], final_state, reason=final_reason)
                status_path = Path(v["run_store"]) / "status.json"
                status = json.loads(status_path.read_text()) if status_path.exists() else {}
                if status.get("attempt_id") not in (None, v["attempt_id"]):
                    raise SupervisorError("status belongs to a different Attempt")
                status.update(
                    state=final_state,
                    phase="idle" if success and final_state != "failed" else "failed",
                    cleanup_status="succeeded" if success else "failed",
                    error=final_reason,
                    step=records.summary()["completed_step"],
                    updated_at=time.time(),
                )
                write_json(status_path, status)
            except Exception as error:
                success = False
                outcomes["finalization"] = f"{type(error).__name__}: {error}"
        if success:
            marker.unlink()
            fsync_directory(marker.parent)
        elif final_reason is None:
            final_reason = outcomes.get("finalization", "resource cleanup failed")
            v["failure"] = {"stage": "cleanup", "rank": None}
        v.update(
            state="finished",
            result=final_terminal if success else "failed",
            reason=final_reason,
            cleanup_status="succeeded" if success else "failed",
            outcomes=outcomes,
            signals=signals,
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
            _cleanup(supervisor, request["reason"], request["state"], rank=request.get("rank"))
            return
        status = ProcessIdentity(**value["controller"]).status()
        if status != "running":
            _cleanup(supervisor, f"controller_{status}", "failed")
            return
        for resource_id, resource in value["processes"].items():
            if resource["kind"] not in {"worker", "ray-worker", "ray-host"}:
                continue
            resource_state = ProcessIdentity(**resource["identity"]).status()
            if resource_state != "running":
                rank = next(
                    (actor.get("rank") for actor in value["actors"] if actor["id"] == resource_id),
                    None,
                )
                _cleanup(
                    supervisor,
                    f"{resource['kind']}_{resource_state}:{resource_id}",
                    "failed",
                    rank=rank,
                )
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
