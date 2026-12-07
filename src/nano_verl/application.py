"""Shared local commands and queries for CLI and Web; training runs independently."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from nano_verl.checkpoint_store import CheckpointStore
from nano_verl.config import TrainConfig
from nano_verl.derivation import derive_configuration, resume_configuration
from nano_verl.faults import validate_fault
from nano_verl.inputs import code_hash, digest, validate_inputs
from nano_verl.lifecycle_io import file_lock, write_json
from nano_verl.record_store import CheckpointRef, RecordStore
from nano_verl.storage import RUN_ID
from nano_verl.supervisor import ProcessIdentity, Supervisor

TERMINAL = {"completed", "stopped", "failed"}


class Application:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.processes = {}

    def path(self, run_id, *, must_exist=True):
        if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
            raise ValueError("invalid run_id")
        path = self.root / run_id
        if path.is_symlink() or path.resolve().parent != self.root:
            raise ValueError("run must be a direct local directory")
        if must_exist and not path.is_dir():
            raise FileNotFoundError("Run not found")
        return path

    def validate(self, config):
        cfg = config if isinstance(config, TrainConfig) else TrainConfig.from_dict(config)
        result = validate_inputs(cfg)
        return {k: v for k, v in result.items() if k != "dataset"}

    def _supervisor(self, path, attempt_id):
        registry = path / "attempts" / attempt_id / "supervisor.json"
        if not registry.is_file() or registry.is_symlink():
            return None
        data = json.loads(registry.read_text())
        return Supervisor(registry, data["nonce"])

    def status(self, run_id):
        path = self.path(run_id)
        if not (path / RecordStore.HEADER).is_file():
            value = (
                json.loads((path / "status.json").read_text())
                if (path / "status.json").is_file()
                else {}
            )
            return {
                **value,
                "run_id": run_id,
                "legacy": True,
                "state": "legacy_read_only",
                "cleanup_status": "unknown",
                "error": "Legacy schema: records may be exported, but training/resume require a new Run",
            }
        records = RecordStore(path)
        summary = records.summary()
        value = (
            json.loads((path / "status.json").read_text())
            if (path / "status.json").is_file()
            else {}
        )
        result = {
            **value,
            "run_id": run_id,
            "attempt_id": summary["attempt_id"],
            "step": summary["completed_step"],
            "completed_step": summary["completed_step"],
            "record_schema": 2,
            "snapshot_id": summary["snapshot_id"],
            "source_checkpoint": summary["source_checkpoint"],
            "record_warnings": summary["warnings"],
        }
        attempt = summary["attempt_id"]
        if not attempt:
            return result
        supervisor = self._supervisor(path, attempt)
        if supervisor:
            state = supervisor.read()
            result.update(
                cleanup_status=state["cleanup_status"],
                supervisor_state=state["state"],
                cleanup_outcomes=state.get("outcomes", {}),
                timing=state.get("timing", {}),
            )
            if state["state"] == "finished":
                result.update(
                    state=state["result"],
                    error=state.get("reason") or value.get("error"),
                    phase="idle" if state["result"] != "failed" else "failed",
                )
                failure = state.get("failure") or {}
                if state["result"] == "failed":
                    result["failure_stage"] = (
                        failure.get("stage")
                        or result.get("failure_stage")
                        or (state["phase"] if state.get("reason") else "cleanup")
                    )
                    if failure.get("rank") is not None:
                        result["failure_rank"] = failure["rank"]
            elif state.get("watcher") and ProcessIdentity(**state["watcher"]).status() != "running":
                result.update(
                    state="failed",
                    phase="failed",
                    cleanup_status="failed",
                    failure_stage="cleanup",
                    error="Supervisor exited without cleanup confirmation",
                )
            elif (
                not state.get("watcher")
                and ProcessIdentity(**state["controller"]).status() != "running"
            ):
                result.update(
                    state="failed",
                    phase="failed",
                    cleanup_status="failed",
                    failure_stage="launching",
                    error="Controller exited before Supervisor became ready; occupancy retained",
                )
        else:
            launch = path / "attempts" / attempt / "launch.json"
            if launch.is_file():
                plan = json.loads(launch.read_text())
                descriptor = plan.get("controller")
                if descriptor and ProcessIdentity(**descriptor).status() == "exited":
                    result.update(
                        state="failed",
                        phase="failed",
                        cleanup_status="succeeded",
                        error="Controller exited before Supervisor startup",
                    )
                elif descriptor is None and time.time() > plan.get("launch_deadline", float("inf")):
                    result.update(
                        state="failed",
                        phase="failed",
                        cleanup_status="succeeded",
                        error="Launch identity was never acknowledged; no runtime was admitted",
                    )
        if (path / "attempts" / attempt / "stop.request").exists() and result.get(
            "state"
        ) not in TERMINAL:
            result["state"] = "stopping"
        return result

    def list_runs(self):
        result = []
        for path in self.root.iterdir():
            if not path.is_dir() or path.is_symlink() or not RUN_ID.fullmatch(path.name):
                continue
            try:
                result.append(self.status(path.name))
            except (ValueError, OSError) as error:
                result.append({"run_id": path.name, "state": "invalid", "error": str(error)})
        return sorted(result, key=lambda v: str(v.get("created_at", "")), reverse=True)

    def command_blocker(self):
        for run in self.list_runs():
            if run.get("legacy"):
                continue
            if run.get("state") in {"queued", "running", "stopping", "finishing"}:
                return f"Run {run['run_id']} is still active"
            if run.get("cleanup_status") in {"pending", "failed"}:
                return f"Run {run['run_id']} has unconfirmed cleanup"
            path = self.path(run["run_id"])
            attempts = path / "attempts"
            if attempts.is_symlink():
                return f"Run {run['run_id']} has an unsafe attempts directory"
            if attempts.is_dir():
                for attempt in attempts.iterdir():
                    if attempt.is_symlink() or (attempt / "occupied.json").exists():
                        return f"Run {run['run_id']} has unconfirmed cleanup"
        return None

    def _require_idle(self):
        blocker = self.command_blocker()
        if blocker:
            raise RuntimeError(blocker)

    def _reconcile_records(self, run_id):
        status = self.status(run_id)
        if status.get("state") in TERMINAL and status.get("cleanup_status") == "succeeded":
            records = RecordStore(self.path(run_id))
            row = records.query("attempts", attempt=status["attempt_id"])["records"][0]
            if row["state"] == "open":
                records.finish_attempt(
                    status["attempt_id"], status["state"], reason=status.get("error")
                )
        return status

    def _launch(self, path, cfg, metadata, *, checkpoint=None, fault_plan=None):
        records = RecordStore(path)
        attempt_id = "a-" + uuid.uuid4().hex[:20]
        source = (
            CheckpointRef(
                checkpoint["checkpoint_id"], checkpoint["source_attempt_id"], checkpoint["step_num"]
            )
            if checkpoint
            else None
        )
        records.begin_attempt(
            attempt_id,
            source_checkpoint=source,
            metadata={"code_hash": metadata["code_hash"], "fault_plan": fault_plan},
        )
        folder = path / "attempts" / attempt_id
        folder.mkdir(parents=True)
        plan = {
            "schema_version": 2,
            "run_id": records.run_id,
            "attempt_id": attempt_id,
            "config": cfg.to_dict(),
            "metadata": metadata,
            "checkpoint": checkpoint,
            "fault_plan": fault_plan,
            "controller": None,
            "launch_deadline": time.time() + 15,
        }
        write_json(folder / "launch.json", plan)
        previous = (
            json.loads((path / "status.json").read_text())
            if (path / "status.json").exists()
            else {}
        )
        status = {
            "run_id": records.run_id,
            "attempt_id": attempt_id,
            "state": "queued",
            "detailed_tracing": cfg.detailed_tracing,
            "phase": "launching",
            "step": checkpoint["step_num"] if checkpoint else 0,
            "total_steps": cfg.steps,
            "cleanup_status": "pending",
            "checkpoint_id": checkpoint["checkpoint_id"] if checkpoint else None,
            "checkpoint_step": checkpoint["step_num"] if checkpoint else None,
            "created_at": previous.get("created_at", time.time()),
            "updated_at": time.time(),
            "error": None,
        }
        write_json(path / "status.json", status)
        env = os.environ.copy()
        env.update(
            RAY_ENABLE_UV_RUN_RUNTIME_ENV="0",
            RAY_USAGE_STATS_ENABLED="0",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        if cfg.device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        process = None
        try:
            with (folder / "controller.log").open("ab") as log:
                process = subprocess.Popen(
                    [sys.executable, "-m", "nano_verl.controller", str(path), attempt_id],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                )
            plan["controller"] = vars(ProcessIdentity.capture(process.pid))
            write_json(folder / "launch.json", plan)
            self.processes[records.run_id] = process
            threading.Thread(target=process.wait, daemon=True).start()
        except Exception as error:
            # The identity acknowledgement may have reached the child before
            # its fsync reported failure. Reap it and honor any Supervisor marker.
            if process is not None and process.poll() is None:
                process.kill()
                process.wait(timeout=10)
            occupied = (folder / "occupied.json").exists()
            if not occupied:
                records.finish_attempt(attempt_id, "failed", reason=f"launch failed: {error}")
            status.update(
                state="failed",
                phase="failed",
                cleanup_status="pending" if occupied else "succeeded",
                error=str(error),
                failure_stage="launching",
            )
            write_json(path / "status.json", status)
            raise
        return {
            "run_id": records.run_id,
            "attempt_id": attempt_id,
            "state": "queued",
            "pid": process.pid,
        }

    def start(self, config, *, run_id=None, provenance=None, fault_plan=None):
        cfg = config if isinstance(config, TrainConfig) else TrainConfig.from_dict(config)
        prepared = validate_inputs(cfg)
        fault_plan = validate_fault(fault_plan, cfg)
        run_id = run_id or "run-" + uuid.uuid4().hex[:12]
        with file_lock(self.root / ".commands.lock"):
            self._require_idle()
            prepared = validate_inputs(cfg)
            path = self.path(run_id, must_exist=False)
            records = RecordStore.create(path, run_id=run_id)
            write_json(path / "config.json", cfg.to_dict())
            write_json(
                path / "run.json",
                {
                    "schema_version": 2,
                    "run_id": run_id,
                    "provenance": provenance or {},
                    "initial_metadata": prepared["metadata"],
                },
            )
            return self._launch(records.path, cfg, prepared["metadata"], fault_plan=fault_plan)

    def stop(self, run_id, *, attempt_id=None):
        with file_lock(self.root / ".commands.lock"):
            status = self.status(run_id)
            if status.get("legacy"):
                raise ValueError("legacy Run is read-only")
            if attempt_id is not None and attempt_id != status["attempt_id"]:
                raise ValueError("stale Attempt stop request")
            if status.get("state") in TERMINAL:
                return status
            path = self.path(run_id)
            marker = path / "attempts" / status["attempt_id"] / "stop.request"
            if not marker.exists():
                write_json(
                    marker,
                    {"run_id": run_id, "attempt_id": status["attempt_id"], "time": time.time()},
                )
                RecordStore(path).append_event(
                    status["attempt_id"], "stop_requested", details={"time": time.time()}
                )
            return {**status, "state": "stopping", "stop_requested": True}

    def _plan(self, run_id, checkpoint_id, steps, max_minutes=None, *, blocker=None):
        status = self.status(run_id)
        if status.get("legacy"):
            raise ValueError("legacy Run is read-only")
        path = self.path(run_id)
        saved = json.loads((path / "config.json").read_text())
        updates = {"steps": steps}
        if max_minutes is not None:
            updates["max_minutes"] = max_minutes
        config = resume_configuration(saved, updates)
        prepared = validate_inputs(config)
        store = CheckpointStore(path)
        if checkpoint_id is None:
            checkpoint_id = store.latest()["checkpoint_id"]
        cleanup = status.get("cleanup_status", "pending")
        if (
            cleanup == "succeeded"
            and (path / "attempts" / status["attempt_id"] / "occupied.json").exists()
        ):
            cleanup = "pending"
        result = store.preflight(
            checkpoint_id,
            expected=prepared["metadata"],
            world_size=config.world_size,
            target_steps=config.steps,
            cleanup_status=cleanup,
        )
        result.update(
            run_id=run_id,
            completed_step=status["completed_step"],
            cleanup_status=cleanup,
            previous_attempt_id=status["attempt_id"],
            config=config.to_dict(),
        )
        if result["valid"]:
            source = RecordStore(path).query("attempts", attempt=result["source_attempt_id"])[
                "records"
            ]
            if not source:
                result["errors"].append(
                    {
                        "field": "source_attempt_id",
                        "message": "checkpoint source not in Run history",
                    }
                )
        if blocker and cleanup == "succeeded":
            result["errors"].append({"field": "cleanup_status", "message": blocker})
        result["valid"] = not result["errors"]
        result["confirmation_token"] = digest(
            {
                k: result.get(k)
                for k in [
                    "run_id",
                    "checkpoint_id",
                    "fingerprint",
                    "previous_attempt_id",
                    "completed_step",
                    "config",
                    "valid",
                ]
            }
        )
        return result, prepared

    def preflight_resume(self, run_id, *, steps, checkpoint_id=None, max_minutes=None):
        with file_lock(self.root / ".commands.lock"):
            self._reconcile_records(run_id)
            return self._plan(
                run_id, checkpoint_id, steps, max_minutes, blocker=self.command_blocker()
            )[0]

    def resume(
        self,
        run_id,
        *,
        steps,
        checkpoint_id=None,
        max_minutes=None,
        confirmed=False,
        confirmation_token=None,
    ):
        if confirmed is not True:
            raise ValueError("resume requires explicit confirmation after preflight")
        if not confirmation_token:
            raise ValueError("preflight confirmation_token is required")
        with file_lock(self.root / ".commands.lock"):
            self._reconcile_records(run_id)
            self._require_idle()
            plan, prepared = self._plan(run_id, checkpoint_id, steps, max_minutes)
            if not plan["valid"]:
                raise ValueError(json.dumps(plan["errors"], ensure_ascii=False))
            if confirmation_token != plan["confirmation_token"]:
                raise ValueError("preflight changed; inspect and confirm again")
            checkpoint = CheckpointStore(self.path(run_id)).open(plan["checkpoint_id"])
            return self._launch(
                self.path(run_id),
                TrainConfig.from_dict(plan["config"]),
                prepared["metadata"],
                checkpoint=checkpoint,
            )

    def wait(self, run_id, timeout=300):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self.status(run_id)
            if status.get("state") in TERMINAL and status.get("cleanup_status") in {
                "succeeded",
                "failed",
            }:
                return status
            time.sleep(0.05)
        raise TimeoutError("Run has not reached a confirmed terminal state")

    def derive(self, run_id, changes, *, description):
        path = self.path(run_id)
        return derive_configuration(
            json.loads((path / "config.json").read_text()),
            changes,
            baseline_run_id=run_id,
            description=description,
            code_hash=code_hash(),
        )

    def trace(self, run_id, **filters):
        return self.query(run_id, "samples", **filters)

    def query(self, run_id, kind="samples", **filters):
        from nano_verl.query import TraceQuery

        return TraceQuery(self.path(run_id)).page(kind, **filters)
