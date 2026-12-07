"""One Attempt: synchronous updates, durable commits, supervised finalization."""

from __future__ import annotations

import argparse
import contextlib
import errno
import json
import os
import signal
import threading
import time
import uuid
from pathlib import Path

from nano_verl.checkpoint_store import CheckpointStore
from nano_verl.config import TrainConfig
from nano_verl.events import EventRecorder
from nano_verl.inputs import validate_inputs
from nano_verl.lifecycle_io import write_json
from nano_verl.protocol import AckDisposition, RequestToken, StepCommit, UpdateAck
from nano_verl.record_store import RecordStore
from nano_verl.runtime_host import start_runtime
from nano_verl.supervisor import ProcessIdentity, Supervisor, SupervisorPolicy


class RunController:
    def __init__(self, path, attempt_id):
        self.path = Path(path).resolve()
        self.folder = self.path / "attempts" / attempt_id
        self.plan = json.loads((self.folder / "launch.json").read_text())
        self.cfg = TrainConfig.from_dict(self.plan["config"])
        self.attempt_id = attempt_id
        self.records = RecordStore(self.path)
        if self.plan["attempt_id"] != attempt_id or self.plan["run_id"] != self.records.run_id:
            raise ValueError("launch identity differs from Run/Attempt")
        self.run_id = self.records.run_id
        self.supervisor = None
        self.events = EventRecorder(
            self.path, attempt_id, limit=self.cfg.event_limit, enabled=self.cfg.detailed_tracing
        )
        checkpoint = self.plan["checkpoint"]
        self.step = checkpoint["step_num"] if checkpoint else 0
        self.cursor = checkpoint["metadata"]["data_cursor"] if checkpoint else 0
        self.phase = "initializing"
        self.phase_deadline = time.monotonic() + self.cfg.init_timeout_s
        self.heartbeat_stop = threading.Event()
        self.interrupted = False
        self.swanlab = None
        self.last_saved_step = None
        self.fault = self.plan.get("fault_plan") or {}
        self.failure_reason = None
        self.failure_rank = None

    def status(self, **changes):
        status = json.loads((self.path / "status.json").read_text())
        if status["attempt_id"] != self.attempt_id:
            raise RuntimeError("status belongs to another Attempt")
        status.update(
            changes,
            updated_at=time.time(),
            dropped_events=self.events.dropped,
            event_error=self.events.last_error,
            detailed_tracing=self.cfg.detailed_tracing,
        )
        write_json(self.path / "status.json", status)

    def _heartbeat(self):
        while not self.heartbeat_stop.wait(self.cfg.heartbeat_interval_s):
            try:
                self.supervisor.heartbeat(phase=self.phase, deadline=self.phase_deadline)
            except (OSError, ValueError, RuntimeError):
                return  # Supervisor independently owns failure/cleanup reporting.

    @contextlib.contextmanager
    def stage(self, name, *, token=None, timeout=None):
        self.phase = name
        self.phase_deadline = time.monotonic() + (timeout or self.cfg.phase_timeout_s)
        self.supervisor.heartbeat(phase=name, deadline=self.phase_deadline)
        self.status(phase=name, step=self.step)
        try:
            with self.events.stage(name, token=token, step_num=self.step):
                yield
        except BaseException as error:
            # Persist the original fault before WorkerGroup teardown can terminate this process.
            self.report_failure(error)
            raise

    def report_failure(self, error):
        if self.failure_reason is not None:
            return
        self.failure_reason = f"{self.phase}: {type(error).__name__}: {error}"
        self.failure_rank = getattr(error, "rank", None)
        try:
            self.status(
                state="finishing",
                phase="cleanup",
                error=self.failure_reason,
                failure_stage=self.phase,
                failure_rank=self.failure_rank,
            )
        except Exception as diagnostic_error:
            error.add_note(f"failure status could not be recorded: {diagnostic_error}")
        self.events.emit(
            "fail",
            stage=self.phase,
            step_num=self.step,
            error=self.failure_reason,
            rank=self.failure_rank,
        )

    def fault_at(self, kind, step=None):
        return self.fault.get("kind") == kind and self.fault.get("step") == (
            self.step + 1 if step is None else step
        )

    def save(self, group):
        if self.last_saved_step == self.step:
            return
        with self.stage("checkpoint", timeout=self.cfg.save_timeout_s):

            def writer(directory):
                if self.fault_at("partial_save", self.step):
                    import ray

                    ray.get(
                        group.workers[0].save_state.remote(str(directory), self.step),
                        timeout=self.cfg.save_timeout_s,
                    )
                    raise OSError(errno.EIO, "injected F04 after Rank 0 state")
                group.save_states(directory, self.step)
                if self.fault_at("disk_full", self.step):
                    raise OSError(errno.ENOSPC, "injected F04 before manifest publication")

            manifest = CheckpointStore(self.path).publish(
                "c-" + uuid.uuid4().hex,
                source_attempt_id=self.attempt_id,
                step_num=self.step,
                world_size=self.cfg.world_size,
                metadata={**self.plan["metadata"], "data_cursor": self.cursor},
                writer=writer,
            )
            self.records.append_event(
                self.attempt_id,
                "checkpoint_published",
                step_num=self.step or None,
                details={"checkpoint_id": manifest["checkpoint_id"], "checkpoint_step": self.step},
            )
            self.last_saved_step = self.step
            self.status(checkpoint_id=manifest["checkpoint_id"], checkpoint_step=self.step)

    def _step(self, group, dataset):
        from nano_verl.training_data import (
            assign_updates,
            build_step_rows,
            capture_failure_records,
            merge_and_score,
        )
        from nano_verl.workers import GroupCallError

        started = time.perf_counter()
        token = RequestToken(
            self.run_id, self.attempt_id, self.step + 1, self.step, "rollout-" + uuid.uuid4().hex
        )
        rows = build_step_rows(
            dataset,
            self.cursor,
            token=token,
            prompts_per_step=self.cfg.prompts_per_step,
            group_size=self.cfg.group_size,
            world_size=self.cfg.world_size,
        )
        traces = None
        prepared = False
        try:
            each = len(rows) // self.cfg.world_size
            with self.stage("rollout", token=token):
                outputs = group.rollout(
                    [rows[r * each : (r + 1) * each] for r in range(self.cfg.world_size)], token
                )
            rollout_seconds = time.perf_counter() - started
            if self.fault_at("controller_exit"):
                self.supervisor.record_fault("controller_exit", step=token.step_num)
                os.kill(os.getpid(), signal.SIGKILL)
            with self.stage("reward_and_advantage", token=token):
                batch, traces = merge_and_score(
                    outputs,
                    expected_rows=rows,
                    token=token,
                    group_size=self.cfg.group_size,
                    world_size=self.cfg.world_size,
                    reward=self.cfg.reward_rule,
                )
                updates, total_tokens = assign_updates(
                    batch, traces, self.cfg.world_size, self.cfg.balance
                )
            update_token = RequestToken(
                self.run_id,
                self.attempt_id,
                token.step_num,
                self.step,
                "update-" + uuid.uuid4().hex,
            )
            commit = StepCommit(update_token, world_size=self.cfg.world_size)
            update_started = time.perf_counter()
            with self.stage("update", token=update_token):
                if self.fault_at("worker_exit"):
                    rank = self.fault["rank"]
                    self.supervisor.record_fault(
                        "worker_exit", step=update_token.step_num, rank=rank
                    )
                    group.terminate_rank(rank)
                results = group.update(updates, total_tokens, update_token)
                for result in results:
                    wire = result["ack"]
                    if self.fault_at("stale_ack") and result["rank"] == self.fault["rank"]:
                        wire = {**wire, "token": {**wire["token"], "attempt_id": "stale-attempt"}}
                    ack = UpdateAck.from_dict(wire)
                    decision = commit.receive(ack)
                    if decision.disposition != AckDisposition.ACCEPTED:
                        self.records.append_event(
                            self.attempt_id,
                            "ack_rejected",
                            step_num=token.step_num,
                            details={"ack": wire, "reason": decision.reason},
                        )
                        error = ValueError(
                            "update receipt did not confirm this Attempt: " + decision.reason
                        )
                        raise GroupCallError("update acknowledgement", ack.rank, error, results)
            metric = {
                "step": token.step_num,
                "step_num": token.step_num,
                "reward_mean": sum(r["reward"] for r in traces) / len(traces),
                "loss": sum(r["loss"] for r in results) / self.cfg.world_size,
                "grad_norm": results[0]["grad_norm"],
                "tokens": total_tokens,
                "rank_tokens": [r["tokens"] for r in results],
                "rollout_seconds": rollout_seconds,
                "update_seconds": time.perf_counter() - update_started,
                "step_seconds": time.perf_counter() - started,
                "zero_advantage_fraction": float((batch["advantages"] == 0).float().mean()),
                "worker_dropped_events": [r["dropped_events"] for r in results],
            }
            metric["tokens_per_second"] = total_tokens / max(metric["step_seconds"], 1e-9)
            with self.stage("commit", token=update_token):
                self.records.prepare_step(
                    self.attempt_id, token.step_num, samples=traces, metrics=metric
                )
                prepared = True
                self.step = commit.commit(
                    lambda evidence: self.records.commit_step(
                        self.attempt_id, token.step_num, evidence=evidence.to_dict()
                    )
                )
                self.cursor += self.cfg.prompts_per_step
            self.status(step=self.step, worker_dropped_events=metric["worker_dropped_events"])
            if self.swanlab:
                self.swanlab.log(
                    {k: v for k, v in metric.items() if isinstance(v, (int, float))}, step=self.step
                )
            print(json.dumps(metric, ensure_ascii=False), flush=True)
        except BaseException as error:
            if not prepared:
                try:
                    self.records.prepare_step(
                        self.attempt_id,
                        token.step_num,
                        samples=traces or capture_failure_records(rows, error),
                        metrics={"error": str(error), "failure_stage": self.phase},
                    )
                except Exception as capture_error:
                    error.add_note(f"failure record capture failed: {capture_error}")
            raise

    def _run_group(self, prepared):
        from nano_verl.workers import WorkerGroup

        with self.stage("ray_initializing", timeout=self.cfg.init_timeout_s):
            runtime = start_runtime(self.supervisor, self.cfg)
        context = {
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "run_dir": str(self.path),
            "metadata": prepared["metadata"],
            "supervisor_path": str(self.supervisor.path),
            "supervisor_nonce": self.supervisor.nonce,
            "ray": runtime,
            "fault_plan": self.fault,
        }
        self.phase = "workers_initializing"
        self.phase_deadline = time.monotonic() + self.cfg.init_timeout_s
        self.supervisor.heartbeat(phase=self.phase, deadline=self.phase_deadline)
        self.status(phase=self.phase)
        with WorkerGroup(self.cfg, context) as group:
            self.status(workers=group.worker_info)
            if self.plan["checkpoint"]:
                with self.stage("load", timeout=self.cfg.init_timeout_s):
                    manifest = CheckpointStore(self.path).open(
                        self.plan["checkpoint"]["checkpoint_id"]
                    )
                    if manifest["files"] != self.plan["checkpoint"]["files"]:
                        raise ValueError("checkpoint changed after preflight")
                    group.load_states(manifest)
            else:
                self.save(group)  # C0 permits recovery even if the first update fails.
            deadline = time.monotonic() + self.cfg.max_minutes * 60
            stopped = False
            while self.step < self.cfg.steps:
                if (
                    self.interrupted
                    or (self.folder / "stop.request").exists()
                    or time.monotonic() >= deadline
                ):
                    stopped = True
                    break
                self._step(group, prepared["dataset"])
                if self.step % self.cfg.checkpoint_every == 0:
                    self.save(group)
            self.save(group)
            if self.fault_at("cleanup_identity_mismatch", self.step):
                self.supervisor.record_fault("cleanup_identity_mismatch", step=self.step)

                # Use only our own watcher identity; the deliberately wrong birth
                # marker must block cleanup, never signal that PID.
                def corrupt(value):
                    identity = {
                        **value["watcher"],
                        "start_ticks": value["watcher"]["start_ticks"] + 1,
                    }
                    value["processes"]["injected-unverifiable"] = {
                        "identity": identity,
                        "kind": "fault-fixture",
                    }

                self.supervisor._change(corrupt)
            if self.swanlab:
                self.swanlab.finish()
                self.swanlab = None
            self.status(state="finishing", phase="cleanup", step=self.step)
            self.supervisor.finish("stopped" if stopped else "completed")

    def run(self):
        # Application records the exact PID identity before this child may create
        # resources. A launcher crash cannot leave an unregistered Ray runtime.
        until = time.monotonic() + 10
        own = ProcessIdentity.capture(os.getpid())
        while time.monotonic() < until:
            value = json.loads((self.folder / "launch.json").read_text())
            if value.get("controller") and ProcessIdentity(**value["controller"]) == own:
                break
            time.sleep(0.02)
        else:
            raise RuntimeError("Controller launch identity was not acknowledged")
        self.supervisor = Supervisor.start(
            self.folder,
            run_id=self.run_id,
            attempt_id=self.attempt_id,
            controller_pid=os.getpid(),
            controller_owned=True,
            policy=SupervisorPolicy(
                heartbeat_timeout_s=self.cfg.heartbeat_timeout_s,
                terminate_grace_s=self.cfg.terminate_grace_s,
                cleanup_timeout_s=self.cfg.cleanup_timeout_s,
            ),
        )
        self.supervisor.bind_records(self.path)
        thread = threading.Thread(target=self._heartbeat, daemon=True)
        thread.start()
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "interrupted", True))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, "interrupted", True))
        try:
            self.status(state="running", phase="validating", pid=os.getpid())
            with self.stage("validating", timeout=self.cfg.init_timeout_s):
                prepared = validate_inputs(self.cfg)
                if any(
                    prepared["metadata"][k] != self.plan["metadata"][k]
                    for k in [
                        "code_hash",
                        "model_hash",
                        "tokenizer_hash",
                        "config_hash",
                        "data_hash",
                    ]
                ):
                    raise ValueError("inputs changed after launch validation")
            if self.cfg.logging == "swanlab":
                import swanlab

                swanlab.init(
                    project=self.cfg.swanlab_project,
                    experiment_name=self.run_id + "-" + self.attempt_id,
                    config=self.cfg.to_dict(),
                    mode=self.cfg.swanlab_mode,
                    logdir=str(self.folder / "swanlab"),
                )
                self.swanlab = swanlab
            self._run_group(prepared)
        except BaseException as error:
            try:
                self.report_failure(error)
            finally:
                self.supervisor.finish("failed", self.failure_reason, rank=self.failure_rank)
            raise
        finally:
            self.heartbeat_stop.set()
            thread.join(timeout=self.cfg.heartbeat_interval_s + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("attempt_id")
    args = parser.parse_args()
    RunController(args.run_dir, args.attempt_id).run()


if __name__ == "__main__":
    main()
