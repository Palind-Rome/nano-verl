"""Bounded diagnostic events; required sample records use the separate commit path."""

import contextlib
import os
import time

from nano_verl.record_store import RecordStore


class EventRecorder:
    def __init__(self, run_dir, attempt_id, *, rank=None, limit=10000):
        self.store = RecordStore(run_dir)
        self.attempt_id = attempt_id
        self.rank = rank
        self.limit = limit
        self.sequence = 0
        self.dropped = 0
        self.last_error = None

    def emit(self, event, *, stage, token=None, step_num=None, **details):
        self.sequence += 1
        if self.sequence > self.limit:
            self.dropped += 1
            return
        try:
            self.store.append_event(
                self.attempt_id,
                event,
                step_num=token.step_num if token else (step_num or None),
                details={
                    "stage": stage,
                    "request_id": token.request_id if token else None,
                    "rank": self.rank,
                    "process_id": os.getpid(),
                    "local_seq": self.sequence,
                    "monotonic_ns": time.monotonic_ns(),
                    "wall_time": time.time(),
                    **details,
                },
            )
        except (OSError, ValueError) as error:
            self.dropped += 1
            self.last_error = f"{type(error).__name__}: {error}"

    @contextlib.contextmanager
    def stage(self, name, *, token=None, step_num=None):
        started = time.monotonic()
        self.emit("stage_enter", stage=name, token=token, step_num=step_num)
        try:
            yield
        except BaseException as error:
            self.emit(
                "fail",
                stage=name,
                token=token,
                step_num=step_num,
                duration_s=time.monotonic() - started,
                error=f"{type(error).__name__}: {error}",
            )
            raise
        else:
            self.emit(
                "stage_exit",
                stage=name,
                token=token,
                step_num=step_num,
                duration_s=time.monotonic() - started,
            )
