"""Attempt-scoped update admission and durable all-rank step commitment.

This module contains no Ray, model, or storage implementation. The controller
must serialize its step lifecycle, and supply a writer that returns only after
the step record is durable. Existing training entry points adopt it in issue #15.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from threading import RLock
from typing import Any, TypeVar


class ProtocolError(ValueError):
    """A request or state transition violates the training protocol."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ProtocolError(message)


def _identifier(value: Any, name: str) -> None:
    _require(
        isinstance(value, str) and bool(value) and not any(c.isspace() for c in value),
        f"{name} must be a nonempty identifier without whitespace",
    )


def _integer(value: Any, name: str, minimum: int = 0) -> None:
    _require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")


def _fields(value: Mapping, expected: set[str]) -> None:
    _require(isinstance(value, Mapping), "wire payload must be a mapping")
    _require(set(value) == expected, f"wire fields must be exactly {sorted(expected)}")


@dataclass(frozen=True, slots=True)
class RequestToken:
    run_id: str
    attempt_id: str
    step_num: int
    policy_version: int
    request_id: str

    def __post_init__(self) -> None:
        for name in ("run_id", "attempt_id", "request_id"):
            _identifier(getattr(self, name), name)
        _integer(self.step_num, "step_num", 1)
        _integer(self.policy_version, "policy_version")
        _require(
            self.policy_version == self.step_num - 1,
            "sampling policy_version must equal step_num - 1",
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping) -> RequestToken:
        _fields(value, {"run_id", "attempt_id", "step_num", "policy_version", "request_id"})
        return cls(**value)


@dataclass(frozen=True, slots=True)
class UpdateAck:
    token: RequestToken
    rank: int
    candidate_version: int | None
    success: bool
    error: str | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.token, RequestToken), "ACK token must be a RequestToken")
        _integer(self.rank, "rank")
        _require(type(self.success) is bool, "success must be a boolean")
        if self.candidate_version is not None:
            _integer(self.candidate_version, "candidate_version")
        if self.success:
            _require(self.candidate_version is not None, "successful ACK needs candidate_version")
            _require(self.error is None, "successful ACK cannot contain an error")
        else:
            _require(
                isinstance(self.error, str) and bool(self.error.strip()),
                "failed ACK needs a nonempty error",
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping) -> UpdateAck:
        _fields(value, {"token", "rank", "candidate_version", "success", "error"})
        return cls(**{**value, "token": RequestToken.from_dict(value["token"])})


class CommitState(StrEnum):
    COLLECTING = "collecting"
    READY_TO_COMMIT = "ready_to_commit"
    PERSISTING = "persisting"
    COMMITTED = "committed"
    FAILED = "failed"


class AckDisposition(StrEnum):
    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    IGNORED = "ignored"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class AckDecision:
    disposition: AckDisposition
    reason: str


@dataclass(frozen=True, slots=True)
class StepCommitRecord:
    token: RequestToken
    acknowledgements: tuple[UpdateAck, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "event": "step_committed",
            "token": self.token.to_dict(),
            "world_size": len(self.acknowledgements),
            "committed_version": self.token.step_num,
            "acknowledgements": [ack.to_dict() for ack in self.acknowledgements],
        }


class StepCommit:
    """Collect one update's ACKs; only durable persistence advances the version.

    The owner must log IGNORED/FAILED decisions and schedule abort() on timeout.
    This object is an in-memory admission protocol, not a crash-recovery store.
    """

    def __init__(self, token: RequestToken, *, world_size: int):
        _require(isinstance(token, RequestToken), "token must be a RequestToken")
        _integer(world_size, "world_size", 1)
        self._token = token
        self._world_size = world_size
        self._acks: dict[int, UpdateAck] = {}
        self._state = CommitState.COLLECTING
        self._committed_version = token.policy_version
        self._failure_reason: str | None = None
        self._lock = RLock()

    @property
    def state(self) -> CommitState:
        with self._lock:
            return self._state

    @property
    def committed_version(self) -> int:
        with self._lock:
            return self._committed_version

    @property
    def can_start_next_step(self) -> bool:
        with self._lock:
            return self._state == CommitState.COMMITTED

    @property
    def failure_reason(self) -> str | None:
        with self._lock:
            return self._failure_reason

    def _fail(self, reason: str) -> AckDecision:
        if self._failure_reason is None:
            self._failure_reason = reason
        self._state = CommitState.FAILED
        return AckDecision(AckDisposition.FAILED, self._failure_reason)

    def receive(self, ack: UpdateAck) -> AckDecision:
        _require(isinstance(ack, UpdateAck), "receipt must be an UpdateAck")
        with self._lock:
            _require(self._state != CommitState.PERSISTING, "cannot receive ACK during persistence")
            for field in ("run_id", "attempt_id", "step_num", "policy_version", "request_id"):
                if getattr(ack.token, field) != getattr(self._token, field):
                    return AckDecision(AckDisposition.IGNORED, f"unexpected {field}")
            if ack.rank >= self._world_size:
                return AckDecision(AckDisposition.IGNORED, "unknown rank")
            previous = self._acks.get(ack.rank)
            if previous == ack:
                return AckDecision(AckDisposition.DUPLICATE, "identical rank acknowledgement")
            if previous is not None:
                return self._fail(f"conflicting acknowledgement from rank {ack.rank}")
            if self._state == CommitState.FAILED:
                return AckDecision(AckDisposition.FAILED, self._failure_reason or "attempt failed")
            if not ack.success:
                return self._fail(f"rank {ack.rank} failed: {ack.error}")
            if ack.candidate_version != self._token.step_num:
                return self._fail(f"rank {ack.rank} reported an incorrect candidate_version")
            self._acks[ack.rank] = ack
            if len(self._acks) == self._world_size:
                self._state = CommitState.READY_TO_COMMIT
            return AckDecision(AckDisposition.ACCEPTED, "unique successful rank acknowledgement")

    def abort(self, reason: str) -> None:
        _require(isinstance(reason, str) and bool(reason.strip()), "abort needs a reason")
        with self._lock:
            self._fail(reason)

    def commit(self, persist: Callable[[StepCommitRecord], None]) -> int:
        """Persist once, then advance. Any uncertain write fences this Attempt.

        persist must raise on failure and return only after durable storage.
        It must not reenter this object's mutation methods. File/record-store
        implementations, recovery scanning and deadlines are separate concerns.
        """
        _require(callable(persist), "persist must be callable")
        with self._lock:
            if self._state == CommitState.COMMITTED:
                return self._committed_version
            _require(
                self._state == CommitState.READY_TO_COMMIT, f"cannot commit while {self._state}"
            )
            record = StepCommitRecord(
                self._token, tuple(self._acks[r] for r in range(self._world_size))
            )
            self._state = CommitState.PERSISTING
            try:
                persist(record)
                _require(self._state == CommitState.PERSISTING, "persistence changed commit state")
            except BaseException as error:
                self._fail(f"step persistence failed: {type(error).__name__}: {error}")
                raise
            self._committed_version = self._token.step_num
            self._state = CommitState.COMMITTED
            return self._committed_version

    def next_token(self, request_id: str) -> RequestToken:
        with self._lock:
            _require(self._state == CommitState.COMMITTED, "next step requires a durable commit")
            _require(request_id != self._token.request_id, "next step needs a new request_id")
            return RequestToken(
                self._token.run_id,
                self._token.attempt_id,
                self._token.step_num + 1,
                self._committed_version,
                request_id,
            )


T = TypeVar("T")


class WorkerUpdateGuard:
    """Reject duplicate or foreign updates before entering a side-effecting call.

    A failed operation may have changed parameters: this guard is then terminal,
    even though policy_version has not advanced. It must never be recreated for
    the same Attempt to retry; recovery creates a new Attempt from a checkpoint.
    The Actor must serialize rollout and update execution, as normal Ray actors do.
    """

    def __init__(self, run_id: str, attempt_id: str, *, rank: int, policy_version: int = 0):
        _identifier(run_id, "run_id")
        _identifier(attempt_id, "attempt_id")
        _integer(rank, "rank")
        _integer(policy_version, "policy_version")
        self._run_id = run_id
        self._attempt_id = attempt_id
        self._rank = rank
        self._policy_version = policy_version
        self._pending: RequestToken | None = None
        self._seen_requests: set[str] = set()
        self._failed = False
        self._lock = RLock()

    @property
    def policy_version(self) -> int:
        with self._lock:
            return self._policy_version

    @property
    def failed(self) -> bool:
        with self._lock:
            return self._failed

    def _validate(self, token: RequestToken) -> None:
        _require(isinstance(token, RequestToken), "token must be a RequestToken")
        _require(not self._failed, "worker Attempt failed; recover as a new Attempt")
        _require(token.run_id == self._run_id, "unexpected run_id")
        _require(token.attempt_id == self._attempt_id, "unexpected attempt_id")
        _require(token.policy_version == self._policy_version, "unexpected policy_version")

    def validate_rollout(self, token: RequestToken) -> None:
        """Admission helper; the Controller separately gates dispatch on commit."""
        with self._lock:
            self._validate(token)
            _require(self._pending is None, "an update is still in progress")

    def execute_update(
        self, token: RequestToken, operation: Callable[[], T]
    ) -> tuple[T, UpdateAck]:
        """Invoke operation at most once. It must raise if any update work fails."""
        _require(callable(operation), "operation must be callable")
        with self._lock:
            self._validate(token)
            _require(token.request_id not in self._seen_requests, "update request_id already used")
            _require(self._pending is None, "an update is still in progress")
            self._seen_requests.add(token.request_id)
            self._pending = token
        try:
            result = operation()
        except BaseException:
            with self._lock:
                self._failed = True
                self._pending = None
            raise
        with self._lock:
            self._policy_version = token.step_num
            self._pending = None
            receipt = UpdateAck(token, self._rank, self._policy_version, True)
            return result, receipt
