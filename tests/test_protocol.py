"""Observable commit and at-most-once contracts, without Ray or model training."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import permutations
from threading import Event

import pytest

from nano_verl.protocol import (
    AckDisposition,
    CommitState,
    ProtocolError,
    RequestToken,
    StepCommit,
    UpdateAck,
    WorkerUpdateGuard,
)


def token(**changes):
    return RequestToken(
        **{
            "run_id": "R1",
            "attempt_id": "A1",
            "step_num": 6,
            "policy_version": 5,
            "request_id": "update-6",
            **changes,
        }
    )


def ack(rank=0, **changes):
    return UpdateAck(
        **{
            "token": token(),
            "rank": rank,
            "candidate_version": 6,
            "success": True,
            "error": None,
            **changes,
        }
    )


def persist(path):
    def write(record):
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record.to_dict(), stream)
            stream.flush()
            os.fsync(stream.fileno())

    return write


def report_sequences():
    first = ack(0)
    old = ack(1, token=token(attempt_id="A0"))
    sequences = []
    for last, expected in [
        (ack(1), 6),
        (ack(1, success=False, error="rank failed", candidate_version=None), 5),
        (ack(1, token=token(step_num=5, policy_version=4)), 5),
    ]:
        # Keep pytest node order reproducible across processes and hash seeds.
        streams = dict.fromkeys(permutations([first, first, old, last]))
        assert len(streams) == 12
        sequences.extend((stream, expected) for stream in streams)
    assert len(sequences) == 36
    return sequences


@pytest.mark.parametrize(("stream", "expected"), report_sequences())
def test_assignment_two_36_receipt_orders(stream, expected, tmp_path):
    step = StepCommit(token(), world_size=2)
    output = tmp_path / "commit.json"
    for receipt in stream:
        step.receive(receipt)
    assert step.committed_version == 5  # ACKs alone never commit.
    if step.state == CommitState.READY_TO_COMMIT:
        step.commit(persist(output))
    assert step.committed_version == expected
    assert step.can_start_next_step == (expected == 6)
    assert output.exists() == (expected == 6)


def test_all_ranks_then_real_record_then_next_step(tmp_path):
    step = StepCommit(token(), world_size=2)
    path = tmp_path / "commit.json"
    step.receive(ack(1))
    with pytest.raises(ProtocolError):
        step.commit(persist(path))
    assert not path.exists()
    with pytest.raises(ProtocolError):
        step.next_token("rollout-7")
    step.receive(ack(0))
    assert step.state == CommitState.READY_TO_COMMIT

    def write(record):
        assert step.state == CommitState.PERSISTING
        assert step.committed_version == 5
        assert not step.can_start_next_step
        persist(path)(record)

    assert step.commit(write) == 6
    record = json.loads(path.read_text())
    assert record["token"] == token().to_dict()
    assert record["committed_version"] == 6
    assert [item["rank"] for item in record["acknowledgements"]] == [0, 1]
    assert step.next_token("rollout-7") == token(
        step_num=7, policy_version=6, request_id="rollout-7"
    )
    # Repeated commit must not repeat the file write (path is opened with 'x').
    assert step.commit(persist(path)) == 6


@pytest.mark.parametrize(
    "foreign",
    [
        ack(token=token(run_id="R2")),
        ack(token=token(attempt_id="A0")),
        ack(token=token(step_num=5, policy_version=4)),
        ack(token=token(request_id="other-call")),
        ack(rank=2),
    ],
)
def test_foreign_receipts_return_diagnostic_without_counting(foreign, tmp_path):
    step = StepCommit(token(), world_size=2)
    decision = step.receive(foreign)
    assert decision.disposition == AckDisposition.IGNORED
    assert decision.reason
    step.receive(ack(0))
    assert step.state == CommitState.COLLECTING
    assert step.receive(ack(0)).disposition == AckDisposition.DUPLICATE
    assert step.state == CommitState.COLLECTING
    step.receive(ack(1))
    step.commit(persist(tmp_path / "commit.json"))
    assert step.committed_version == 6


@pytest.mark.parametrize(
    "bad",
    [
        ack(candidate_version=7),
        ack(success=False, error="update failed", candidate_version=None),
    ],
)
def test_current_rank_failure_or_conflict_fences_attempt(bad, tmp_path):
    step = StepCommit(token(), world_size=2)
    step.receive(ack(0))
    assert step.receive(bad).disposition == AckDisposition.FAILED
    step.receive(ack(1))
    assert step.state == CommitState.FAILED
    assert step.failure_reason
    assert step.committed_version == 5
    with pytest.raises(ProtocolError):
        step.commit(persist(tmp_path / "commit.json"))


def test_wrong_candidate_is_rejected_before_any_valid_ack():
    step = StepCommit(token(), world_size=1)
    assert step.receive(ack(candidate_version=7)).disposition == AckDisposition.FAILED
    assert step.committed_version == 5


def test_timeout_with_missing_rank_is_terminal(tmp_path):
    step = StepCommit(token(), world_size=2)
    step.receive(ack(0))
    step.abort("phase timeout; rank 1 missing")
    step.receive(ack(1))
    assert step.state == CommitState.FAILED
    with pytest.raises(ProtocolError):
        step.commit(persist(tmp_path / "commit.json"))
    assert step.committed_version == 5


def test_real_record_write_failure_does_not_advance(tmp_path):
    step = StepCommit(token(), world_size=1)
    step.receive(ack(0))
    with pytest.raises(OSError):
        step.commit(persist(tmp_path))  # Existing directory cannot be written as a file.
    assert step.state == CommitState.FAILED
    assert step.committed_version == 5
    with pytest.raises(ProtocolError):
        step.commit(persist(tmp_path / "retry.json"))
    with pytest.raises(ProtocolError):
        step.next_token("rollout-7")


def test_persisted_but_unconfirmed_write_is_not_retried(tmp_path):
    step = StepCommit(token(), world_size=1)
    step.receive(ack())
    path = tmp_path / "commit.json"

    def lost_confirmation(record):
        persist(path)(record)
        raise RuntimeError("confirmation lost after write")

    with pytest.raises(RuntimeError, match="confirmation lost"):
        step.commit(lost_confirmation)
    assert path.exists()
    assert step.committed_version == 5
    assert step.state == CommitState.FAILED
    with pytest.raises(ProtocolError):
        step.commit(persist(path))


def test_late_conflict_preserves_committed_history_but_stops_attempt(tmp_path):
    step = StepCommit(token(), world_size=1)
    step.receive(ack())
    path = tmp_path / "commit.json"
    step.commit(persist(path))
    before = path.read_bytes()
    step.receive(ack(success=False, error="contradictory ACK", candidate_version=None))
    assert step.state == CommitState.FAILED
    assert step.committed_version == 6
    assert path.read_bytes() == before
    assert not step.can_start_next_step


def test_reentrant_commit_is_rejected_without_advancing(tmp_path):
    step = StepCommit(token(), world_size=1)
    step.receive(ack())
    with pytest.raises(ProtocolError):
        step.commit(lambda _: step.commit(persist(tmp_path / "nested.json")))
    assert step.state == CommitState.FAILED
    assert step.committed_version == 5


def test_wire_roundtrip_and_strict_fields():
    original = ack(1)
    assert UpdateAck.from_dict(json.loads(json.dumps(original.to_dict()))) == original
    assert RequestToken.from_dict(token().to_dict()) == token()
    for payload in [{**token().to_dict(), "extra": 1}, {"run_id": "R1"}]:
        with pytest.raises(ProtocolError):
            RequestToken.from_dict(payload)
    with pytest.raises(ProtocolError):
        UpdateAck.from_dict({**original.to_dict(), "success": "true"})


@pytest.mark.parametrize(
    "changes",
    [
        {"step_num": True},
        {"step_num": 0},
        {"step_num": 6.0},
        {"policy_version": -1},
        {"policy_version": 6},
        {"run_id": ""},
        {"attempt_id": " "},
        {"request_id": None},
    ],
)
def test_malformed_token_rejected(changes):
    with pytest.raises(ProtocolError):
        token(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"rank": -1},
        {"rank": True},
        {"success": 1},
        {"candidate_version": -1},
        {"candidate_version": None},
        {"error": "error with success"},
        {"success": False, "error": None},
        {"token": {}},
    ],
)
def test_malformed_ack_rejected(changes):
    with pytest.raises(ProtocolError):
        ack(**changes)


@pytest.mark.parametrize("world", [0, -1, True, 2.0])
def test_world_size_is_positive_integer(world):
    with pytest.raises(ProtocolError):
        StepCommit(token(), world_size=world)


def test_worker_operation_runs_once_and_returns_bound_ack(tmp_path):
    worker = WorkerUpdateGuard("R1", "A1", rank=0, policy_version=5)
    counter = tmp_path / "updates"

    def update():
        counter.write_text(str(int(counter.read_text()) + 1) if counter.exists() else "1")
        return {"loss": 0.25}

    result, receipt = worker.execute_update(token(), update)
    assert result == {"loss": 0.25}
    assert receipt == ack()
    assert worker.policy_version == 6
    for repeated in [token(), token(request_id="retry-with-new-id")]:
        with pytest.raises(ProtocolError):
            worker.execute_update(repeated, update)
    assert counter.read_text() == "1"
    worker.validate_rollout(token(step_num=7, policy_version=6, request_id="rollout-7"))
    with pytest.raises(ProtocolError):
        worker.validate_rollout(token())


def test_worker_partial_failure_cannot_be_retried(tmp_path):
    worker = WorkerUpdateGuard("R1", "A1", rank=0, policy_version=5)
    path = tmp_path / "partial-update"

    def partial():
        path.write_text("changed before failure")
        raise RuntimeError("optimizer failed after changing state")

    with pytest.raises(RuntimeError, match="optimizer failed"):
        worker.execute_update(token(), partial)
    assert worker.failed
    assert worker.policy_version == 5
    with pytest.raises(ProtocolError):
        worker.execute_update(token(), lambda: path.unlink())
    with pytest.raises(ProtocolError):
        worker.validate_rollout(token())
    assert path.exists()


def test_concurrent_duplicate_never_enters_operation_twice(tmp_path):
    worker = WorkerUpdateGuard("R1", "A1", rank=0, policy_version=5)
    entered, release = Event(), Event()
    output = tmp_path / "only-one-update"

    def update():
        with output.open("x") as stream:
            stream.write("one")
        entered.set()
        assert release.wait(3)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(worker.execute_update, token(), update)
        try:
            assert entered.wait(3)
            with pytest.raises(ProtocolError):
                worker.execute_update(token(), update)
            with pytest.raises(ProtocolError):
                worker.validate_rollout(token())
        finally:
            release.set()
        assert future.result(timeout=3)[1] == ack()
    assert output.read_text() == "one"


@pytest.mark.parametrize(
    "incoming", [token(run_id="R2"), token(attempt_id="A0"), token(step_num=5, policy_version=4)]
)
def test_worker_rejects_foreign_token_before_side_effect(incoming, tmp_path):
    worker = WorkerUpdateGuard("R1", "A1", rank=0, policy_version=5)
    output = tmp_path / "must-not-exist"
    with pytest.raises(ProtocolError):
        worker.execute_update(incoming, lambda: output.write_text("wrong"))
    assert not output.exists()
    assert not worker.failed


def test_request_id_cannot_be_reused_for_another_update():
    worker = WorkerUpdateGuard("R1", "A1", rank=0, policy_version=5)
    worker.execute_update(token(), lambda: None)
    with pytest.raises(ProtocolError):
        worker.execute_update(replace(token(), step_num=7, policy_version=6), lambda: None)


def test_all_workers_updated_but_record_failed_still_blocks_dispatch(tmp_path):
    step = StepCommit(token(), world_size=2)
    workers = [WorkerUpdateGuard("R1", "A1", rank=r, policy_version=5) for r in range(2)]
    for rank, worker in enumerate(workers):
        _, receipt = worker.execute_update(
            token(), lambda r=rank: (tmp_path / f"rank-{r}").write_text("updated")
        )
        step.receive(receipt)
    assert [worker.policy_version for worker in workers] == [6, 6]
    assert step.committed_version == 5
    with pytest.raises(OSError):
        step.commit(persist(tmp_path))
    with pytest.raises(ProtocolError):
        step.next_token("rollout-7")
    assert step.committed_version == 5


def test_worker_interruption_is_terminal():
    worker = WorkerUpdateGuard("R1", "A1", rank=0, policy_version=5)

    def interrupted():
        raise KeyboardInterrupt("interrupted during update")

    with pytest.raises(KeyboardInterrupt):
        worker.execute_update(token(), interrupted)
    assert worker.failed
    with pytest.raises(ProtocolError):
        worker.execute_update(token(), lambda: None)


def test_recovered_attempt_reuses_version_but_rejects_old_attempt():
    worker = WorkerUpdateGuard("R1", "A2", rank=1, policy_version=5)
    with pytest.raises(ProtocolError):
        worker.execute_update(token(), lambda: None)
    new = token(attempt_id="A2", request_id="A2-update-6")
    _, receipt = worker.execute_update(new, lambda: "new attempt")
    assert receipt.token.attempt_id == "A2"
    assert receipt.candidate_version == 6
