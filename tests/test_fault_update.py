"""F03 on CPU with local optimizers, the ACK protocol and a real RecordStore journal."""

from dataclasses import replace

import pytest
import torch

from nano_verl.protocol import (
    AckDisposition,
    CommitState,
    ProtocolError,
    RequestToken,
    StepCommit,
    UpdateAck,
    WorkerUpdateGuard,
)
from nano_verl.record_store import CheckpointRef, RecordStore

UPDATE = RequestToken("R", "A1", 6, 5, "update-6")
SAMPLES = [{"group_id": "G0", "sample_id": "S0"}]


class LocalRank:
    def __init__(self, rank):
        self.guard = WorkerUpdateGuard("R", "A1", rank=rank, policy_version=5)
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.optimizer = torch.optim.SGD([self.weight], lr=0.25)

    def update(self, after_optimizer_step=None):
        def apply():
            self.weight.grad = torch.ones_like(self.weight)
            self.optimizer.step()
            if after_optimizer_step is not None:
                after_optimizer_step()

        _, ack = self.guard.execute_update(UPDATE, apply)
        return ack


@pytest.fixture
def store(tmp_path):
    store = RecordStore.create(tmp_path / "run", run_id="R")
    store.begin_attempt("A0")
    for step in range(1, 6):
        store.prepare_step("A0", step, samples=SAMPLES, metrics={"step": step})
        store.commit_step("A0", step)
    store.finish_attempt("A0", "stopped")
    store.begin_attempt("A1", source_checkpoint=CheckpointRef("C5", "A0", 5))
    return store


def test_control_both_updates_commit_step_six_once(store):
    ranks = [LocalRank(rank) for rank in range(2)]
    commit = StepCommit(UPDATE, world_size=2)
    for rank in reversed(ranks):
        assert commit.receive(rank.update()).disposition == AckDisposition.ACCEPTED
    assert [rank.weight.item() for rank in ranks] == [0.75, 0.75]
    assert commit.committed_version == 5
    store.prepare_step("A1", 6, samples=SAMPLES, metrics={"step": 6})

    def persist(record):
        store.commit_step("A1", 6, evidence=record.to_dict())

    assert commit.commit(persist) == commit.commit(persist) == 6
    reopened = RecordStore(store.path)
    entries = [
        row
        for row in reopened.iter_snapshot()
        if row["kind"] == "step_committed" and row["step_num"] == 6
    ]
    assert len(entries) == 1
    evidence = entries[0]["evidence"]
    assert evidence["token"] == UPDATE.to_dict()
    assert [ack["rank"] for ack in evidence["acknowledgements"]] == [0, 1]
    assert commit.next_token("update-7").policy_version == 6


def test_partial_update_fences_attempt_after_local_optimizer_side_effect(store, fault_clock):
    rank0, rank1 = LocalRank(0), LocalRank(1)
    commit = StepCommit(UPDATE, world_size=2)
    ack0 = rank0.update()
    assert commit.receive(ack0).disposition == AckDisposition.ACCEPTED
    assert rank0.guard.policy_version == 6 and rank0.weight.item() == 0.75
    # A delayed success from the earlier Attempt and a duplicate cannot fill Rank 1's slot.
    old_ack = UpdateAck(replace(UPDATE, attempt_id="A0"), 1, 6, True)
    assert commit.receive(old_ack).disposition == AckDisposition.IGNORED
    assert commit.receive(ack0).disposition == AckDisposition.DUPLICATE
    assert commit.state == CommitState.COLLECTING and commit.committed_version == 5

    def interrupt():
        fault_clock("t_fault")
        raise RuntimeError("rank 1 interrupted after optimizer.step")

    with pytest.raises(RuntimeError, match="interrupted after optimizer.step") as caught:
        rank1.update(interrupt)
    fault_clock("t_detect")
    assert rank1.guard.failed and rank1.guard.policy_version == 5
    assert rank1.weight.item() == 0.75
    failure = UpdateAck(UPDATE, 1, None, False, str(caught.value))
    assert commit.receive(failure).disposition == AckDisposition.FAILED
    # Even a later success for the correct identity cannot repair an uncertain update.
    assert commit.receive(UpdateAck(UPDATE, 1, 6, True)).disposition == AckDisposition.FAILED
    assert commit.receive(ack0).disposition == AckDisposition.DUPLICATE
    assert commit.receive(old_ack).disposition == AckDisposition.IGNORED
    assert commit.state == CommitState.FAILED and commit.committed_version == 5
    with pytest.raises(ProtocolError, match="cannot commit while failed"):
        commit.commit(lambda record: store.commit_step("A1", 6, evidence=record.to_dict()))
    with pytest.raises(ProtocolError, match="requires a durable commit"):
        commit.next_token("update-7")
    for rank in (rank0, rank1):
        with pytest.raises(ProtocolError):
            rank.update()
        assert rank.weight.item() == 0.75

    store.prepare_step("A1", 6, samples=SAMPLES, metrics={"error": str(caught.value)})
    store.finish_attempt("A1", "failed", reason=commit.failure_reason)
    reopened = RecordStore(store.path)
    assert [row["step_num"] for row in reopened.query("metrics")["records"]] == list(range(1, 6))
    attempt = reopened.query("attempts", attempt="A1")["records"][0]
    assert attempt["state"] == "failed" and str(caught.value) in attempt["reason"]
    assert not any(
        row["kind"] == "step_committed" and row["step_num"] == 6 for row in reopened.iter_snapshot()
    )
