import json

import pytest

from nano_verl.storage import RunStore


class Group:
    world_size = 2

    def save(self, directory, step):
        from pathlib import Path

        names = []
        for rank in range(2):
            name = f"rank_{rank}.pt"
            (Path(directory) / name).write_bytes(f"test state {rank} {step}".encode())
            names.append(name)
        return names


def test_corrupted_checkpoint_is_rejected(tmp_path):
    run = RunStore(tmp_path / "run-one")
    folder = run.save_checkpoint(Group(), 2, {"config_hash": "abc", "cursor": 8})
    assert run.load_checkpoint()["step"] == 2
    (folder / "rank_1.pt").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="integrity"):
        run.load_checkpoint()


def test_no_pointer_when_rank_save_fails(tmp_path):
    class Failing(Group):
        def save(self, directory, step):
            super().save(directory, step)
            raise RuntimeError("rank exited")

    run = RunStore(tmp_path / "run-two")
    with pytest.raises(RuntimeError):
        run.save_checkpoint(Failing(), 2, {"config_hash": "x"})
    assert not (run.path / "checkpoints/latest.json").exists()


def test_roll_back_metrics_to_committed_step(tmp_path):
    run = RunStore(tmp_path / "run-three")
    run.append("metrics", [{"step": 1}, {"step": 2}, {"step": 3}])
    run.trim_after(2)
    data = [json.loads(line) for line in (run.path / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in data] == [1, 2]


def test_runs_share_a_single_active_lock(tmp_path):
    one, two = RunStore(tmp_path / "one"), RunStore(tmp_path / "two")
    with one.lock(), pytest.raises(RuntimeError, match="active"):
        with two.lock():
            pass


def test_existing_checkpoint_repairs_latest_pointer(tmp_path):
    run = RunStore(tmp_path / "run-four")
    metadata = {"config_hash": "abc", "cursor": 8}
    run.save_checkpoint(Group(), 2, metadata)
    (run.path / "checkpoints/latest.json").unlink()
    run.save_checkpoint(Group(), 2, metadata)
    assert run.load_checkpoint()["step"] == 2
