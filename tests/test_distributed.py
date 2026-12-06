"""Opt-in CPU integration contracts using real Ray actors and Gloo collectives.

No pretrained weights are needed. Fixed trajectories deliberately include unequal
response lengths and nonzero advantages so normalization defects cannot disappear
behind a zero-reward rollout or Adam's first-step scale invariance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import ray
import torch

from nano_verl.config import TrainConfig
from nano_verl.data import load_dataset
from nano_verl.models import build_model, build_tokenizer, response_log_probs
from nano_verl.storage import RunStore
from nano_verl.trainer import Trainer
from nano_verl.workers import WorkerGroup

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def local_ray():
    """Share only the Ray runtime; every contract creates new worker processes."""
    if ray.is_initialized():
        pytest.fail("distributed contracts require a process without an existing Ray runtime")
    ray.init(
        address="local",
        num_cpus=2,
        object_store_memory=128 * 1024 * 1024,
        include_dashboard=False,
        log_to_driver=False,
    )
    try:
        yield
    finally:
        ray.shutdown()


def _config(world_size: int = 2) -> TrainConfig:
    return TrainConfig.from_dict(
        {
            "model": {"kind": "tiny", "hidden_size": 8, "num_layers": 1},
            "world_size": world_size,
            "device": "cpu",
            "steps": 2,
            "prompts_per_step": 2,
            "group_size": 2,
            "max_new_tokens": 3,
            "temperature": 0.8,
            "learning_rate": 0.001,
            "gradient_clip": 1_000_000.0,
            "checkpoint_every": 1,
            "timeout_seconds": 90,
            "max_minutes": 5,
            "threads_per_worker": 1,
            "seed": 17,
        }
    )


def _fixed_batch(
    config: TrainConfig, state_dict: dict[str, torch.Tensor] | None = None
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    tokenizer = build_tokenizer(config.to_dict())
    prompts = ["1+1=", "1+1=", "2+2=", "2+2="]
    responses = ["2", "13", "4", "123456"]
    sequences = []
    prompt_lengths = []
    for prompt, response in zip(prompts, responses, strict=True):
        prefix = [tokenizer.bos_token_id, *tokenizer.encode(prompt)]
        sequences.append([*prefix, *tokenizer.encode(response), tokenizer.eos_token_id])
        prompt_lengths.append(len(prefix))
    width = max(map(len, sequences))
    ids = torch.full((len(sequences), width), tokenizer.pad_token_id, dtype=torch.long)
    attention = torch.zeros_like(ids)
    mask = torch.zeros((len(sequences), width - 1), dtype=torch.bool)
    for row, (sequence, prompt_length) in enumerate(zip(sequences, prompt_lengths, strict=True)):
        ids[row, : len(sequence)] = torch.tensor(sequence)
        attention[row, : len(sequence)] = 1
        mask[row, prompt_length - 1 : len(sequence) - 1] = True
    # Worker.initialize seeds before model construction. fork_rng avoids changing
    # the driver's random stream when reconstructing the corresponding policy.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        model = build_model(config.to_dict()).eval()
    if state_dict is not None:
        model.load_state_dict(state_dict)
    with torch.no_grad():
        old = response_log_probs(model, ids, attention, temperature=config.temperature)
    return {
        "input_ids": ids,
        "attention_mask": attention,
        "response_mask": mask,
        "old_log_probs": old,
        "advantages": torch.tensor([-1.0, 1.0, 1.0, -1.0]),
    }, {name: value.detach().clone() for name, value in model.state_dict().items()}


def _update(group: WorkerGroup, batch: dict[str, torch.Tensor], version: int) -> list[dict]:
    count = batch["input_ids"].shape[0]
    assert count % group.world_size == 0
    each = count // group.world_size
    global_tokens = int(batch["response_mask"].sum())
    arguments = []
    for rank in range(group.world_size):
        rows = slice(rank * each, (rank + 1) * each)
        shard = {name: value[rows] for name, value in batch.items()}
        arguments.append((shard, global_tokens, version))
    return group.call("update", arguments)


def _save(group: WorkerGroup, path: Path, step: int) -> tuple[dict, list[dict]]:
    store = RunStore(path)
    store.save_checkpoint(
        group,
        step,
        {
            "config_hash": group.config.compatibility_hash(),
            "data_hash": "fixed-integration-fixture",
            "cursor": step * group.config.prompts_per_step,
        },
    )
    manifest = store.load_checkpoint()
    # These files were created by this test and verified through RunStore above.
    states = [
        torch.load(
            Path(manifest["directory"]) / f"rank_{rank}.pt",
            map_location="cpu",
            weights_only=False,
        )
        for rank in range(group.world_size)
    ]
    return manifest, states


def _assert_tree_equal(actual: Any, expected: Any) -> None:
    """Exact equality for a replay with identical rank count and operation order."""
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_tree_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected)
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected, strict=True):
            _assert_tree_equal(actual_item, expected_item)
    else:
        assert actual == expected


def test_fixed_batch_one_and_two_rank_updates_match(local_ray, tmp_path):
    single_config = _config(world_size=1)
    batch, initial = _fixed_batch(single_config)
    assert int(batch["response_mask"][:2].sum()) != int(batch["response_mask"][2:].sum())
    with WorkerGroup(single_config) as group:
        single_results = _update(group, batch, version=0)
        _, single_states = _save(group, tmp_path / "single-rank", step=1)
    with WorkerGroup(_config(world_size=2)) as group:
        distributed_results = _update(group, batch, version=0)
        _, distributed_states = _save(group, tmp_path / "two-ranks", step=1)

    expected = single_states[0]
    assert single_results[0]["grad_norm"] > 0
    assert any(not torch.equal(expected["model"][key], initial[key]) for key in initial)
    assert sum(result["tokens"] for result in distributed_results) == single_results[0]["tokens"]
    assert sum(result["loss"] for result in distributed_results) / 2 == pytest.approx(
        single_results[0]["loss"], abs=1e-6, rel=1e-5
    )
    for result in distributed_results:
        assert result["policy_version"] == 1
        assert result["grad_norm"] == pytest.approx(single_results[0]["grad_norm"], rel=2e-5)
    for state in distributed_states:
        for name, parameter in expected["model"].items():
            torch.testing.assert_close(state["model"][name], parameter, rtol=2e-4, atol=2e-6)
        assert state["optimizer"]["param_groups"] == expected["optimizer"]["param_groups"]
        assert state["optimizer"]["state"].keys() == expected["optimizer"]["state"].keys()
        for parameter_id, optimizer_state in expected["optimizer"]["state"].items():
            actual = state["optimizer"]["state"][parameter_id]
            # Adam's first parameter update can hide a uniform gradient scaling
            # bug. Comparing both moments directly detects a missing world_size.
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(actual[key], optimizer_state[key], rtol=2e-4, atol=1e-8)
            torch.testing.assert_close(actual["step"], optimizer_state["step"], rtol=0, atol=0)
    assert any(
        state["exp_avg"].abs().sum() > 0 for state in expected["optimizer"]["state"].values()
    )
    _assert_tree_equal(distributed_states[0]["model"], distributed_states[1]["model"])
    _assert_tree_equal(distributed_states[0]["optimizer"], distributed_states[1]["optimizer"])


def _sample_next(group: WorkerGroup) -> list[dict]:
    arguments = []
    for rank in range(group.world_size):
        rows = [
            {
                "id": "next-prompt",
                "prompt": "3+1=",
                "answer": "4",
                "group_id": "continuation",
                "sample_id": f"continuation-{rank}",
                "step": 2,
            }
        ]
        arguments.append((rows, 1))
    return group.call("rollout", arguments)


def test_checkpoint_replays_sampling_optimizer_and_rank_random_states(local_ray, tmp_path):
    config = _config()
    first_batch, _ = _fixed_batch(config)
    with WorkerGroup(config) as group:
        _update(group, first_batch, version=0)
        checkpoint, first_states = _save(group, tmp_path / "restart-point", step=1)
        continuation_batch, _ = _fixed_batch(config, first_states[0]["model"])
        continuous_rollouts = _sample_next(group)
        continuous_results = _update(group, continuation_batch, version=1)
        _, continuous_states = _save(group, tmp_path / "continuous", step=2)

    # New actors initialize fresh models/optimizers/RNG before loading. This checks
    # actual persistence, not merely rewinding the same in-memory objects.
    with WorkerGroup(config) as group:
        group.call("load", [(checkpoint["directory"], 1)] * config.world_size)
        resumed_rollouts = _sample_next(group)
        resumed_results = _update(group, continuation_batch, version=1)
        _, resumed_states = _save(group, tmp_path / "resumed", step=2)

    _assert_tree_equal(resumed_rollouts, continuous_rollouts)
    _assert_tree_equal(resumed_results, continuous_results)
    for resumed, continuous in zip(resumed_states, continuous_states, strict=True):
        assert resumed["step"] == 2
        _assert_tree_equal(resumed, continuous)


class _StopAfterFirstMetric(RunStore):
    """Issue a real stop request at a deterministic controller boundary."""

    def __init__(self, path: Path):
        super().__init__(path)
        self.requested_stop = False

    def append(self, name: str, records: list[dict[str, Any]]) -> None:
        super().append(name, records)
        if name == "metrics" and not self.requested_stop:
            self.requested_stop = True
            (self.path / "stop.request").write_text("integration stop\n", encoding="utf-8")


def _read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_two_worker_trainer_stops_and_resumes_to_two_steps(local_ray, tmp_path):
    config = _config()
    store = _StopAfterFirstMetric(tmp_path / "controller-run")
    Trainer(config, store).run()
    stopped = store.read_status()
    assert stopped["state"] == "stopped"
    assert stopped["step"] == 1
    checkpoint = store.load_checkpoint()
    assert checkpoint["step"] == 1
    assert checkpoint["cursor"] == config.prompts_per_step
    assert set(checkpoint["files"]) == {"rank_0.pt", "rank_1.pt"}

    Trainer(config, store, resume=True).run()
    completed = store.read_status()
    assert completed["state"] == "completed"
    assert completed["step"] == 2
    assert len({worker["pid"] for worker in completed["workers"]}) == 2
    assert not (store.path / "stop.request").exists()
    final_checkpoint = store.load_checkpoint()
    assert final_checkpoint["step"] == 2
    assert final_checkpoint["cursor"] == 2 * config.prompts_per_step

    metrics = _read_records(store.path / "metrics.jsonl")
    samples = _read_records(store.path / "samples.jsonl")
    assert [metric["step"] for metric in metrics] == [1, 2]
    assert len(samples) == 2 * config.prompts_per_step * config.group_size
    assert len({sample["sample_id"] for sample in samples}) == len(samples)
    dataset = load_dataset()
    for step in (1, 2):
        step_samples = [sample for sample in samples if sample["step"] == step]
        start = (step - 1) * config.prompts_per_step
        expected_ids = {row["id"] for row in dataset[start : start + config.prompts_per_step]}
        assert {sample["id"] for sample in step_samples} == expected_ids
        assert {sample["policy_version"] for sample in step_samples} == {step - 1}
        assert {sample["update_rank"] for sample in step_samples} == {0, 1}
        assert metrics[step - 1]["tokens"] == sum(metrics[step - 1]["rank_tokens"])
    events = _read_records(store.path / "events.jsonl")
    assert {"started", "stopped", "resume", "completed"} <= {event["event"] for event in events}
