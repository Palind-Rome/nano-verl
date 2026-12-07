"""Opt-in CPU integration contracts using real Ray actors and Gloo collectives.

No pretrained weights are needed. Fixed trajectories deliberately include unequal
response lengths and nonzero advantages so normalization defects cannot disappear
behind a zero-reward rollout or Adam's first-step scale invariance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import ray
import torch

from nano_verl.checkpoint_store import CheckpointStore
from nano_verl.config import TrainConfig
from nano_verl.inputs import validate_inputs
from nano_verl.models import build_model, build_tokenizer, response_log_probs
from nano_verl.record_store import RecordStore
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
    records = RecordStore.create(path, run_id=path.name)
    records.begin_attempt(group.context["attempt_id"])
    store = CheckpointStore(path)
    manifest = store.publish(
        "c-test",
        source_attempt_id=group.context["attempt_id"],
        step_num=step,
        world_size=group.world_size,
        metadata={
            **validate_inputs(group.config, check_hardware=False)["metadata"],
            "data_cursor": step * group.config.prompts_per_step,
        },
        writer=lambda directory: group.save_states(directory, step),
    )
    states = [
        {
            "step": step,
            **{
                kind: torch.load(
                    Path(manifest["directory"]) / f"rank_{rank:04d}" / (kind + ".pt"),
                    map_location="cpu",
                    weights_only=True,
                )
                for kind in ["model", "optimizer", "rng"]
            },
        }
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
        group.load_states(checkpoint)
        resumed_rollouts = _sample_next(group)
        resumed_results = _update(group, continuation_batch, version=1)
        _, resumed_states = _save(group, tmp_path / "resumed", step=2)

    # A resumed computation has fresh protocol identities; numerical trajectory
    # and optimizer results must still replay exactly.
    for resumed, continuous in zip(resumed_rollouts, continuous_rollouts, strict=True):
        assert resumed["token"]["attempt_id"] != continuous["token"]["attempt_id"]
        _assert_tree_equal(
            {k: v for k, v in resumed.items() if k != "token"},
            {k: v for k, v in continuous.items() if k != "token"},
        )
    for resumed, continuous in zip(resumed_results, continuous_results, strict=True):
        assert resumed["ack"]["token"]["attempt_id"] != continuous["ack"]["token"]["attempt_id"]
        _assert_tree_equal(
            {k: v for k, v in resumed.items() if k != "ack"},
            {k: v for k, v in continuous.items() if k != "ack"},
        )
    for resumed, continuous in zip(resumed_states, continuous_states, strict=True):
        assert resumed["step"] == 2
        _assert_tree_equal(resumed, continuous)
