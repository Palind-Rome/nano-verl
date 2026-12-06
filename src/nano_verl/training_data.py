"""Complete logical groups, immutable sample identities, and inspectable tensors."""

from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn.functional as F

from nano_verl.algorithms import group_advantages
from nano_verl.protocol import RequestToken
from nano_verl.rewards import reward_rule


def build_step_rows(
    dataset, cursor, *, token: RequestToken, prompts_per_step: int, group_size: int, world_size: int
):
    if not dataset or type(cursor) is not int or cursor < 0:
        raise ValueError("dataset and nonnegative cursor are required")
    for value, minimum in [(prompts_per_step, 1), (group_size, 2), (world_size, 1)]:
        if type(value) is not int or value < minimum:
            raise ValueError("invalid P/G/W")
    if prompts_per_step * group_size % world_size:
        raise ValueError("P*G must be divisible by W; G alone need not be divisible")
    rows = []
    for index in range(prompts_per_step):
        prompt = dataset[(cursor + index) % len(dataset)]
        for sample in range(group_size):
            rows.append(
                {
                    **prompt,
                    "prompt_id": prompt["id"],
                    "run_id": token.run_id,
                    "attempt_id": token.attempt_id,
                    "step_num": token.step_num,
                    "sampling_version": token.policy_version,
                    "group_id": f"G{index:04d}",
                    "sample_id": f"S{index * group_size + sample:06d}",
                }
            )
    return rows


def validate_complete_groups(rows, expected_rows, token: RequestToken, group_size: int):
    if type(group_size) is not int or group_size < 2 or not expected_rows:
        raise ValueError("nonempty complete groups are required")
    expected = {r["sample_id"]: r for r in expected_rows}
    if len(expected) != len(expected_rows):
        raise ValueError("expected sample IDs are not unique")
    actual = [r.get("sample_id") for r in rows]
    if len(set(actual)) != len(actual) or set(actual) != set(expected):
        raise ValueError("missing, duplicate or unexpected sample")
    groups = defaultdict(list)
    identity = {
        "run_id": token.run_id,
        "attempt_id": token.attempt_id,
        "step_num": token.step_num,
        "sampling_version": token.policy_version,
    }
    for index, row in enumerate(rows):
        original = expected[row["sample_id"]]
        for name, value in identity.items():
            if type(row.get(name)) is not type(value) or row[name] != value:
                raise ValueError(f"sample {name} mismatch")
        for name in ("group_id", "prompt_id", "prompt", "answer"):
            if row.get(name) != original.get(name):
                raise ValueError(f"sample {name} changed during dispatch")
        groups[row["group_id"]].append(index)
    if any(len(indices) != group_size for indices in groups.values()):
        raise ValueError("each prompt must contain exactly G unique answers")
    return dict(groups)


def merge_and_score(
    outputs,
    *,
    token: RequestToken,
    expected_rows,
    group_size: int,
    world_size: int,
    reward: str = "numeric_answer",
    max_trace_tokens: int = 262144,
):
    if type(max_trace_tokens) is not int or max_trace_tokens < 1:
        raise ValueError("max_trace_tokens must be positive")
    if (
        type(world_size) is not int
        or world_size < 1
        or any(type(o.get("rank")) is not int for o in outputs)
    ):
        raise ValueError("world_size and ranks must be integers")
    if len(outputs) != world_size or sorted(o.get("rank", -1) for o in outputs) != list(
        range(world_size)
    ):
        raise ValueError("rollout must include each rank exactly once")
    if not expected_rows or len(expected_rows) % world_size:
        raise ValueError("expected batch must divide equally across ranks")
    tensors = {
        name: [] for name in ("input_ids", "attention_mask", "response_mask", "old_log_probs")
    }
    rows = []
    width = 0
    for output in outputs:
        if (
            RequestToken.from_dict(output["token"]) != token
            or output["policy_version"] != token.policy_version
        ):
            raise ValueError("rollout request token or policy version mismatch")
        ids = output["input_ids"]
        attention, mask, old = (
            output[name] for name in ("attention_mask", "response_mask", "old_log_probs")
        )
        if any(value.device.type != "cpu" for value in (ids, attention, mask, old)):
            raise ValueError("rollout wire tensors must reside on CPU")
        if ids.ndim != 2 or ids.dtype != torch.long or ids.shape[1] < 2:
            raise ValueError("input_ids must be int64 [N,L], L>=2")
        if torch.any(ids < 0):
            raise ValueError("token IDs must be nonnegative")
        n, length = ids.shape
        if (
            n != len(expected_rows) // world_size
            or len(output["rows"]) != n
            or len(output["responses"]) != n
            or len(output["prompt_lengths"]) != n
        ):
            raise ValueError("rollout row count mismatch")
        if attention.shape != ids.shape or mask.shape != (n, length - 1) or old.shape != mask.shape:
            raise ValueError("token, mask or old_logprob shape mismatch")
        if not torch.all((attention == 0) | (attention == 1)) or not torch.all(
            (mask == 0) | (mask == 1)
        ):
            raise ValueError("masks must be binary")
        if not old.is_floating_point() or not torch.isfinite(old[mask.bool()]).all():
            raise ValueError("active old_logprob is missing or nonfinite")
        for index, (row, response, prefix) in enumerate(
            zip(output["rows"], output["responses"], output["prompt_lengths"], strict=True)
        ):
            valid = int(attention[index].sum())
            if type(prefix) is not int or not 1 <= prefix < valid or not isinstance(response, str):
                raise ValueError("invalid prompt length or response")
            expected_attention = torch.arange(length) < valid
            expected_mask = (torch.arange(length - 1) >= prefix - 1) & (
                torch.arange(length - 1) < valid - 1
            )
            if not torch.equal(
                attention[index].bool().cpu(), expected_attention
            ) or not torch.equal(mask[index].bool().cpu(), expected_mask):
                raise ValueError(
                    "response mask must contain generated tokens, including EOS, and exclude prompt/padding"
                )
            rows.append(
                {
                    **row,
                    "response": response,
                    "rollout_rank": output["rank"],
                    "prompt_length": prefix,
                }
            )
        width = max(width, length)
    if width * len(expected_rows) > max_trace_tokens:
        raise ValueError(
            "record capture token budget exceeded; reduce batch/length or set an explicit larger budget"
        )
    groups = validate_complete_groups(rows, expected_rows, token, group_size)
    if len({o["pad_token_id"] for o in outputs}) != 1:
        raise ValueError("workers disagree on padding token")
    for output in outputs:
        for name in tensors:
            value = output[name].detach().cpu()
            target = width if name in {"input_ids", "attention_mask"} else width - 1
            fill = output["pad_token_id"] if name == "input_ids" else 0
            tensors[name].append(F.pad(value, (0, target - value.shape[1]), value=fill))
    batch = {name: torch.cat(parts) for name, parts in tensors.items()}
    scorer = reward_rule(reward)
    rewards = torch.tensor(
        [scorer(row["response"], row["answer"]) for row in rows], dtype=torch.float32
    )
    batch["advantages"] = group_advantages(rewards, [row["group_id"] for row in rows])
    total_tokens = int(batch["response_mask"].sum())
    if total_tokens <= 0:
        raise ValueError("global valid token count must be positive")
    traces = []
    for index, row in enumerate(rows):
        group_rewards = rewards[groups[row["group_id"]]]
        mask = batch["response_mask"][index].bool().tolist()
        old = batch["old_log_probs"][index].tolist()
        traces.append(
            {
                **row,
                "schema_version": 2,
                "token_ids": batch["input_ids"][index].tolist(),
                "attention_mask": batch["attention_mask"][index].tolist(),
                "response_mask": [0, *map(int, mask)],
                "old_logprob": [
                    None,
                    *[float(p) if active else None for p, active in zip(old, mask, strict=True)],
                ],
                "reward": float(rewards[index]),
                "group_mean": float(group_rewards.mean()),
                "group_std": float(group_rewards.std(unbiased=False)),
                "advantage": float(batch["advantages"][index]),
                "epsilon": 1e-8,
                "reward_rule": reward,
                "sample_valid_tokens": sum(mask),
                "global_valid_tokens": total_tokens,
                "world_size": world_size,
                "record_status": "complete",
                "missing_fields": [],
            }
        )
    return batch, traces


def capture_failure_records(expected_rows, error):
    """Keep identities and explicit omissions; never substitute zero-valued results."""
    return [
        {
            **row,
            "schema_version": 2,
            "record_status": "incomplete",
            "failure_stage": "capture",
            "missing_fields": [
                "token_ids",
                "response_mask",
                "old_logprob",
                "reward",
                "advantage",
                "group_mean",
                "group_std",
            ],
            "error": f"{type(error).__name__}: {error}",
        }
        for row in expected_rows
    ]


def partition_indices(lengths, world_size, balance):
    if type(world_size) is not int or world_size < 1 or not lengths or len(lengths) % world_size:
        raise ValueError("batch size must be divisible by world_size")
    if balance not in {"samples", "tokens"}:
        raise ValueError("unknown assignment strategy")
    if any(type(length) is not int or length < 1 for length in lengths):
        raise ValueError("sequence lengths must be positive integers")
    per_rank = len(lengths) // world_size
    if balance == "samples":
        return [list(range(r * per_rank, (r + 1) * per_rank)) for r in range(world_size)]
    result, loads = [[] for _ in range(world_size)], [0] * world_size
    for index in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        rank = min(
            (r for r in range(world_size) if len(result[r]) < per_rank), key=lambda r: (loads[r], r)
        )
        result[rank].append(index)
        loads[rank] += lengths[index]
    return result


def assign_updates(batch, traces, world_size, balance="samples"):
    lengths = [int(value) for value in batch["attention_mask"].sum(1).tolist()]
    partitions = partition_indices(lengths, world_size, balance)
    total_tokens = int(batch["response_mask"].sum())
    if total_tokens <= 0 or len(traces) != len(lengths):
        raise ValueError("invalid update batch")
    shards = []
    for rank, indices in enumerate(partitions):
        width = max(lengths[index] for index in indices)
        shard = {}
        for name, value in batch.items():
            local = value[indices]
            if name in {"input_ids", "attention_mask"}:
                local = local[:, :width]
            elif name in {"response_mask", "old_log_probs"}:
                local = local[:, : width - 1]
            shard[name] = local
        rank_tokens = int(shard["response_mask"].sum())
        for index in indices:
            traces[index].update(
                update_rank=rank,
                rank_valid_tokens=rank_tokens,
                global_valid_tokens=total_tokens,
                world_size=world_size,
                loss_scale=world_size / total_tokens,
                update_padded_length=width,
            )
        shards.append(shard)
    return shards, total_tokens
