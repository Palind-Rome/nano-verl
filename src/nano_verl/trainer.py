"""Synchronous controller: complete groups first, shard only after advantages."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from typing import Any

import torch
import torch.nn.functional as F

from nano_verl.algorithms import group_advantages
from nano_verl.config import TrainConfig
from nano_verl.data import load_dataset
from nano_verl.rewards import reward_rule
from nano_verl.storage import RunStore, atomic_json
from nano_verl.workers import WorkerGroup


def partition_indices(lengths: list[int], world_size: int, balance: str) -> list[list[int]]:
    """Equal sample count per rank preserves equal collective call counts."""
    if not lengths or len(lengths) % world_size:
        raise ValueError("batch size must be divisible by world size")
    size = len(lengths) // world_size
    if balance == "samples":
        return [list(range(rank * size, (rank + 1) * size)) for rank in range(world_size)]
    result: list[list[int]] = [[] for _ in range(world_size)]
    loads = [0] * world_size
    for index in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        rank = min(
            (r for r in range(world_size) if len(result[r]) < size), key=lambda r: (loads[r], r)
        )
        result[rank].append(index)
        loads[rank] += lengths[index]
    return result


def merge_rollouts(
    outputs: list[dict[str, Any]], version: int, *, reward_name: str = "numeric_answer"
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    if not outputs or any(o["policy_version"] != version for o in outputs):
        raise ValueError("rollout policy version mismatch")
    width = max(o["input_ids"].shape[1] for o in outputs)
    tensors: dict[str, list[torch.Tensor]] = {
        k: [] for k in ("input_ids", "attention_mask", "response_mask", "old_log_probs")
    }
    rows: list[dict[str, Any]] = []
    scorer = reward_rule(reward_name)
    for output in outputs:
        if len(output["responses"]) != len(output["rows"]):
            raise ValueError("rollout response count mismatch")
        for name in tensors:
            value = output[name]
            target_width = width if name in {"input_ids", "attention_mask"} else width - 1
            pad = output["pad_token_id"] if name == "input_ids" else 0
            tensors[name].append(F.pad(value, (0, target_width - value.shape[1]), value=pad))
        for row, response in zip(output["rows"], output["responses"], strict=True):
            rows.append(
                {
                    **row,
                    "response": response,
                    "rank": output["rank"],
                    "policy_version": version,
                    "reward": scorer(response, row["answer"]),
                }
            )
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicated sample identifier")
    data = {name: torch.cat(parts, dim=0) for name, parts in tensors.items()}
    rewards = torch.tensor([r["reward"] for r in rows], dtype=torch.float32)
    data["advantages"] = group_advantages(rewards, [r["group_id"] for r in rows])
    for row, advantage in zip(rows, data["advantages"].tolist(), strict=True):
        row["advantage"] = advantage
    return data, rows


class Trainer:
    def __init__(self, config: TrainConfig, store: RunStore, resume: bool = False):
        self.config = config
        self.store = store
        self.resume = resume
        self.interrupted = False
        self.swanlab = None

    def _signal(self, *_):
        self.interrupted = True

    def _logger(self):
        if self.config.logging == "swanlab":
            import swanlab

            swanlab.init(
                project=self.config.swanlab_project,
                experiment_name=self.store.run_id,
                config=self.config.to_dict(),
                mode=self.config.swanlab_mode,
                logdir=str(self.store.path / "swanlab"),
            )
            self.swanlab = swanlab

    def run(self) -> None:
        store = self.store
        previous_handlers = {}
        with store.lock():
            try:
                for signum in (signal.SIGINT, signal.SIGTERM):
                    previous_handlers[signum] = signal.signal(signum, self._signal)
                self._run_locked()
            except BaseException as error:
                # Never continue from a partially updated process group.
                store.status(
                    state="failed", phase="failed", error=f"{type(error).__name__}: {error}"
                )
                store.event("failed", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                for signum, handler in previous_handlers.items():
                    signal.signal(signum, handler)
                if self.swanlab is not None:
                    self.swanlab.finish()

    def _run_locked(self) -> None:
        cfg, store = self.config, self.store
        dataset = load_dataset(cfg.data_path, numeric_answers=cfg.reward_rule != "exact_match")
        data_hash = hashlib.sha256(json.dumps(dataset, sort_keys=True).encode()).hexdigest()
        metadata = {"config_hash": cfg.compatibility_hash(), "data_hash": data_hash}
        step, cursor = 0, 0
        checkpoint = None
        if self.resume:
            checkpoint = store.load_checkpoint()
            if any(checkpoint.get(k) != v for k, v in metadata.items()):
                raise ValueError("checkpoint config/data do not match the experiment")
            step, cursor = checkpoint["step"], checkpoint["cursor"]
            if cfg.steps <= step:
                raise ValueError("resume target steps must be greater than checkpoint step")
            store.trim_after(step)
            (store.path / "stop.request").unlink(missing_ok=True)
        elif (store.path / "checkpoints" / "latest.json").exists() or (
            store.path / "metrics.jsonl"
        ).exists():
            raise ValueError("run already has training records; use resume or a new run id")
        atomic_json(store.path / "config.json", cfg.to_dict())
        store.status(
            state="running",
            phase="initializing",
            step=step,
            total_steps=cfg.steps,
            error=None,
            pid=os.getpid(),
        )
        store.event("resume" if self.resume else "started", step=step)
        self._logger()
        deadline = time.monotonic() + cfg.max_minutes * 60
        with WorkerGroup(cfg) as group:
            store.status(workers=group.worker_info)
            tokenizer_hashes = {worker["tokenizer_hash"] for worker in group.worker_info}
            if len(tokenizer_hashes) != 1:
                raise ValueError("workers loaded different tokenizers")
            metadata["tokenizer_hash"] = next(iter(tokenizer_hashes))
            if checkpoint and checkpoint.get("tokenizer_hash") != metadata["tokenizer_hash"]:
                raise ValueError("checkpoint tokenizer differs from the current model tokenizer")
            if checkpoint:
                group.call("load", [(checkpoint["directory"], step)] * cfg.world_size)
            stopped = False
            while step < cfg.steps:
                if (
                    self.interrupted
                    or (store.path / "stop.request").exists()
                    or time.monotonic() >= deadline
                ):
                    stopped = True
                    store.status(state="stopping", phase="stopping")
                    break
                started = time.perf_counter()
                next_step = step + 1
                samples = []
                for index in range(cfg.prompts_per_step):
                    row = dataset[(cursor + index) % len(dataset)]
                    gid = f"{next_step}-{index}-{row['id']}"
                    for repetition in range(cfg.group_size):
                        samples.append(
                            {
                                **row,
                                "group_id": gid,
                                "sample_id": f"{gid}-{repetition}",
                                "step": next_step,
                            }
                        )
                each = len(samples) // cfg.world_size
                shards = [samples[i * each : (i + 1) * each] for i in range(cfg.world_size)]
                store.status(phase="rollout")
                outputs = group.call("rollout", [(shard, step) for shard in shards])
                rollout_seconds = time.perf_counter() - started
                store.status(phase="reward_and_advantage")
                data, traces = merge_rollouts(outputs, step, reward_name=cfg.reward_rule)
                global_tokens = int(data["response_mask"].sum())
                lengths = data["attention_mask"].sum(dim=1).tolist()
                partitions = partition_indices(lengths, cfg.world_size, cfg.balance)
                updates = []
                for indexes in partitions:
                    local_width = max(lengths[index] for index in indexes)
                    shard = {}
                    for key, value in data.items():
                        selected = value[indexes]
                        if key in {"input_ids", "attention_mask"}:
                            selected = selected[:, :local_width]
                        elif key in {"response_mask", "old_log_probs"}:
                            selected = selected[:, : local_width - 1]
                        shard[key] = selected
                    updates.append(shard)
                for rank, indexes in enumerate(partitions):
                    for index in indexes:
                        traces[index]["update_rank"] = rank
                store.status(phase="update")
                update_started = time.perf_counter()
                results = group.call("update", [(batch, global_tokens, step) for batch in updates])
                if any(r["policy_version"] != next_step for r in results):
                    raise ValueError("ranks did not finish the same policy update")
                step = next_step
                cursor += cfg.prompts_per_step
                metric = {
                    "step": step,
                    "reward_mean": sum(r["reward"] for r in traces) / len(traces),
                    "loss": sum(r["loss"] for r in results) / cfg.world_size,
                    "grad_norm": results[0]["grad_norm"],
                    "tokens": global_tokens,
                    "rollout_seconds": rollout_seconds,
                    "update_seconds": time.perf_counter() - update_started,
                    "step_seconds": time.perf_counter() - started,
                    "rank_tokens": [r["tokens"] for r in results],
                    "zero_advantage_fraction": float((data["advantages"] == 0).float().mean()),
                }
                metric["tokens_per_second"] = global_tokens / max(metric["step_seconds"], 1e-9)
                store.append("metrics", [metric])
                store.append("samples", traces)
                if self.swanlab:
                    self.swanlab.log(
                        {k: v for k, v in metric.items() if isinstance(v, (float, int))}, step=step
                    )
                if step % cfg.checkpoint_every == 0:
                    store.status(phase="checkpoint")
                    group_path = store.save_checkpoint(group, step, {**metadata, "cursor": cursor})
                    store.event("checkpoint", step=step, path=group_path.name)
                store.status(step=step, phase="ready")
                print(json.dumps(metric, ensure_ascii=False), flush=True)
            # Final checkpoint also handles a stop before the first update.
            store.status(phase="checkpoint")
            store.save_checkpoint(group, step, {**metadata, "cursor": cursor})
            store.status(state="stopped" if stopped else "completed", phase="idle", step=step)
            store.event("stopped" if stopped else "completed", step=step)
