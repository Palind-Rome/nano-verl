"""Ray owns actor lifetimes; PyTorch DDP owns gradient collectives."""

from __future__ import annotations

import hashlib
import json
import os
import random
import socket
from datetime import timedelta
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from nano_verl.algorithms import grpo_loss
from nano_verl.config import TrainConfig
from nano_verl.models import build_model, build_tokenizer, generate_rollout, response_log_probs


class TrainingWorker:
    def __init__(self, rank: int, config: dict[str, Any]):
        self.rank = rank
        self.config = TrainConfig.from_dict(config)
        self.device = self.config.device
        self.policy_version = 0
        torch.set_num_threads(self.config.threads_per_worker)

    def endpoint(self) -> tuple[str, int]:
        import ray

        with socket.socket() as sock:
            sock.bind(("", 0))
            return ray.util.get_node_ip_address(), sock.getsockname()[1]

    def initialize(self, host: str, port: int) -> dict[str, Any]:
        cfg = self.config
        if self.device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            torch.cuda.set_device(0)  # Ray exposes exactly one assigned GPU per worker.
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(cfg.seed)
        dist.init_process_group(
            "nccl" if self.device == "cuda" else "gloo",
            init_method=f"tcp://{host}:{port}",
            rank=self.rank,
            world_size=cfg.world_size,
            timeout=timedelta(seconds=cfg.timeout_seconds),
        )
        self.tokenizer = build_tokenizer(cfg.to_dict())
        self.module = build_model(cfg.to_dict()).to(self.device)
        self.model = DistributedDataParallel(
            self.module,
            device_ids=[0] if self.device == "cuda" else None,
            broadcast_buffers=False,
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.learning_rate, weight_decay=0.0
        )
        # Same initial parameters, independent and resumable sampling streams.
        random.seed(cfg.seed + self.rank)
        np.random.seed(cfg.seed + self.rank)
        torch.manual_seed(cfg.seed + self.rank)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(cfg.seed + self.rank)
        vocabulary = (
            self.tokenizer.tokenizer.get_vocab()
            if hasattr(self.tokenizer, "tokenizer")
            else self.tokenizer._characters
        )
        tokenizer_hash = hashlib.sha256(
            json.dumps(
                {
                    "vocabulary": vocabulary,
                    "pad": self.tokenizer.pad_token_id,
                    "bos": self.tokenizer.bos_token_id,
                    "eos": self.tokenizer.eos_token_id,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        return {
            "tokenizer_hash": tokenizer_hash,
            "rank": self.rank,
            "pid": os.getpid(),
            "device": self.device,
            "host": socket.gethostname(),
        }

    def rollout(self, rows: list[dict[str, Any]], version: int) -> dict[str, Any]:
        if version != self.policy_version:
            raise ValueError("stale policy version at rollout boundary")
        prompts = [r["prompt"] for r in rows]
        for prompt in prompts:
            if len(self.tokenizer.encode(prompt)) > self.config.max_prompt_tokens:
                raise ValueError("prompt exceeds max_prompt_tokens; shorten data explicitly")
        trajectory = generate_rollout(
            self.module,
            self.tokenizer,
            prompts,
            self.config.max_new_tokens,
            self.config.temperature,
            self.device,
        )
        with torch.no_grad():
            old = response_log_probs(
                self.module,
                trajectory["input_ids"].to(self.device),
                trajectory["attention_mask"].to(self.device),
                temperature=self.config.temperature,
            )
        return {
            **trajectory,
            "old_log_probs": old.cpu(),
            "rows": rows,
            "rank": self.rank,
            "policy_version": self.policy_version,
            "pad_token_id": self.tokenizer.pad_token_id,
        }

    def update(
        self, batch: dict[str, torch.Tensor], global_tokens: int, version: int
    ) -> dict[str, Any]:
        if version != self.policy_version:
            raise ValueError("stale policy version at update boundary")
        data = {key: value.to(self.device) for key, value in batch.items()}
        self.model.train()
        losses = []
        grad_norm = 0.0
        for _ in range(self.config.update_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            logp = response_log_probs(
                self.model,
                data["input_ids"],
                data["attention_mask"],
                temperature=self.config.temperature,
            )
            loss = grpo_loss(
                logp,
                data["old_log_probs"],
                data["advantages"],
                data["response_mask"],
                self.config.clip_ratio,
                global_tokens,
                self.config.world_size,
            )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.gradient_clip
            )
            finite = torch.tensor(int(torch.isfinite(norm)), device=self.device)
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError("non-finite distributed gradient; step was not committed")
            self.optimizer.step()
            losses.append(float(loss.detach().cpu()))
            grad_norm = float(norm.detach().cpu())
        self.policy_version += 1
        return {
            "rank": self.rank,
            "loss": sum(losses) / len(losses),
            "grad_norm": grad_norm,
            "tokens": int(data["response_mask"].sum()),
            "policy_version": self.policy_version,
        }

    def save(self, directory: str, step: int) -> str:
        from pathlib import Path

        if self.policy_version != step:
            raise ValueError("cannot save an inconsistent step")
        state = {
            "model": {k: v.detach().cpu() for k, v in self.module.state_dict().items()},
            "optimizer": self.optimizer.state_dict(),
            "step": step,
            "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if self.device == "cuda" else None,
        }
        name = f"rank_{self.rank}.pt"
        with (Path(directory) / name).open("wb") as file:
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
        return name

    def load(self, directory: str, step: int) -> None:
        from pathlib import Path

        # Only local run checkpoints whose hashes were validated by RunStore are accepted.
        state = torch.load(
            Path(directory) / f"rank_{self.rank}.pt", map_location="cpu", weights_only=False
        )
        if state["step"] != step:
            raise ValueError("rank checkpoint step differs from manifest")
        self.module.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        for value in self.optimizer.state.values():
            for key, tensor in value.items():
                if isinstance(tensor, torch.Tensor):
                    value[key] = tensor.to(self.device)
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if self.device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        self.policy_version = step
        dist.barrier()


class WorkerGroup:
    def __init__(self, config: TrainConfig):
        self.config = config
        self.world_size = config.world_size
        self.workers: list[Any] = []
        self.placement = None
        self.owns_ray = False

    def __enter__(self):
        import ray
        from ray.util.placement_group import placement_group
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

        try:
            if not ray.is_initialized():
                ray.init(
                    address=self.config.ray_address, include_dashboard=False, log_to_driver=False
                )
                self.owns_ray = True
            per_worker = {"CPU": self.config.threads_per_worker}
            if self.config.device == "cuda":
                per_worker["GPU"] = 1
            # Checkpoint paths are shared locally. Multi-node deployment requires shared storage.
            self.placement = placement_group(
                [per_worker.copy() for _ in range(self.world_size)], strategy="STRICT_PACK"
            )
            ray.get(self.placement.ready(), timeout=self.config.timeout_seconds)
            remote = ray.remote(max_restarts=0, max_task_retries=0)(TrainingWorker)
            self.workers = [
                remote.options(
                    num_cpus=self.config.threads_per_worker,
                    num_gpus=1 if self.config.device == "cuda" else 0,
                    scheduling_strategy=PlacementGroupSchedulingStrategy(
                        placement_group=self.placement,
                        placement_group_bundle_index=rank,
                    ),
                ).remote(rank, self.config.to_dict())
                for rank in range(self.world_size)
            ]
            host, port = ray.get(
                self.workers[0].endpoint.remote(), timeout=self.config.timeout_seconds
            )
            self.worker_info = self.call("initialize", [(host, port)] * self.world_size)
            return self
        except BaseException:
            self.close()
            raise

    def call(self, method: str, args: list[tuple]) -> list[Any]:
        import ray

        if len(args) != self.world_size:
            raise ValueError("each rank needs one call argument tuple")
        futures = [getattr(w, method).remote(*a) for w, a in zip(self.workers, args, strict=True)]
        return ray.get(futures, timeout=self.config.timeout_seconds)

    def save(self, directory: str, step: int) -> list[str]:
        return self.call("save", [(directory, step)] * self.world_size)

    def close(self) -> None:
        import ray
        from ray.util.placement_group import remove_placement_group

        if ray.is_initialized():
            for worker in self.workers:
                try:
                    ray.kill(worker, no_restart=True)
                except Exception:
                    pass
            if self.placement is not None:
                remove_placement_group(self.placement)
            if self.owns_ray:
                ray.shutdown()
        self.workers = []

    def __exit__(self, *_):
        self.close()
