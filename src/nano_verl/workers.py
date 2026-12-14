"""Ray owns actor lifetimes; PyTorch DDP owns gradient collectives."""

from __future__ import annotations

import contextlib
import os
import random
import socket
import time
import uuid
from datetime import timedelta
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from nano_verl.algorithms import grpo_loss
from nano_verl.config import TrainConfig
from nano_verl.lifecycle_io import fsync_directory, write_json
from nano_verl.models import build_model, build_tokenizer, generate_rollout, response_log_probs
from nano_verl.protocol import RequestToken, WorkerUpdateGuard
from nano_verl.supervisor import Supervisor


class TrainingWorker:
    def __init__(self, rank: int, config: dict[str, Any], context: dict | None = None):
        self.rank = rank
        self.config = TrainConfig.from_dict(config)
        self.device = self.config.device
        self.context = context or {"run_id": "standalone", "attempt_id": "a-" + uuid.uuid4().hex}
        self.guard = WorkerUpdateGuard(
            self.context["run_id"], self.context["attempt_id"], rank=rank
        )
        self.used = False
        self.loaded = False
        self.events = None
        self.supervisor = None
        if self.context.get("run_dir"):
            from nano_verl.events import EventRecorder

            self.events = EventRecorder(
                self.context["run_dir"],
                self.context["attempt_id"],
                rank=rank,
                limit=self.config.event_limit,
                enabled=self.config.detailed_tracing,
            )
        if self.context.get("supervisor_path"):
            import ray

            self.supervisor = Supervisor(
                self.context["supervisor_path"], self.context["supervisor_nonce"]
            )
            actor_id = ray.get_runtime_context().get_actor_id()
            self.supervisor.register_actor(self.context["actor_name"], actor_id, rank=rank)
            self.supervisor.register_process(actor_id, os.getpid(), kind="ray-worker")
            if self.supervisor.read()["state"] != "monitoring":
                raise RuntimeError("Attempt ended during Worker construction")
        torch.set_num_threads(self.config.threads_per_worker)

    @property
    def policy_version(self):
        return self.guard.policy_version

    def identity(self):
        import ray

        return {
            "rank": self.rank,
            "pid": os.getpid(),
            "actor_id": ray.get_runtime_context().get_actor_id(),
            "run_id": self.context["run_id"],
            "attempt_id": self.context["attempt_id"],
        }

    def _stage(self, name, token=None, step=None):
        return (
            self.events.stage(name, token=token, step_num=step)
            if self.events
            else contextlib.nullcontext()
        )

    def endpoint(self) -> tuple[str, int]:

        if self.rank != 0:
            raise ValueError("only rank 0 owns the rendezvous endpoint")
        self.tcp_store = dist.TCPStore(
            "127.0.0.1",
            0,
            self.config.world_size,
            True,
            timeout=timedelta(seconds=self.config.init_timeout_s),
            wait_for_workers=False,
        )
        return "127.0.0.1", self.tcp_store.port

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
        rendezvous = (
            self.tcp_store
            if self.rank == 0
            else dist.TCPStore(
                host, port, cfg.world_size, False, timeout=timedelta(seconds=cfg.init_timeout_s)
            )
        )
        dist.init_process_group(
            "nccl" if self.device == "cuda" else "gloo",
            store=rendezvous,
            rank=self.rank,
            world_size=cfg.world_size,
            timeout=timedelta(seconds=cfg.phase_timeout_s),
        )
        self.tokenizer = build_tokenizer(cfg.to_dict())
        self.module = build_model(cfg.to_dict()).to(device=self.device, dtype=torch.float32)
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
        from nano_verl.inputs import worker_fingerprints

        fingerprints = worker_fingerprints(cfg, self.tokenizer)
        expected = self.context.get("metadata")
        if expected and any(expected[name] != value for name, value in fingerprints.items()):
            raise ValueError("Worker model/tokenizer/code/config differs from validated input")
        return {
            **fingerprints,
            "rank": self.rank,
            "pid": os.getpid(),
            "device": self.device,
            "backend": dist.get_backend(),
            "ddp": isinstance(self.model, DistributedDataParallel),
            "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid)
            if self.device == "cuda"
            else None,
            "host": socket.gethostname(),
            **self.identity(),
        }

    def rollout(self, rows: list[dict[str, Any]], request: dict) -> dict[str, Any]:
        token = RequestToken.from_dict(request)
        self.guard.validate_rollout(token)
        self.used = True
        prompts = [r["prompt"] for r in rows]
        for prompt in prompts:
            if len(self.tokenizer.encode(prompt)) > self.config.max_prompt_tokens:
                raise ValueError("prompt exceeds max_prompt_tokens; shorten data explicitly")
        with self._stage("rollout", token):
            self.module.eval()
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
            "token": token.to_dict(),
            "dropped_events": self.events.dropped if self.events else 0,
        }

    def update(
        self, batch: dict[str, torch.Tensor], global_tokens: int, request: dict
    ) -> dict[str, Any]:
        token = RequestToken.from_dict(request)
        self.used = True
        with self._stage("update", token):
            result, ack = self.guard.execute_update(
                token, lambda: self._update(batch, global_tokens)
            )
        return {
            **result,
            "ack": ack.to_dict(),
            "policy_version": self.policy_version,
            "dropped_events": self.events.dropped if self.events else 0,
        }

    def _update(self, batch, global_tokens):
        fault = self.context.get("fault_plan") or {}
        if (
            fault.get("kind") == "phase_stall"
            and fault.get("step") == self.policy_version + 1
            and fault.get("rank", 0) == self.rank
        ):
            if self.supervisor:
                self.supervisor.record_fault(
                    "phase_stall", step=self.policy_version + 1, rank=self.rank
                )
            time.sleep(self.config.phase_timeout_s + self.config.cleanup_timeout_s + 2)
        data = {key: value.to(self.device) for key, value in batch.items()}
        actual = torch.tensor(
            int(data["response_mask"].sum()), device=self.device, dtype=torch.long
        )
        dist.all_reduce(actual, op=dist.ReduceOp.SUM)
        valid = torch.tensor(
            int(int(actual) > 0 and int(actual) == global_tokens), device=self.device
        )
        dist.all_reduce(valid, op=dist.ReduceOp.MIN)
        if not valid.item():
            raise ValueError("global valid token count does not match rank masks")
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
        return {
            "rank": self.rank,
            "loss": sum(losses) / len(losses),
            "grad_norm": grad_norm,
            "tokens": int(data["response_mask"].sum()),
        }

    def save_state(self, directory, step):
        from pathlib import Path

        if self.policy_version != step:
            raise ValueError("cannot save an unconfirmed local version")
        folder = Path(directory) / f"rank_{self.rank:04d}"
        folder.mkdir()
        numpy_state = np.random.get_state()
        rng = {
            "python": random.getstate(),
            "numpy": [
                numpy_state[0],
                numpy_state[1].tolist(),
                numpy_state[2],
                numpy_state[3],
                numpy_state[4],
            ],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if self.device == "cuda" else [],
        }
        states = {
            "model": {k: v.detach().cpu() for k, v in self.module.state_dict().items()},
            "optimizer": self.optimizer.state_dict(),
            "rng": rng,
        }
        with self._stage("save", step=step):
            for name, state in states.items():
                with (folder / f"{name}.pt").open("xb") as stream:
                    torch.save(state, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
            write_json(
                folder / "state.json",
                {
                    "schema_version": 2,
                    "rank": self.rank,
                    "step_num": step,
                    "policy_version": step,
                    "components": ["model", "optimizer", "rng"],
                },
            )
            fsync_directory(folder)
        return {"rank": self.rank, "step_num": step}

    def load_state(self, manifest):
        from pathlib import Path

        from nano_verl.storage import file_hash

        if self.used or self.loaded:
            raise ValueError("cannot load into a used Worker")
        step = manifest["step_num"]
        directory = Path(manifest["directory"]) / f"rank_{self.rank:04d}"
        loaded = {}
        with self._stage("load", step=step):
            for name in ["model", "optimizer", "rng"]:
                path = directory / f"{name}.pt"
                expected = manifest["files"][f"rank_{self.rank:04d}/{name}.pt"]["sha256"]
                if file_hash(path) != expected:
                    raise ValueError(f"checkpoint changed during load: {name}")
                loaded[name] = torch.load(path, map_location="cpu", weights_only=True)
            self.module.load_state_dict(loaded["model"])
            self.optimizer.load_state_dict(loaded["optimizer"])
            # Optimizer.load_state_dict casts parameter state to the parameter
            # device while preserving CPU step counters for non-capturable AdamW.
            rng = loaded["rng"]
            random.setstate(rng["python"])
            n = rng["numpy"]
            np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
            torch.set_rng_state(rng["torch"])
            if self.device == "cuda":
                torch.cuda.set_rng_state_all(rng["cuda"])
            self.guard = WorkerUpdateGuard(
                self.context["run_id"],
                self.context["attempt_id"],
                rank=self.rank,
                policy_version=step,
            )
            dist.barrier()
            self.loaded = True
        return {"rank": self.rank, "policy_version": step}


class GroupCallError(RuntimeError):
    def __init__(self, method, rank, error, partial_results):
        super().__init__(f"{method} failed on rank {rank}: {type(error).__name__}: {error}")
        self.rank = rank
        self.method = method
        self.partial_results = partial_results


class WorkerGroup:
    def __init__(self, config: TrainConfig, context: dict | None = None):
        self.config = config
        self.world_size = config.world_size
        self.workers: list[Any] = []
        self.placement = None
        self.owns_ray = False
        self.context = context or {
            "run_id": "standalone-" + uuid.uuid4().hex[:8],
            "attempt_id": "a-" + uuid.uuid4().hex,
        }
        self.supervisor = (
            Supervisor(self.context["supervisor_path"], self.context["supervisor_nonce"])
            if self.context.get("supervisor_path")
            else None
        )
        self.worker_info = []
        self.cleanup_errors = []

    def __enter__(self):
        os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
        runtime = self.context.get("ray") or {}
        # Ray reads its authentication environment during import.
        if runtime.get("token_path"):
            os.environ.pop("RAY_AUTH_TOKEN", None)
            os.environ["RAY_AUTH_TOKEN_PATH"] = runtime["token_path"]
            os.environ["RAY_AUTH_MODE"] = "token"
        import ray
        from ray.util.placement_group import placement_group
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

        try:
            if not ray.is_initialized():
                address = runtime.get("address") or self.config.ray_address or "local"
                ray.init(
                    address=address,
                    namespace=runtime.get("namespace", "nano-" + self.context["attempt_id"]),
                    include_dashboard=False,
                    log_to_driver=False,
                    **({"object_store_memory": 128 * 1024 * 1024} if address == "local" else {}),
                )
                self.owns_ray = True
            per_worker = {"CPU": self.config.threads_per_worker}
            if self.config.device == "cuda":
                per_worker["GPU"] = 1
            # Checkpoint paths are shared locally. Multi-node deployment requires shared storage.
            self.placement = placement_group(
                [per_worker.copy() for _ in range(self.world_size)],
                strategy="STRICT_PACK",
                name="nv-" + self.context["attempt_id"] + "-workers",
            )
            if self.supervisor:
                self.supervisor.register_placement(self.placement.id.hex())
            ray.get(self.placement.ready(), timeout=self.config.timeout_seconds)
            remote = ray.remote(max_restarts=0, max_task_retries=0)(TrainingWorker)
            fault = self.context.get("fault_plan") or {}
            for rank in range(self.world_size):
                try:
                    if fault.get("kind") == "actor_create_failure" and rank == 1:
                        if self.supervisor:
                            self.supervisor.record_fault("actor_create_failure", step=1, rank=rank)
                        raise RuntimeError("injected F01: creating the second Actor failed")
                    name = f"nv-{self.context['attempt_id']}-r{rank}"
                    worker = remote.options(
                        name=name,
                        num_cpus=self.config.threads_per_worker,
                        num_gpus=1 if self.config.device == "cuda" else 0,
                        scheduling_strategy=PlacementGroupSchedulingStrategy(
                            placement_group=self.placement,
                            placement_group_bundle_index=rank,
                        ),
                    ).remote(rank, self.config.to_dict(), {**self.context, "actor_name": name})
                    self.workers.append(worker)
                    if self.supervisor:
                        self.supervisor.register_actor(name, worker._actor_id.hex(), rank=rank)
                    self.worker_info.append(
                        ray.get(worker.identity.remote(), timeout=self.config.init_timeout_s)
                    )
                except Exception as error:
                    raise GroupCallError("create actor", rank, error, {}) from error
            host, port = ray.get(
                self.workers[0].endpoint.remote(), timeout=self.config.timeout_seconds
            )
            self.worker_info = self.call(
                "initialize", [(host, port)] * self.world_size, timeout=self.config.init_timeout_s
            )
            return self
        except BaseException as error:
            if self.supervisor and self.supervisor.read()["request"] is None:
                self.supervisor.finish(
                    "failed",
                    f"initialization: {type(error).__name__}: {error}",
                    rank=getattr(error, "rank", None),
                )
            self.close()
            raise

    def call(self, method: str, args: list[tuple], *, timeout: float | None = None) -> list[Any]:
        import ray

        if len(args) != self.world_size:
            raise ValueError("each rank needs one call argument tuple")
        if method in {"rollout", "update"}:
            position = 1 if method == "rollout" else 2
            versions = [row[position] for row in args]
            if all(type(v) is int for v in versions):
                if len(set(versions)) != 1:
                    raise ValueError("rank versions must agree")
                v = versions[0]
                token = RequestToken(
                    self.context["run_id"],
                    self.context["attempt_id"],
                    v + 1,
                    v,
                    method + "-" + uuid.uuid4().hex,
                ).to_dict()
                args = [(*row[:position], token, *row[position + 1 :]) for row in args]
        if self.supervisor and self.supervisor.read()["state"] != "monitoring":
            raise RuntimeError("Attempt is not active")
        futures = [getattr(w, method).remote(*a) for w, a in zip(self.workers, args, strict=True)]
        pending = {ref: rank for rank, ref in enumerate(futures)}
        results = {}
        deadline = time.monotonic() + (timeout or self.config.timeout_seconds)
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GroupCallError(
                    method,
                    sorted(pending.values()),
                    TimeoutError("operation deadline exceeded"),
                    results,
                )
            ready, _ = ray.wait(list(pending), num_returns=1, timeout=min(0.2, remaining))
            for ref in ready:
                rank = pending.pop(ref)
                try:
                    results[rank] = ray.get(ref)
                except Exception as error:
                    raise GroupCallError(method, rank, error, results) from error
        return [results[rank] for rank in range(self.world_size)]

    def rollout(self, rows, token):
        return self.call(
            "rollout",
            [(part, token.to_dict()) for part in rows],
            timeout=self.config.phase_timeout_s,
        )

    def update(self, batches, total_tokens, token):
        return self.call(
            "update",
            [(batch, total_tokens, token.to_dict()) for batch in batches],
            timeout=self.config.phase_timeout_s,
        )

    def save_states(self, directory, step):
        return self.call(
            "save_state",
            [(str(directory), step)] * self.world_size,
            timeout=self.config.save_timeout_s,
        )

    def load_states(self, manifest):
        return self.call(
            "load_state", [(manifest,)] * self.world_size, timeout=self.config.init_timeout_s
        )

    def terminate_rank(self, rank):
        import ray

        if type(rank) is not int or not 0 <= rank < self.world_size:
            raise ValueError("invalid fault rank")
        ray.kill(self.workers[rank], no_restart=True)

    def close(self) -> None:
        import ray
        from ray.util.placement_group import remove_placement_group

        if ray.is_initialized():
            if self.supervisor is None:
                for worker in self.workers:
                    try:
                        ray.kill(worker, no_restart=True)
                    except Exception as error:
                        self.cleanup_errors.append(str(error))
                if self.placement is not None:
                    remove_placement_group(self.placement)
            if self.owns_ray:
                ray.shutdown()
        self.workers = []

    def __exit__(self, exc_type, error, traceback):
        if self.supervisor:
            if error is not None and self.supervisor.read()["request"] is None:
                self.supervisor.finish(
                    "failed", f"{type(error).__name__}: {error}", rank=getattr(error, "rank", None)
                )
            elif self.supervisor.read()["request"] is None:
                self.supervisor.finish(
                    "failed", "Controller left WorkerGroup without a finalization request"
                )
        self.close()
