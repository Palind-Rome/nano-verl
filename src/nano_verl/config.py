"""Strict, serializable experiment configuration (no model imports)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from nano_verl.rewards import REWARD_RULES

CONTROL_FIELDS = {
    "steps",
    "max_minutes",
    "timeout_seconds",
    "logging",
    "swanlab_project",
    "swanlab_mode",
    "checkpoint_every",
    "ray_address",
    "init_timeout_s",
    "phase_timeout_s",
    "save_timeout_s",
    "heartbeat_interval_s",
    "heartbeat_timeout_s",
    "terminate_grace_s",
    "cleanup_timeout_s",
    "event_limit",
    "detailed_tracing",
}


@dataclass(frozen=True)
class TrainConfig:
    model: dict[str, Any] = field(default_factory=lambda: {"kind": "tiny", "hidden_size": 32})
    world_size: int = 2
    device: str = "cpu"
    steps: int = 10
    prompts_per_step: int = 4
    group_size: int = 4
    max_new_tokens: int = 8
    temperature: float = 1.0
    learning_rate: float = 1e-4
    clip_ratio: float = 0.2
    seed: int = 42
    checkpoint_every: int = 5
    timeout_seconds: float = 180.0
    data_path: str | None = None
    logging: str = "local"
    max_minutes: float = 30.0
    balance: str = "samples"
    ray_address: str | None = None
    threads_per_worker: int = 1
    max_prompt_tokens: int = 512
    gradient_clip: float = 1.0
    update_epochs: int = 1
    swanlab_project: str = "nano-verl"
    swanlab_mode: str = "offline"
    reward_rule: str = "numeric_answer"
    init_timeout_s: float = 120.0
    phase_timeout_s: float = 300.0
    save_timeout_s: float = 120.0
    heartbeat_interval_s: float = 2.0
    heartbeat_timeout_s: float = 10.0
    terminate_grace_s: float = 5.0
    cleanup_timeout_s: float = 30.0
    event_limit: int = 10000
    detailed_tracing: bool = True

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> TrainConfig:
        if not isinstance(value, dict):
            raise ValueError("configuration must be an object")
        unknown = set(value) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown configuration fields: {', '.join(sorted(unknown))}")
        obj = cls(**copy.deepcopy(value))
        if type(obj.detailed_tracing) is not bool:
            raise ValueError("detailed_tracing must be boolean")
        for name, low, high in [
            ("world_size", 1, 64),
            ("steps", 1, 1000000),
            ("prompts_per_step", 1, 4096),
            ("group_size", 2, 64),
            ("max_new_tokens", 1, 8192),
            ("checkpoint_every", 1, 1000000),
            ("threads_per_worker", 1, 64),
            ("max_prompt_tokens", 1, 32768),
            ("update_epochs", 1, 32),
            ("seed", 0, 2**31 - 1),
            ("event_limit", 1, 1000000),
        ]:
            n = getattr(obj, name)
            if type(n) is not int or not low <= n <= high:
                raise ValueError(f"{name} must be an integer between {low} and {high}")
        for name in [
            "temperature",
            "learning_rate",
            "timeout_seconds",
            "max_minutes",
            "gradient_clip",
            "init_timeout_s",
            "phase_timeout_s",
            "save_timeout_s",
            "heartbeat_interval_s",
            "heartbeat_timeout_s",
            "terminate_grace_s",
            "cleanup_timeout_s",
        ]:
            n = getattr(obj, name)
            if (
                isinstance(n, bool)
                or not isinstance(n, (int, float))
                or not math.isfinite(n)
                or n <= 0
            ):
                raise ValueError(f"{name} must be a finite positive number")
        if (
            obj.heartbeat_interval_s >= obj.heartbeat_timeout_s
            or obj.terminate_grace_s >= obj.cleanup_timeout_s
        ):
            raise ValueError(
                "heartbeat interval and termination grace must be smaller than their timeout"
            )
        if (
            isinstance(obj.clip_ratio, bool)
            or not isinstance(obj.clip_ratio, (float, int))
            or not 0 < obj.clip_ratio < 1
        ):
            raise ValueError("clip_ratio must be between 0 and 1")
        if not isinstance(obj.device, str) or obj.device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        if not isinstance(obj.balance, str) or obj.balance not in {"samples", "tokens"}:
            raise ValueError("balance must be samples or tokens")
        if obj.logging not in ("local", "swanlab") or obj.swanlab_mode not in ("offline", "cloud"):
            raise ValueError("logging must be local/swanlab; swanlab_mode must be offline/cloud")
        if not isinstance(obj.reward_rule, str) or obj.reward_rule not in REWARD_RULES:
            raise ValueError("reward_rule must name a registered local rule")
        for name in ("data_path", "ray_address"):
            v = getattr(obj, name)
            if v is not None and (not isinstance(v, str) or not v.strip()):
                raise ValueError(f"{name} must be a non-empty string or null")
        if not isinstance(obj.swanlab_project, str) or not obj.swanlab_project.strip():
            raise ValueError("swanlab_project must be a non-empty string")
        if not isinstance(obj.model, dict):
            raise ValueError("model must be an object")
        kind = obj.model.get("kind", "tiny")
        if not isinstance(kind, str) or kind not in {"tiny", "hf"}:
            raise ValueError("model.kind must be tiny or hf")
        allowed = {"kind", "path", "revision", "local_files_only", "hidden_size", "num_layers"}
        if set(obj.model) - allowed:
            raise ValueError("unknown model configuration fields")
        if kind == "hf" and (
            not isinstance(obj.model.get("path"), str) or not obj.model["path"].strip()
        ):
            raise ValueError("model.path is required for the hf backend")
        for name in ("hidden_size", "num_layers"):
            if name in obj.model and (
                type(obj.model[name]) is not int or not 1 <= obj.model[name] <= 4096
            ):
                raise ValueError(f"model.{name} must be a positive integer <=4096")
        if "local_files_only" in obj.model and type(obj.model["local_files_only"]) is not bool:
            raise ValueError("model.local_files_only must be boolean")
        if obj.model.get("local_files_only", True) is not True:
            raise ValueError(
                "only prepared local models are supported; downloads are a separate operation"
            )
        if "revision" in obj.model and not isinstance(obj.model["revision"], str):
            raise ValueError("model.revision must be a string")
        if obj.prompts_per_step * obj.group_size < obj.world_size:
            raise ValueError("number of generated responses must be >= world_size")
        if obj.prompts_per_step * obj.group_size % obj.world_size:
            raise ValueError("prompts_per_step * group_size must be divisible by world_size")
        return obj

    @classmethod
    def load(cls, path: str | Path) -> TrainConfig:
        path = Path(path).expanduser().resolve()
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = dict(raw)
            if raw.get("data_path"):
                data = Path(raw["data_path"]).expanduser()
                raw["data_path"] = str(
                    (path.parent / data).resolve() if not data.is_absolute() else data
                )
            model = dict(raw.get("model", {}))
            # HF repository IDs are kept verbatim; explicit relative local paths resolve from config.
            if isinstance(model.get("path"), str) and model["path"].startswith(
                ("./", "../", "~", "/")
            ):
                local = Path(model["path"]).expanduser()
                model["path"] = str(
                    (path.parent / local).resolve() if not local.is_absolute() else local
                )
            if model:
                raw["model"] = model
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def compatibility_fields(self) -> dict:
        values = self.to_dict()
        # Runtime budgets and logging may change on resume. Computational semantics may not.
        for name in CONTROL_FIELDS:
            values.pop(name)
        return values

    def compatibility_hash(self) -> str:
        values = self.compatibility_fields()
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
