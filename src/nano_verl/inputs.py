"""Full local-input validation and reproducible computational fingerprints."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
from importlib.metadata import version
from pathlib import Path

from nano_verl.config import TrainConfig
from nano_verl.data import load_dataset
from nano_verl.storage import file_hash


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def code_hash():
    package = Path(__file__).parent
    excluded = {"web.py", "cli.py", "__main__.py", "__init__.py", "query.py"}
    files = {p.name: file_hash(p) for p in sorted(package.glob("*.py")) if p.name not in excluded}
    return digest(
        {
            "files": files,
            "python": platform.python_version(),
            "dependencies": {
                name: version(name)
                for name in ["torch", "ray", "transformers", "numpy", "safetensors"]
            },
        }
    )


def local_ray_address(address):
    if address is None:
        return
    try:
        host, port = address.rsplit(":", 1)
        if not 1 <= int(port) <= 65535 or host in {"0.0.0.0", "::"}:
            raise ValueError
        resolved = socket.gethostbyname(host)
        with socket.socket() as probe:
            probe.bind((resolved, 0))
    except (ValueError, OSError, AttributeError) as error:
        raise ValueError(
            "ray_address must be an explicit head address on this local machine"
        ) from error


def _model_files(config):
    model = config.model
    if model.get("kind", "tiny") == "tiny":
        return digest(
            {
                "kind": "tiny",
                "hidden_size": model.get("hidden_size", 32),
                "num_layers": model.get("num_layers", 1),
                "seed": config.seed,
            }
        )
    root = Path(model["path"]).expanduser().resolve()
    if not root.is_dir() or not (root / "config.json").is_file():
        raise ValueError("model.path must contain a local config.json and model weights")
    weights = sorted([*root.glob("*.safetensors"), *root.glob("pytorch_model*.bin")])
    if not weights:
        raise ValueError("model.path has no local safetensors/PyTorch weights")
    for index in root.glob("*.index.json"):
        value = json.loads(index.read_text())
        for name in set(value.get("weight_map", {}).values()):
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or not (root / path).is_file():
                raise ValueError(f"model shard missing or invalid: {name}")
    return digest({p.name: file_hash(p) for p in [root / "config.json", *weights]})


def tokenizer_fingerprint(tokenizer):
    if hasattr(tokenizer, "tokenizer"):
        inner = tokenizer.tokenizer
        serialized = (
            inner.backend_tokenizer.to_str()
            if hasattr(inner, "backend_tokenizer")
            else inner.get_vocab()
        )
        return digest(
            {
                "tokenizer": serialized,
                "special": inner.special_tokens_map,
                "pad": tokenizer.pad_token_id,
                "bos": tokenizer.bos_token_id,
                "eos": tokenizer.eos_token_id,
            }
        )
    return digest(
        {
            "characters": tokenizer._characters,
            "pad": tokenizer.pad_token_id,
            "bos": tokenizer.bos_token_id,
            "eos": tokenizer.eos_token_id,
        }
    )


def worker_fingerprints(config, tokenizer):
    return {
        "model_hash": _model_files(config),
        "tokenizer_hash": tokenizer_fingerprint(tokenizer),
        "code_hash": code_hash(),
        "config_hash": config.compatibility_hash(),
    }


def validate_inputs(config: TrainConfig, *, check_hardware=True):
    from nano_verl.models import build_tokenizer

    local_ray_address(config.ray_address)
    try:
        dataset = load_dataset(
            config.data_path, numeric_answers=config.reward_rule != "exact_match"
        )
    except (OSError, ValueError) as error:
        raise ValueError(f"data_path: {error}") from error
    try:
        model_digest = _model_files(config)
        tokenizer = build_tokenizer(config.to_dict())
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"model.path: {error}") from error
    lengths = []
    for row in dataset:
        count = len(tokenizer.encode(row["prompt"]))
        if count > config.max_prompt_tokens:
            raise ValueError(
                f"data_path: prompt {row['id']} has {count} tokens, exceeding max_prompt_tokens"
            )
        lengths.append(max(1, count + (tokenizer.bos_token_id is not None)))
    if (
        config.prompts_per_step * config.group_size * (max(lengths) + config.max_new_tokens)
        > 262144
    ):
        raise ValueError(
            "batch/length exceeds the 262144-token record budget; reduce P, G or lengths"
        )
    if hasattr(tokenizer, "tokenizer"):
        inner = tokenizer.tokenizer
        tokenizer_digest = tokenizer_fingerprint(tokenizer)
        context = getattr(inner, "model_max_length", None)
        model_config = json.loads((Path(config.model["path"]) / "config.json").read_text())
        context = model_config.get(
            "max_position_embeddings", model_config.get("n_positions", context)
        )
        if (
            isinstance(context, int)
            and context < 10**8
            and max(lengths) + config.max_new_tokens > context
        ):
            raise ValueError("prompt plus max_new_tokens exceeds model context length")
    else:
        tokenizer_digest = tokenizer_fingerprint(tokenizer)
    hardware = {
        "cpu_count": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count()
    }
    if check_hardware:
        if config.world_size * config.threads_per_worker > hardware["cpu_count"]:
            raise ValueError("world_size * threads_per_worker exceeds available local CPUs")
        if config.device == "cuda":
            import torch

            count = torch.cuda.device_count() if torch.cuda.is_available() else 0
            hardware["cuda_devices"] = count
            if count < config.world_size:
                raise ValueError(
                    f"CUDA requires {config.world_size} visible GPUs; this environment has {count}"
                )
    metadata = {
        "config_hash": config.compatibility_hash(),
        "code_hash": code_hash(),
        "data_hash": file_hash(Path(config.data_path)) if config.data_path else digest(dataset),
        "model_hash": model_digest,
        "tokenizer_hash": tokenizer_digest,
        "data_cursor": 0,
        "training_config": config.compatibility_fields(),
        "environment": {"python": platform.python_version(), "platform": platform.system()},
    }
    return {
        "config": config.to_dict(),
        "metadata": metadata,
        "dataset": dataset,
        "dataset_rows": len(dataset),
        "max_prompt_tokens_observed": max(lengths),
        "hardware": hardware,
    }
