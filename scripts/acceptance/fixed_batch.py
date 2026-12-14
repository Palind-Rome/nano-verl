"""Shared deterministic inputs for CPU and CUDA comparisons."""

import torch

from nano_verl.config import TrainConfig
from nano_verl.models import build_model, build_tokenizer, response_log_probs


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
