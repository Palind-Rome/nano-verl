"""离线微型因果语言模型，以及可选的 Hugging Face 模型适配。"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn


class TinyTokenizer:
    """固定的可打印 ASCII 字符表；4 个特殊符号和 97 个字符。

    非 ASCII 字符映射到 UNK。训练沿用实际采样 token，不依赖文本回编码。
    """

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    _characters = "\t\n" + "".join(chr(value) for value in range(32, 127))
    vocab_size = 4 + len(_characters)

    def __init__(self) -> None:
        self._encode = {char: index + 4 for index, char in enumerate(self._characters)}

    def encode(self, text: str, **_: Any) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return [self._encode.get(char, self.unk_token_id) for char in text]

    def decode(self, ids: list[int], **_: Any) -> str:
        characters = []
        for token in ids:
            token = int(token)
            if token == self.unk_token_id:
                characters.append("?")
            elif 4 <= token < self.vocab_size:
                characters.append(self._characters[token - 4])
        return "".join(characters)

    def __len__(self) -> int:
        return self.vocab_size


class TinyCausalLM(nn.Module):
    """无 dropout 的 GRU 因果 LM，用于 CPU 上验证训练与分布式语义。"""

    def __init__(self, hidden_size: int = 32, num_layers: int = 1) -> None:
        super().__init__()
        if hidden_size < 1 or num_layers < 1:
            raise ValueError("hidden_size and num_layers must be positive")
        self.embedding = nn.Embedding(TinyTokenizer.vocab_size, hidden_size)
        self.rnn = nn.GRU(hidden_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.lm_head = nn.Linear(hidden_size, TinyTokenizer.vocab_size)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **_: Any
    ) -> SimpleNamespace:
        # All internal trajectories use right padding. Future pad positions cannot
        # affect earlier hidden states of this unidirectional GRU.
        hidden, _ = self.rnn(self.embedding(input_ids))
        return SimpleNamespace(logits=self.lm_head(hidden))


def _model_config(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("model", config)


def _hf_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(config.get("path"), str) or not config["path"]:
        raise ValueError("model.path is required for kind='hf'")
    if not Path(config["path"]).is_dir():
        raise ValueError("model.path must be an existing local Hugging Face model directory")
    return {
        "trust_remote_code": False,
        "revision": config.get("revision", "main"),
        "local_files_only": True,
    }


def build_model(config: dict[str, Any]) -> nn.Module:
    """tiny 无需下载；hf 从配置路径加载，禁止远程自定义代码。"""
    model_config = _model_config(config)
    kind = model_config.get("kind", "tiny")
    if kind == "tiny":
        return TinyCausalLM(
            hidden_size=model_config.get("hidden_size", 32),
            num_layers=model_config.get("num_layers", 1),
        )
    if kind != "hf":
        raise ValueError(f"unsupported model kind: {kind}")
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError as error:
        raise ImportError(
            "install the project dependencies with uv sync to use Hugging Face models"
        ) from error
    kwargs = _hf_kwargs(model_config)
    hf_config = AutoConfig.from_pretrained(model_config["path"], **kwargs)
    # Dropout would make old/new log-probabilities differ even before any update.
    for name in vars(hf_config):
        if "dropout" in name or name.endswith("_pdrop"):
            if isinstance(getattr(hf_config, name), (int, float)):
                setattr(hf_config, name, 0.0)
    model = AutoModelForCausalLM.from_pretrained(model_config["path"], config=hf_config, **kwargs)
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    model.config.use_cache = False
    return model


class _HFTokenizer:
    """统一无自动特殊 token 的编码，明确由 rollout 添加 BOS。"""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        if tokenizer.eos_token_id is None:
            raise ValueError("HF tokenizer must provide eos_token_id")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.pad_token_id = tokenizer.pad_token_id
        self.eos_token_id = tokenizer.eos_token_id
        self.bos_token_id = tokenizer.bos_token_id

    def encode(self, text: str, **_: Any) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int], **_: Any) -> str:
        return self.tokenizer.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    def __len__(self) -> int:
        return len(self.tokenizer)


def build_tokenizer(config: dict[str, Any]) -> TinyTokenizer | _HFTokenizer:
    model_config = _model_config(config)
    kind = model_config.get("kind", "tiny")
    if kind == "tiny":
        return TinyTokenizer()
    if kind != "hf":
        raise ValueError(f"unsupported model kind: {kind}")
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise ImportError(
            "install the project dependencies with uv sync to use Hugging Face models"
        ) from error
    kwargs = _hf_kwargs(model_config)
    return _HFTokenizer(AutoTokenizer.from_pretrained(model_config["path"], **kwargs))


def _check_temperature(temperature: float) -> None:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")


def response_log_probs(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """返回 [B,L-1] 的因果目标 log p；调用者用 response_mask 排除 prompt。

    温度必须与采样时一致。此函数保留梯度，也适用于 DDP 包装后的 model。
    """
    _check_temperature(temperature)
    if input_ids.ndim != 2 or input_ids.shape[1] < 2:
        raise ValueError("input_ids must have shape [B, L] with L >= 2")
    if attention_mask.shape != input_ids.shape:
        raise ValueError("attention_mask must match input_ids")
    if response_mask is not None and response_mask.shape not in (
        input_ids.shape,
        (input_ids.shape[0], input_ids.shape[1] - 1),
    ):
        raise ValueError("response_mask must have shape [B,L] or [B,L-1]")
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1]
    log_probs = torch.log_softmax(logits.float() / temperature, dim=-1)
    return log_probs.gather(-1, input_ids[:, 1:, None]).squeeze(-1)


@torch.no_grad()
def generate_rollout(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
    temperature: float = 1.0,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """逐序列自回归采样，保留实际 token 与包含 EOS 的 response mask。

    为保持教学原型简单，暂不使用 KV cache 或推理引擎。返回 CPU 张量以便
    Ray 传递；输出右侧 padding，response_mask 与 causal target 对齐。
    """
    _check_temperature(temperature)
    if not prompts or not all(isinstance(prompt, str) for prompt in prompts):
        raise ValueError("prompts must be a non-empty list of strings")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
        raise ValueError("max_new_tokens must be a positive integer")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    sequences: list[list[int]] = []
    prompt_lengths: list[int] = []
    responses: list[str] = []
    was_training = model.training
    model.eval()
    try:
        for prompt in prompts:
            prompt_ids = tokenizer.encode(prompt)
            bos = tokenizer.bos_token_id
            if bos is not None:
                prompt_ids = [bos, *prompt_ids]
            if not prompt_ids:
                prompt_ids = [tokenizer.eos_token_id]
            prompt_lengths.append(len(prompt_ids))
            sequence = list(prompt_ids)
            generated: list[int] = []
            for _ in range(max_new_tokens):
                ids = torch.tensor([sequence], dtype=torch.long, device=device)
                logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
                probabilities = torch.softmax(logits[0, -1].float() / temperature, dim=-1)
                token = int(torch.multinomial(probabilities, 1).item())
                generated.append(token)
                sequence.append(token)
                if token == tokenizer.eos_token_id:
                    break
            sequences.append(sequence)
            responses.append(tokenizer.decode(generated))
    finally:
        model.train(was_training)
    width = max(map(len, sequences))
    input_ids = torch.full((len(sequences), width), tokenizer.pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    response_mask = torch.zeros((len(sequences), width - 1), dtype=torch.bool)
    for index, (sequence, prompt_length) in enumerate(zip(sequences, prompt_lengths, strict=True)):
        input_ids[index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        attention_mask[index, : len(sequence)] = 1
        response_mask[index, prompt_length - 1 : len(sequence) - 1] = True
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "response_mask": response_mask,
        "responses": responses,
        "prompt_lengths": prompt_lengths,
    }


def generate(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
    temperature: float = 1.0,
    device: str | torch.device = "cpu",
) -> list[str]:
    """仅返回文本的便捷接口；训练应使用 generate_rollout 的实际 token。"""
    return generate_rollout(model, tokenizer, prompts, max_new_tokens, temperature, device)[
        "responses"
    ]
