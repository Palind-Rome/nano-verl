from types import SimpleNamespace

import pytest
import torch
from torch import nn

from nano_verl.models import (
    TinyTokenizer,
    build_model,
    build_tokenizer,
    generate_rollout,
    response_log_probs,
)

pytestmark = pytest.mark.integration


def test_tiny_tokenizer_roundtrip_and_finite_vocab():
    tokenizer = build_tokenizer({"kind": "tiny"})
    text = "1+2=\nAnswer: 3\t"
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert tokenizer.encode("中") == [tokenizer.unk_token_id]
    assert tokenizer.vocab_size <= 128


def test_tiny_model_causality_and_trainable_log_probs():
    torch.manual_seed(1)
    model = build_model({"model": {"kind": "tiny", "hidden_size": 8}})
    ids = torch.tensor([[1, 5, 6, 7], [1, 5, 8, 9]])
    attention = torch.ones_like(ids)
    logits = model(ids, attention).logits
    torch.testing.assert_close(logits[0, :2], logits[1, :2])
    log_probs = response_log_probs(model, ids, attention, temperature=0.7)
    expected = torch.log_softmax(logits[:, :-1] / 0.7, dim=-1).gather(
        -1, ids[:, 1:, None]
    )[..., 0]
    torch.testing.assert_close(log_probs, expected)
    (-log_probs.mean()).backward()
    assert model.embedding.weight.grad is not None
    assert model.embedding.weight.grad.abs().sum() > 0


class ConstantLM(nn.Module):
    def __init__(self, token: int):
        super().__init__()
        self.token = token

    def forward(self, input_ids, **kwargs):
        logits = torch.full((*input_ids.shape, TinyTokenizer.vocab_size), -1000.0)
        logits[..., self.token] = 0
        return SimpleNamespace(logits=logits)


def test_rollout_eos_mask_includes_only_answer_tokens_and_restores_mode():
    tokenizer = TinyTokenizer()
    model = ConstantLM(tokenizer.eos_token_id)
    model.train()
    rollout = generate_rollout(model, tokenizer, ["a", "long"], max_new_tokens=4)
    assert model.training
    assert rollout["responses"] == ["", ""]
    assert rollout["response_mask"].shape == (2, 5)
    assert rollout["response_mask"].sum(dim=1).tolist() == [1, 1]
    assert rollout["response_mask"][0, 1]
    assert rollout["response_mask"][1, 4]
    assert rollout["attention_mask"].sum(dim=1).tolist() == [3, 6]
    assert rollout["input_ids"][0, 2] == tokenizer.eos_token_id


def test_rollout_preserves_sampled_special_tokens_without_reencoding():
    tokenizer = TinyTokenizer()
    model = ConstantLM(tokenizer.unk_token_id)
    rollout = generate_rollout(model, tokenizer, ["1+1="], max_new_tokens=2)
    assert rollout["responses"] == ["??"]
    assert rollout["input_ids"][0, -2:].tolist() == [tokenizer.unk_token_id] * 2
    assert tokenizer.encode("??") != rollout["input_ids"][0, -2:].tolist()
    assert rollout["response_mask"].sum() == 2


def test_rollout_handles_empty_prompt_and_restores_eval_mode():
    tokenizer = TinyTokenizer()
    model = ConstantLM(tokenizer.eos_token_id).eval()
    rollout = generate_rollout(model, tokenizer, [""], max_new_tokens=1)
    assert not model.training
    assert rollout["input_ids"].tolist() == [[tokenizer.bos_token_id, tokenizer.eos_token_id]]
    assert rollout["response_mask"].tolist() == [[True]]


@pytest.mark.parametrize("temperature", [0, -1, float("nan"), float("inf")])
def test_rollout_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        generate_rollout(ConstantLM(2), TinyTokenizer(), ["x"], 2, temperature)


def test_unsupported_model_fails_without_loading_anything():
    with pytest.raises(ValueError, match="unsupported model"):
        build_model({"kind": "missing"})
    with pytest.raises(ValueError, match="unsupported model"):
        build_tokenizer({"kind": "missing"})
