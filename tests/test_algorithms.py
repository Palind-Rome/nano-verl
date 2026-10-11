"""可执行的数值契约：组优势、裁剪和 DDP 的全局 token 归一化。"""

import pytest
import torch

from nano_verl.algorithms import group_advantages, grpo_loss

pytestmark = pytest.mark.integration


def test_group_advantages_use_ids_not_contiguous_order():
    rewards = torch.tensor([0.0, 5.0, 1.0, 5.0], requires_grad=True)
    advantages = group_advantages(rewards, ["a", "b", "a", "b"])
    torch.testing.assert_close(advantages, torch.tensor([-1.0, 0.0, 1.0, 0.0]))
    assert not advantages.requires_grad


@pytest.mark.parametrize(
    ("rewards", "groups"),
    [
        (torch.tensor([1.0]), ["single"]),
        (torch.tensor([1.0, float("nan")]), ["a", "a"]),
        (torch.tensor([1.0, 2.0]), ["a"]),
        (torch.tensor([]), []),
        (torch.tensor([1, 2]), ["a", "a"]),
    ],
)
def test_group_advantages_reject_invalid_inputs(rewards, groups):
    with pytest.raises(ValueError):
        group_advantages(rewards, groups)


def test_clipping_handles_positive_and_negative_advantages():
    # Positive advantages cap improving ratios, negative advantages cap decreases.
    log_probs = torch.tensor([[2.0], [0.5], [2.0], [0.5]]).log().requires_grad_()
    old = torch.zeros_like(log_probs, requires_grad=True)
    advantages = torch.tensor([1.0, 1.0, -1.0, -1.0], requires_grad=True)
    loss = grpo_loss(log_probs, old, advantages, torch.ones_like(log_probs), 0.2, 4)
    torch.testing.assert_close(loss, torch.tensor(-((1.2 + 0.5 - 2.0 - 0.8) / 4)))
    loss.backward()
    assert old.grad is None
    assert advantages.grad is None
    assert log_probs.grad is not None


def test_ddp_average_matches_global_gradient_with_unequal_response_lengths():
    coefficients = torch.tensor([[1.0, 2.0, 8.0], [3.0, 9.0, 9.0], [4.0, 5.0, 6.0]])
    masks = torch.tensor([[1, 1, 0], [1, 0, 0], [1, 1, 1]], dtype=torch.bool)
    advantages = torch.tensor([1.0, -1.0, 0.5])
    global_parameter = torch.tensor(0.0, requires_grad=True)
    global_loss = grpo_loss(
        global_parameter * coefficients,
        torch.zeros_like(coefficients),
        advantages,
        masks,
        clip_ratio=0.2,
        normalizer=6,
    )
    expected = torch.autograd.grad(global_loss, global_parameter)[0]
    gradients = []
    for indices in ([0, 1], [2]):
        parameter = torch.tensor(0.0, requires_grad=True)
        local_loss = grpo_loss(
            parameter * coefficients[indices],
            torch.zeros_like(coefficients[indices]),
            advantages[indices],
            masks[indices],
            clip_ratio=0.2,
            normalizer=6,
            world_size=2,
        )
        gradients.append(torch.autograd.grad(local_loss, parameter)[0])
    torch.testing.assert_close(torch.stack(gradients).mean(), expected)


def test_unused_padding_does_not_contaminate_loss():
    log_probs = torch.tensor([[0.0, float("nan")]], requires_grad=True)
    loss = grpo_loss(
        log_probs,
        torch.tensor([[0.0, float("inf")]]),
        torch.tensor([1.0]),
        torch.tensor([[True, False]]),
        0.2,
        1,
    )
    torch.testing.assert_close(loss, torch.tensor(-1.0))
    loss.backward()
    torch.testing.assert_close(log_probs.grad, torch.tensor([[-1.0, 0.0]]))


def test_empty_local_mask_retains_a_zero_gradient_graph():
    log_probs = torch.zeros(1, 2, requires_grad=True)
    loss = grpo_loss(
        log_probs, torch.zeros_like(log_probs), torch.ones(1), torch.zeros(1, 2), 0.2, 3, 2
    )
    loss.backward()
    torch.testing.assert_close(log_probs.grad, torch.zeros_like(log_probs))


@pytest.mark.parametrize(
    ("clip_ratio", "normalizer", "world_size"),
    [(0.0, 1, 1), (1.0, 1, 1), (0.2, 0, 1), (0.2, 1, 0)],
)
def test_loss_rejects_invalid_normalization(clip_ratio, normalizer, world_size):
    with pytest.raises(ValueError):
        grpo_loss(
            torch.zeros(1, 2),
            torch.zeros(1, 2),
            torch.ones(1),
            torch.ones(1, 2),
            clip_ratio,
            normalizer,
            world_size,
        )
