"""Assignment 2 §8.3, a deterministic CPU calculation without a process group."""

import torch

from nano_verl.algorithms import grpo_loss


def test_assignment_two_token_normalization():
    # A unit policy ratio and a negative advantage give positive contributions
    # of 1 or 3 per token. Padding on rank 0 contributes nothing.
    lengths = (2, 6)
    mask = torch.arange(6) < torch.tensor(lengths)[:, None]
    log_probs = torch.zeros(2, 6)
    advantages = torch.tensor([-1.0, -3.0])

    def loss(rows, normalizer, world_size):
        return grpo_loss(
            log_probs[rows],
            log_probs[rows],
            advantages[rows],
            mask[rows],
            clip_ratio=0.2,
            normalizer=normalizer,
            world_size=world_size,
        ).item()

    reference = loss([0, 1], sum(lengths), 1)
    scaled = [loss([rank], sum(lengths), 2) for rank in range(2)]
    local_means = [loss([rank], lengths[rank], 1) for rank in range(2)]
    assert reference == 2.5  # (2 * 1 + 6 * 3) / 8
    assert sum(scaled) / 2 == reference
    assert sum(local_means) / 2 == 2.0
