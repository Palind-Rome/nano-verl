"""GRPO 的组内优势与全局 token 均值目标；不包含执行后端。"""

from __future__ import annotations

import math
from collections import defaultdict

import torch


def group_advantages(
    rewards: torch.Tensor, group_ids: list[str], eps: float = 1e-8
) -> torch.Tensor:
    """同一 prompt 的奖励归一化；每组至少两个样本，零方差组返回零。

    标准差使用总体标准差（unbiased=False）。分组以 ID 为准，因此允许
    同组样本不连续；优势作为固定训练目标，不保留奖励的计算图。
    """
    if rewards.ndim != 1 or len(group_ids) != rewards.numel():
        raise ValueError("rewards must be [N] with exactly N group_ids")
    if not rewards.is_floating_point() or not torch.isfinite(rewards).all():
        raise ValueError("rewards must contain finite floating-point values")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    groups: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(group_ids):
        if not isinstance(group, str) or not group:
            raise ValueError("group_ids must be non-empty strings")
        groups[group].append(index)
    if not groups:
        raise ValueError("at least one group is required")
    advantages = torch.zeros_like(rewards)
    detached = rewards.detach()
    for indices in groups.values():
        if len(indices) < 2:
            raise ValueError("each prompt group requires at least two responses")
        values = detached[indices]
        advantages[indices] = (values - values.mean()) / (values.std(unbiased=False) + eps)
    return advantages


def grpo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_ratio: float,
    normalizer: float,
    world_size: int = 1,
) -> torch.Tensor:
    """计算无 KL 项的 token 级 clipped policy loss。

    normalizer 必须是整个全局批次的有效 response token 数，而非本 rank
    的计数。DDP 对梯度取 rank 均值，因此本地 loss 乘以 world_size，保证
    不等长响应、不同分片的梯度与单进程全局 token 均值一致。
    """
    if log_probs.ndim != 2 or old_log_probs.shape != log_probs.shape:
        raise ValueError("log_probs and old_log_probs must have identical [N, T] shape")
    if mask.shape != log_probs.shape or advantages.shape != (log_probs.shape[0],):
        raise ValueError("mask must be [N, T] and advantages must be [N]")
    if not math.isfinite(clip_ratio) or not 0 < clip_ratio < 1:
        raise ValueError("clip_ratio must be between 0 and 1")
    if not math.isfinite(normalizer) or normalizer <= 0:
        raise ValueError("normalizer must be a finite positive global token count")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("mask must contain only 0 and 1")
    active = mask.bool()
    if not torch.isfinite(advantages).all():
        raise ValueError("advantages must be finite")
    if (
        not torch.isfinite(log_probs[active]).all()
        or not torch.isfinite(old_log_probs[active]).all()
    ):
        raise ValueError("active log probabilities must be finite")
    # Select first: NaN or Inf in unused padding cannot contaminate the loss.
    ratios = (log_probs[active] - old_log_probs.detach()[active]).exp()
    if not torch.isfinite(ratios).all():
        raise ValueError("non-finite policy ratio; check rollout/update consistency")
    token_advantages = advantages.detach()[:, None].expand_as(log_probs)[active]
    unclipped = ratios * token_advantages
    clipped = ratios.clamp(1 - clip_ratio, 1 + clip_ratio) * token_advantages
    return -torch.minimum(unclipped, clipped).sum() * (world_size / normalizer)
