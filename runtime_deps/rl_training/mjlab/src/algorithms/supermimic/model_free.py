"""Small model-free PPO primitives shared by the X1 LoRA trainer and tests."""

from __future__ import annotations

import math

import torch


def gaussian_log_prob(action: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    variance = torch.exp(2.0 * log_std)
    return (
        -0.5 * ((action - mean).square() / variance + 2.0 * log_std + math.log(2.0 * math.pi))
    ).sum(-1)


def gaussian_entropy(log_std: torch.Tensor) -> torch.Tensor:
    return (log_std + 0.5 * (1.0 + math.log(2.0 * math.pi))).sum(-1)


def frozen_actor_anchor_loss(
    adapted_mean: torch.Tensor,
    frozen_mean: torch.Tensor,
    max_raw_delta_rms: float,
) -> torch.Tensor:
    """Normalized behavior-preservation loss; one at the configured RMS boundary."""
    if adapted_mean.shape != frozen_mean.shape:
        raise ValueError("Adapted and frozen actor outputs must have identical shapes")
    if not math.isfinite(max_raw_delta_rms) or max_raw_delta_rms <= 0:
        raise ValueError("Frozen-actor RMS boundary must be finite and positive")

    return (adapted_mean - frozen_mean).square().mean() / max_raw_delta_rms**2


def generalized_advantage_estimate(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    done: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE with timeout bootstrap and no recursion across an auto-reset."""
    if not (
        rewards.shape == values.shape == next_values.shape == terminated.shape == done.shape
    ):
        raise ValueError("GAE tensors must have identical [time, env] shapes")
    if rewards.ndim != 2:
        raise ValueError("GAE tensors must have shape [time, env]")
    if not 0 <= gamma <= 1 or not 0 <= lam <= 1:
        raise ValueError("gamma and lambda must lie within [0, 1]")

    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for index in range(rewards.shape[0] - 1, -1, -1):
        bootstrap = (~terminated[index]).to(rewards.dtype)
        continue_episode = (~done[index]).to(rewards.dtype)
        delta = rewards[index] + gamma * bootstrap * next_values[index] - values[index]
        running = delta + gamma * lam * continue_episode * running
        advantages[index] = running

    return advantages, advantages + values


def contact_reward_scale(iteration: int, critic_warmup: int, ramp_updates: int) -> float:
    """Ramp new contact terms only after the critic-only warmup."""
    if critic_warmup < 0 or ramp_updates <= 0:
        raise ValueError("Invalid contact reward curriculum")
    if iteration < critic_warmup:
        return 0.0

    return min(1.0, (iteration - critic_warmup + 1) / ramp_updates)
