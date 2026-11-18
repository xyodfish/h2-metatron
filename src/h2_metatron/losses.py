"""Metatron imitation, residual-posterior KL, and temporal losses."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .model import MetatronOutputs


@dataclass(frozen=True)
class MetatronLosses:
    total: Tensor
    action: Tensor
    kl: Tensor
    kl_coefficient: float
    prior_unit_norm: Tensor
    previous_privileged_action: Tensor
    previous_solution_features: Tensor


def cyclical_kl_coefficient(
    epoch: int,
    *,
    initial: float = 1.0e-4,
    final: float = 1.0e-2,
    start_epoch: int = 500,
    end_epoch: int = 2000,
) -> float:
    if epoch > end_epoch:
        period = end_epoch - start_epoch + 1
        epoch = start_epoch + (epoch - start_epoch) % period

    progress = min(
        max(0, epoch - start_epoch) / (end_epoch - start_epoch),
        1,
    )
    return initial + progress * (final - initial)


def residual_posterior_kl(outputs: MetatronOutputs) -> Tensor:
    if outputs.encoder_mu is None or outputs.encoder_logvar is None:
        raise ValueError("KL requires privileged posterior outputs")

    return 0.5 * (
        outputs.prior_logvar
        - outputs.encoder_logvar
        + torch.exp(outputs.encoder_logvar - outputs.prior_logvar)
        + outputs.encoder_mu.square() * torch.exp(-outputs.prior_logvar)
        - 1
    )


def _masked_mse(prediction: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    mask = valid.bool()
    while mask.ndim < prediction.ndim:
        mask = mask.unsqueeze(-1)

    squared = (prediction - target.detach()).square()
    selected = squared.masked_select(mask.expand_as(squared))
    if selected.numel() == 0:
        return squared.sum() * 0

    return selected.mean()


def metatron_loss(
    outputs: MetatronOutputs,
    expert_actions: Tensor,
    epoch: int,
    *,
    previous_privileged_action: Tensor | None = None,
    previous_solution_features: Tensor | None = None,
    previous_valid: Tensor | None = None,
) -> MetatronLosses:
    if (
        outputs.privileged_action is None
        or outputs.privileged_solution_features is None
    ):
        raise ValueError("training loss requires privileged posterior outputs")

    action_loss = (outputs.privileged_action - expert_actions).square().mean()
    coefficient = cyclical_kl_coefficient(epoch)
    kl_loss = coefficient * residual_posterior_kl(outputs).sum(-1).mean()
    unit_norm_loss = (
        (outputs.prior_mu.norm(dim=-1) - 1).square().mean() * 0.001
    )
    zero = action_loss * 0
    previous_action_loss = zero
    previous_solution_loss = zero
    if previous_valid is not None:
        if previous_privileged_action is not None:
            previous_action_loss = 0.05 * _masked_mse(
                outputs.privileged_action,
                previous_privileged_action,
                previous_valid,
            )

        if previous_solution_features is not None:
            previous_solution_loss = 0.001 * _masked_mse(
                outputs.privileged_solution_features,
                previous_solution_features,
                previous_valid,
            )

    total = (
        action_loss
        + kl_loss
        + unit_norm_loss
        + previous_action_loss
        + previous_solution_loss
    )
    return MetatronLosses(
        total=total,
        action=action_loss,
        kl=kl_loss,
        kl_coefficient=coefficient,
        prior_unit_norm=unit_norm_loss,
        previous_privileged_action=previous_action_loss,
        previous_solution_features=previous_solution_loss,
    )
