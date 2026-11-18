"""Formal supervised update used by H2 Metatron rollout training."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import time

import torch
from torch import nn

from .losses import metatron_loss
from .model import MetatronStudent
from .training_batch import TrainingBatch, index_batch


@dataclass(frozen=True)
class UpdateMetrics:
    total_loss: float
    action_loss: float
    kl_loss: float
    prior_unit_norm_loss: float
    previous_action_loss: float
    previous_solution_loss: float
    gradient_norm: float
    optimizer_steps: int
    forward_seconds: float
    backward_seconds: float
    optimizer_seconds: float


def supervised_update(
    model: MetatronStudent,
    optimizer: torch.optim.Optimizer,
    batch: TrainingBatch,
    *,
    epoch: int,
    mini_epochs: int = 2,
    minibatch_size: int = 256,
    gradient_clip: float = 50.0,
    profile_timing: bool = False,
    autocast_dtype: torch.dtype | None = None,
) -> UpdateMetrics:
    if mini_epochs <= 0 or minibatch_size <= 0 or gradient_clip <= 0:
        raise ValueError("update sizes and gradient clip must be positive")

    sample_count = batch.expert_raw_action.shape[0]
    if sample_count == 0:
        raise ValueError("cannot update from an empty rollout")

    totals: list[float] = []
    actions: list[float] = []
    kls: list[float] = []
    units: list[float] = []
    previous_actions: list[float] = []
    previous_solutions: list[float] = []
    gradient_norms: list[float] = []
    forward_seconds = 0.0
    backward_seconds = 0.0
    optimizer_seconds = 0.0
    steps = 0
    model.train()
    for _ in range(mini_epochs):
        order = torch.randperm(sample_count, device=batch.expert_raw_action.device)
        for start in range(0, sample_count, minibatch_size):
            selected = index_batch(batch, order[start : start + minibatch_size])
            if profile_timing:
                torch.cuda.synchronize(batch.expert_raw_action.device)

            segment_started = time.perf_counter()
            autocast = (
                torch.autocast(
                    device_type=batch.expert_raw_action.device.type,
                    dtype=autocast_dtype,
                )
                if autocast_dtype is not None
                else nullcontext()
            )
            with autocast:
                outputs = model(
                    selected.prior,
                    selected.episode_noise,
                    selected.posterior,
                )
                losses = metatron_loss(
                    outputs,
                    selected.expert_raw_action,
                    epoch,
                    previous_privileged_action=selected.previous_privileged_action,
                    previous_solution_features=selected.previous_solution_features,
                    previous_valid=selected.previous_valid,
                )

            if profile_timing:
                torch.cuda.synchronize(batch.expert_raw_action.device)
                forward_seconds += time.perf_counter() - segment_started

            optimizer.zero_grad(set_to_none=True)
            if profile_timing:
                segment_started = time.perf_counter()

            losses.total.backward()
            gradient_norm = nn.utils.clip_grad_norm_(
                model.parameters(), gradient_clip, error_if_nonfinite=True
            )
            if profile_timing:
                torch.cuda.synchronize(batch.expert_raw_action.device)
                backward_seconds += time.perf_counter() - segment_started
                segment_started = time.perf_counter()

            optimizer.step()
            if profile_timing:
                torch.cuda.synchronize(batch.expert_raw_action.device)
                optimizer_seconds += time.perf_counter() - segment_started

            totals.append(float(losses.total.detach()))
            actions.append(float(losses.action.detach()))
            kls.append(float(losses.kl.detach()))
            units.append(float(losses.prior_unit_norm.detach()))
            previous_actions.append(
                float(losses.previous_privileged_action.detach())
            )
            previous_solutions.append(
                float(losses.previous_solution_features.detach())
            )
            gradient_norms.append(float(gradient_norm.detach()))
            steps += 1

    mean = lambda values: sum(values) / len(values)
    return UpdateMetrics(
        total_loss=mean(totals),
        action_loss=mean(actions),
        kl_loss=mean(kls),
        prior_unit_norm_loss=mean(units),
        previous_action_loss=mean(previous_actions),
        previous_solution_loss=mean(previous_solutions),
        gradient_norm=max(gradient_norms),
        optimizer_steps=steps,
        forward_seconds=forward_seconds,
        backward_seconds=backward_seconds,
        optimizer_seconds=optimizer_seconds,
    )
