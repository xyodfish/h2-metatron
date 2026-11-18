"""Tensor batching for Metatron supervised rollout updates."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .input_builder import PriorInputs
from .privileged_contract import PrivilegedPosteriorInputs
from .sensor_contract import CurrentSensorInputs
from .style_contract import StyleFeatures


@dataclass(frozen=True)
class TrainingBatch:
    prior: PriorInputs
    posterior: PrivilegedPosteriorInputs
    episode_noise: Tensor
    expert_raw_action: Tensor
    previous_privileged_action: Tensor
    previous_solution_features: Tensor
    previous_valid: Tensor


def _cat(values: list[Tensor]) -> Tensor:
    if not values:
        raise ValueError("cannot concatenate an empty rollout")

    return torch.cat(values, dim=0)


def concatenate_batches(batches: list[TrainingBatch]) -> TrainingBatch:
    if not batches:
        raise ValueError("cannot concatenate an empty rollout")

    priors = [batch.prior for batch in batches]
    posteriors = [batch.posterior for batch in batches]
    current = CurrentSensorInputs(
        fk_max_coords_obs=_cat(
            [prior.current.fk_max_coords_obs for prior in priors]
        ),
        reduced_coords_obs=_cat(
            [prior.current.reduced_coords_obs for prior in priors]
        ),
        last_action=_cat([prior.current.last_action for prior in priors]),
    )
    style = StyleFeatures(
        poses=_cat([prior.style.poses for prior in priors]),
        velocities=_cat([prior.style.velocities for prior in priors]),
        condition_masks=_cat(
            [prior.style.condition_masks for prior in priors]
        ),
        frame_masks=_cat([prior.style.frame_masks for prior in priors]),
    )
    prior = PriorInputs(
        current=current,
        history=_cat([value.history for value in priors]),
        global_target_poses=_cat(
            [value.global_target_poses for value in priors]
        ),
        global_target_masks=_cat(
            [value.global_target_masks for value in priors]
        ),
        global_target_times=_cat(
            [value.global_target_times for value in priors]
        ),
        global_target_frame_masks=_cat(
            [value.global_target_frame_masks for value in priors]
        ),
        local_target_poses=_cat(
            [value.local_target_poses for value in priors]
        ),
        local_target_masks=_cat(
            [value.local_target_masks for value in priors]
        ),
        local_target_times=_cat(
            [value.local_target_times for value in priors]
        ),
        local_target_frame_masks=_cat(
            [value.local_target_frame_masks for value in priors]
        ),
        style=style,
        velocity_command=_cat([value.velocity_command for value in priors]),
        velocity_command_mask=_cat(
            [value.velocity_command_mask for value in priors]
        ),
    )
    posterior = PrivilegedPosteriorInputs(
        max_coords_obs=_cat([value.max_coords_obs for value in posteriors]),
        mimic_target_poses=_cat(
            [value.mimic_target_poses for value in posteriors]
        ),
    )
    return TrainingBatch(
        prior=prior,
        posterior=posterior,
        episode_noise=_cat([batch.episode_noise for batch in batches]),
        expert_raw_action=_cat(
            [batch.expert_raw_action for batch in batches]
        ),
        previous_privileged_action=_cat(
            [batch.previous_privileged_action for batch in batches]
        ),
        previous_solution_features=_cat(
            [batch.previous_solution_features for batch in batches]
        ),
        previous_valid=_cat([batch.previous_valid for batch in batches]),
    )


def index_batch(batch: TrainingBatch, indices: Tensor) -> TrainingBatch:
    prior = batch.prior
    style = prior.style
    return TrainingBatch(
        prior=PriorInputs(
            current=CurrentSensorInputs(
                fk_max_coords_obs=prior.current.fk_max_coords_obs[indices],
                reduced_coords_obs=prior.current.reduced_coords_obs[indices],
                last_action=prior.current.last_action[indices],
            ),
            history=prior.history[indices],
            global_target_poses=prior.global_target_poses[indices],
            global_target_masks=prior.global_target_masks[indices],
            global_target_times=prior.global_target_times[indices],
            global_target_frame_masks=prior.global_target_frame_masks[indices],
            local_target_poses=prior.local_target_poses[indices],
            local_target_masks=prior.local_target_masks[indices],
            local_target_times=prior.local_target_times[indices],
            local_target_frame_masks=prior.local_target_frame_masks[indices],
            style=StyleFeatures(
                poses=style.poses[indices],
                velocities=style.velocities[indices],
                condition_masks=style.condition_masks[indices],
                frame_masks=style.frame_masks[indices],
            ),
            velocity_command=prior.velocity_command[indices],
            velocity_command_mask=prior.velocity_command_mask[indices],
        ),
        posterior=PrivilegedPosteriorInputs(
            max_coords_obs=batch.posterior.max_coords_obs[indices],
            mimic_target_poses=batch.posterior.mimic_target_poses[indices],
        ),
        episode_noise=batch.episode_noise[indices],
        expert_raw_action=batch.expert_raw_action[indices],
        previous_privileged_action=batch.previous_privileged_action[indices],
        previous_solution_features=batch.previous_solution_features[indices],
        previous_valid=batch.previous_valid[indices],
    )
