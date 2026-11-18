"""Official-equivalent privileged posterior inputs using H2 matrix rotations."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .sensor_contract import heading_matrix, rotation_6d


@dataclass(frozen=True)
class PrivilegedPosteriorInputs:
    max_coords_obs: Tensor
    mimic_target_poses: Tensor

    @property
    def concatenated(self) -> Tensor:
        return torch.cat((self.max_coords_obs, self.mimic_target_poses), dim=-1)


def _validate_body_state(
    position: Tensor,
    rotation: Tensor,
    linear_velocity: Tensor,
    angular_velocity: Tensor,
    *,
    prefix: str,
) -> None:
    if position.ndim < 3 or position.shape[-1] != 3:
        raise ValueError(f"{prefix}_position must end with [bodies, 3]")

    if rotation.shape != (*position.shape[:-1], 3, 3):
        raise ValueError(f"{prefix}_rotation must match positions")

    if linear_velocity.shape != position.shape:
        raise ValueError(f"{prefix}_linear_velocity must match positions")

    if angular_velocity.shape != position.shape:
        raise ValueError(f"{prefix}_angular_velocity must match positions")


def build_max_coords_observation(
    body_position: Tensor,
    body_rotation: Tensor,
    body_linear_velocity: Tensor,
    body_angular_velocity: Tensor,
    ground_height: Tensor,
    *,
    anchor_body_index: int = 0,
) -> Tensor:
    """Match ProtoMotions local max-coordinates with root height enabled."""
    _validate_body_state(
        body_position,
        body_rotation,
        body_linear_velocity,
        body_angular_velocity,
        prefix="body",
    )
    batch, bodies = body_position.shape[:2]
    if not 0 <= anchor_body_index < bodies:
        raise ValueError("anchor_body_index is out of range")

    if ground_height.shape == (batch,):
        ground_height = ground_height[:, None]

    if ground_height.shape != (batch, 1):
        raise ValueError("ground_height must have shape [batch] or [batch, 1]")

    anchor_position = body_position[:, anchor_body_index]
    heading_inverse = heading_matrix(
        body_rotation[:, anchor_body_index]
    ).transpose(-1, -2)
    local_position = (
        heading_inverse[:, None]
        @ (body_position - anchor_position[:, None]).unsqueeze(-1)
    ).squeeze(-1)
    position_without_anchor = torch.cat(
        (
            local_position[:, :anchor_body_index],
            local_position[:, anchor_body_index + 1 :],
        ),
        dim=1,
    )
    local_rotation = heading_inverse[:, None] @ body_rotation
    local_velocity = (
        heading_inverse[:, None] @ body_linear_velocity.unsqueeze(-1)
    ).squeeze(-1)
    local_angular_velocity = (
        heading_inverse[:, None] @ body_angular_velocity.unsqueeze(-1)
    ).squeeze(-1)
    root_height = anchor_position[:, 2:3] - ground_height
    return torch.cat(
        (
            root_height,
            position_without_anchor.flatten(1),
            rotation_6d(local_rotation).flatten(1),
            local_velocity.flatten(1),
            local_angular_velocity.flatten(1),
        ),
        dim=-1,
    )


def build_max_coords_target_poses(
    current_position: Tensor,
    current_rotation: Tensor,
    current_linear_velocity: Tensor,
    current_angular_velocity: Tensor,
    target_position: Tensor,
    target_rotation: Tensor,
    target_linear_velocity: Tensor,
    target_angular_velocity: Tensor,
    *,
    anchor_body_index: int = 0,
) -> Tensor:
    """Match Metatron's with_relative=True, with_velocities=True target stream."""
    _validate_body_state(
        current_position,
        current_rotation,
        current_linear_velocity,
        current_angular_velocity,
        prefix="current",
    )
    _validate_body_state(
        target_position,
        target_rotation,
        target_linear_velocity,
        target_angular_velocity,
        prefix="target",
    )
    if target_position.ndim != 4:
        raise ValueError("target state must have shape [batch, future, bodies, features]")

    batch, future, bodies = target_position.shape[:3]
    if current_position.shape != (batch, bodies, 3):
        raise ValueError("current and target body layouts must agree")

    if not 0 <= anchor_body_index < bodies:
        raise ValueError("anchor_body_index is out of range")

    heading_inverse = heading_matrix(
        current_rotation[:, anchor_body_index]
    ).transpose(-1, -2)
    anchor_position = current_position[:, anchor_body_index]
    absolute_position = (
        heading_inverse[:, None, None]
        @ (target_position - anchor_position[:, None, None]).unsqueeze(-1)
    ).squeeze(-1)
    relative_position = (
        heading_inverse[:, None, None]
        @ (target_position - current_position[:, None]).unsqueeze(-1)
    ).squeeze(-1)
    absolute_rotation = heading_inverse[:, None, None] @ target_rotation
    relative_rotation = (
        current_rotation[:, None].transpose(-1, -2) @ target_rotation
    )
    relative_velocity = (
        heading_inverse[:, None, None]
        @ (target_linear_velocity - current_linear_velocity[:, None]).unsqueeze(-1)
    ).squeeze(-1)
    relative_angular_velocity = (
        heading_inverse[:, None, None]
        @ (target_angular_velocity - current_angular_velocity[:, None]).unsqueeze(-1)
    ).squeeze(-1)
    features = torch.cat(
        (
            absolute_position,
            relative_position,
            rotation_6d(absolute_rotation),
            rotation_6d(relative_rotation),
            relative_velocity,
            relative_angular_velocity,
        ),
        dim=-1,
    )
    return features.flatten(1)


def build_privileged_posterior_inputs(
    current_position: Tensor,
    current_rotation: Tensor,
    current_linear_velocity: Tensor,
    current_angular_velocity: Tensor,
    ground_height: Tensor,
    target_position: Tensor,
    target_rotation: Tensor,
    target_linear_velocity: Tensor,
    target_angular_velocity: Tensor,
    *,
    anchor_body_index: int = 0,
) -> PrivilegedPosteriorInputs:
    return PrivilegedPosteriorInputs(
        max_coords_obs=build_max_coords_observation(
            current_position,
            current_rotation,
            current_linear_velocity,
            current_angular_velocity,
            ground_height,
            anchor_body_index=anchor_body_index,
        ),
        mimic_target_poses=build_max_coords_target_poses(
            current_position,
            current_rotation,
            current_linear_velocity,
            current_angular_velocity,
            target_position,
            target_rotation,
            target_linear_velocity,
            target_angular_velocity,
            anchor_body_index=anchor_body_index,
        ),
    )
