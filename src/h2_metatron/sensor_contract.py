"""Deployable H2 sensor-only observations for the Metatron prior."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import torch
from torch import Tensor


HISTORY_LAGS = (8, 4, 3, 2, 1)
NUM_JOINTS = 31
NUM_CONDITIONABLE_BODIES = 5
FK_FEATURE_DIM = NUM_CONDITIONABLE_BODIES * 9
REDUCED_SENSOR_DIM = 2 * NUM_JOINTS + 6
CURRENT_STATE_DIM = FK_FEATURE_DIM + REDUCED_SENSOR_DIM + NUM_JOINTS
HISTORY_TOKEN_DIM = CURRENT_STATE_DIM + 1


class H2Kinematics(Protocol):
    """Subset of the existing H2 Kinematics interface used by the prior."""

    def forward(
        self,
        position: Tensor,
        rotation: Tensor,
        linear_velocity: Tensor,
        angular_velocity: Tensor,
        joint_position: Tensor,
        joint_velocity: Tensor,
        all_bodies: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]: ...


@dataclass(frozen=True)
class CurrentSensorInputs:
    fk_max_coords_obs: Tensor
    reduced_coords_obs: Tensor
    last_action: Tensor

    @property
    def concatenated(self) -> Tensor:
        return torch.cat(
            (self.fk_max_coords_obs, self.reduced_coords_obs, self.last_action), dim=-1
        )


def _require_shape(value: Tensor, suffix: tuple[int, ...], name: str) -> None:
    if value.ndim != len(suffix) + 1 or tuple(value.shape[1:]) != suffix:
        raise ValueError(f"{name} must have shape [batch, {', '.join(map(str, suffix))}]")


def heading_matrix(rotation: Tensor) -> Tensor:
    """Yaw-only rotation matrix using the projected local x axis."""
    forward_x = rotation[..., 0, 0]
    forward_y = rotation[..., 1, 0]
    norm = torch.sqrt(forward_x.square() + forward_y.square() + 1.0e-9)
    cosine = forward_x / norm
    sine = forward_y / norm
    zero = torch.zeros_like(cosine)
    one = torch.ones_like(cosine)
    return torch.stack(
        (cosine, -sine, zero, sine, cosine, zero, zero, zero, one), dim=-1
    ).reshape(rotation.shape)


def rotation_6d(rotation: Tensor) -> Tensor:
    return rotation[..., :, :2].reshape(*rotation.shape[:-2], 6)


def five_body_fk_features(
    kinematics: H2Kinematics,
    joint_position: Tensor,
    root_rotation: Tensor,
    conditionable_tracked_indices: Tensor,
) -> Tensor:
    """Compute five body poses in the current pelvis-heading frame."""
    _require_shape(joint_position, (NUM_JOINTS,), "joint_position")
    _require_shape(root_rotation, (3, 3), "root_rotation")
    if tuple(conditionable_tracked_indices.shape) != (NUM_CONDITIONABLE_BODIES,):
        raise ValueError("conditionable_tracked_indices must select exactly five bodies")

    batch = joint_position.shape[0]
    zero3 = joint_position.new_zeros(batch, 3)
    zero_joint = torch.zeros_like(joint_position)
    body_position, body_rotation, _, _ = kinematics.forward(
        zero3,
        root_rotation,
        zero3,
        zero3,
        joint_position,
        zero_joint,
    )
    indices = conditionable_tracked_indices.to(
        device=joint_position.device, dtype=torch.long
    )
    selected_position = body_position.index_select(1, indices)
    selected_rotation = body_rotation.index_select(1, indices)
    pelvis_position = body_position[:, :1]
    heading_inverse = heading_matrix(root_rotation).transpose(-1, -2)
    local_position = (
        heading_inverse[:, None] @ (selected_position - pelvis_position).unsqueeze(-1)
    ).squeeze(-1)
    local_rotation = heading_inverse[:, None] @ selected_rotation
    features = torch.cat((local_position, rotation_6d(local_rotation)), dim=-1)
    return features.flatten(1)


def reduced_sensor_features(
    joint_position: Tensor,
    joint_velocity: Tensor,
    root_rotation: Tensor,
    root_local_angular_velocity: Tensor,
    projected_gravity: Tensor | None = None,
) -> Tensor:
    """Official reduced coordinates: q, qd, gyro and projected gravity."""
    _require_shape(joint_position, (NUM_JOINTS,), "joint_position")
    _require_shape(joint_velocity, (NUM_JOINTS,), "joint_velocity")
    _require_shape(root_rotation, (3, 3), "root_rotation")
    _require_shape(root_local_angular_velocity, (3,), "root_local_angular_velocity")
    if projected_gravity is None:
        gravity_world = root_rotation.new_tensor((0.0, 0.0, -1.0))
        projected_gravity = (
            root_rotation.transpose(-1, -2)
            @ gravity_world.expand_as(root_local_angular_velocity).unsqueeze(-1)
        ).squeeze(-1)
    else:
        _require_shape(projected_gravity, (3,), "projected_gravity")

    return torch.cat(
        (
            joint_position,
            joint_velocity,
            root_local_angular_velocity,
            projected_gravity,
        ),
        dim=-1,
    )


def build_current_sensor_inputs(
    kinematics: H2Kinematics,
    joint_position: Tensor,
    joint_velocity: Tensor,
    root_rotation: Tensor,
    root_local_angular_velocity: Tensor,
    last_action: Tensor,
    conditionable_tracked_indices: Tensor,
    projected_gravity: Tensor | None = None,
) -> CurrentSensorInputs:
    _require_shape(last_action, (NUM_JOINTS,), "last_action")
    inputs = CurrentSensorInputs(
        fk_max_coords_obs=five_body_fk_features(
            kinematics,
            joint_position,
            root_rotation,
            conditionable_tracked_indices,
        ),
        reduced_coords_obs=reduced_sensor_features(
            joint_position,
            joint_velocity,
            root_rotation,
            root_local_angular_velocity,
            projected_gravity,
        ),
        last_action=last_action,
    )
    if inputs.concatenated.shape[-1] != CURRENT_STATE_DIM:
        raise RuntimeError("current sensor contract width drifted")

    return inputs


def _select_previous(history: Tensor, lags: Sequence[int]) -> Tensor:
    if history.ndim < 3:
        raise ValueError("history must have shape [batch, previous_steps, features]")

    if not lags or min(lags) < 1 or max(lags) > history.shape[1]:
        raise ValueError("history lags must be positive and available")

    indices = history.new_tensor(
        [history.shape[1] - lag for lag in lags], dtype=torch.long
    )
    return history.index_select(1, indices)


def build_history_tokens(
    kinematics: H2Kinematics,
    joint_position_history: Tensor,
    joint_velocity_history: Tensor,
    root_rotation_history: Tensor,
    root_local_angular_velocity_history: Tensor,
    incoming_action_history: Tensor,
    conditionable_tracked_indices: Tensor,
    dt: float,
    lags: Sequence[int] = HISTORY_LAGS,
    projected_gravity_history: Tensor | None = None,
) -> Tensor:
    """Build previous-only history tokens in the requested lag order."""
    if not torch.isfinite(torch.tensor(dt)) or dt <= 0:
        raise ValueError("dt must be finite and positive")

    selected = tuple(
        _select_previous(value, lags)
        for value in (
            joint_position_history,
            joint_velocity_history,
            root_rotation_history,
            root_local_angular_velocity_history,
            incoming_action_history,
        )
    )
    joint_position, joint_velocity, root_rotation, gyro, action = selected
    projected_gravity = (
        _select_previous(projected_gravity_history, lags)
        if projected_gravity_history is not None
        else None
    )
    batch, steps = joint_position.shape[:2]
    flat = lambda value: value.flatten(0, 1)
    current = build_current_sensor_inputs(
        kinematics,
        flat(joint_position),
        flat(joint_velocity),
        flat(root_rotation),
        flat(gyro),
        flat(action),
        conditionable_tracked_indices,
        flat(projected_gravity) if projected_gravity is not None else None,
    ).concatenated.reshape(batch, steps, CURRENT_STATE_DIM)
    age = current.new_tensor(lags).view(1, steps, 1) * dt
    tokens = torch.cat((current, age.expand(batch, -1, -1)), dim=-1)
    if tokens.shape[-1] != HISTORY_TOKEN_DIM:
        raise RuntimeError("history sensor contract width drifted")

    return tokens
