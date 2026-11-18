from __future__ import annotations

import math

import torch

from h2_metatron.sensor_contract import (
    CURRENT_STATE_DIM,
    HISTORY_LAGS,
    HISTORY_TOKEN_DIM,
    build_current_sensor_inputs,
    build_history_tokens,
    reduced_sensor_features,
)


class FakeKinematics:
    def forward(
        self,
        position,
        rotation,
        linear_velocity,
        angular_velocity,
        joint_position,
        joint_velocity,
        all_bodies=False,
    ):
        del linear_velocity, angular_velocity, joint_velocity, all_bodies
        batch = joint_position.shape[0]
        offsets = joint_position.new_tensor(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.5],
                [0.0, 0.3, 0.8],
                [0.0, -0.3, 0.8],
                [0.0, 0.1, -0.9],
                [0.0, -0.1, -0.9],
            ]
        ).expand(batch, -1, -1)
        body_position = position[:, None] + (rotation[:, None] @ offsets.unsqueeze(-1)).squeeze(-1)
        body_rotation = rotation[:, None].expand(-1, offsets.shape[1], -1, -1)
        zeros = torch.zeros_like(body_position)
        return body_position, body_rotation, zeros, zeros


INDICES = torch.tensor((0, 2, 3, 4, 5))


def yaw_rotation(angle: float, batch: int) -> torch.Tensor:
    cosine, sine = math.cos(angle), math.sin(angle)
    value = torch.tensor(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
    )
    return value.expand(batch, -1, -1).clone()


def test_current_sensor_contract_is_144d_and_yaw_invariant() -> None:
    batch = 3
    q = torch.zeros(batch, 31)
    qd = torch.zeros_like(q)
    gyro = torch.zeros(batch, 3)
    action = torch.zeros_like(q)
    identity = torch.eye(3).expand(batch, -1, -1).clone()
    rotated = yaw_rotation(1.2, batch)
    first = build_current_sensor_inputs(
        FakeKinematics(), q, qd, identity, gyro, action, INDICES
    )
    second = build_current_sensor_inputs(
        FakeKinematics(), q, qd, rotated, gyro, action, INDICES
    )
    assert first.concatenated.shape == (batch, CURRENT_STATE_DIM)
    torch.testing.assert_close(first.concatenated, second.concatenated, atol=1.0e-6, rtol=0)


def test_history_is_previous_only_and_preserves_requested_lag_order() -> None:
    batch, previous = 2, 8
    q = torch.zeros(batch, previous, 31)
    for index in range(previous):
        q[:, index] = float(index)

    qd = torch.zeros_like(q)
    rotation = torch.eye(3).expand(batch, previous, -1, -1).clone()
    gyro = torch.zeros(batch, previous, 3)
    action = torch.zeros_like(q)
    action[..., 0] = torch.arange(previous)
    tokens = build_history_tokens(
        FakeKinematics(), q, qd, rotation, gyro, action, INDICES, dt=0.02
    )
    assert tokens.shape == (batch, len(HISTORY_LAGS), HISTORY_TOKEN_DIM)
    expected_frames = torch.tensor((0.0, 4.0, 5.0, 6.0, 7.0))
    torch.testing.assert_close(tokens[0, :, 45], expected_frames)
    torch.testing.assert_close(
        tokens[0, :, -1], torch.tensor(HISTORY_LAGS, dtype=tokens.dtype) * 0.02
    )


def test_sensor_contract_has_no_reference_input() -> None:
    names = build_current_sensor_inputs.__code__.co_varnames[
        : build_current_sensor_inputs.__code__.co_argcount
    ]
    assert all("reference" not in name and "motion" not in name for name in names)


def test_explicit_noisy_projected_gravity_overrides_pose_derived_value() -> None:
    batch = 2
    noisy_gravity = torch.tensor(((0.1, 0.2, -0.9), (-0.1, 0.0, -0.8)))
    reduced = reduced_sensor_features(
        torch.zeros(batch, 31),
        torch.zeros(batch, 31),
        torch.eye(3).expand(batch, -1, -1).clone(),
        torch.zeros(batch, 3),
        noisy_gravity,
    )
    torch.testing.assert_close(reduced[:, -3:], noisy_gravity)
