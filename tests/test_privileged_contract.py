from __future__ import annotations

import math

import torch

from h2_metatron.privileged_contract import (
    build_max_coords_observation,
    build_privileged_posterior_inputs,
)


def yaw_rotation(angle: float, *leading: int) -> torch.Tensor:
    cosine, sine = math.cos(angle), math.sin(angle)
    value = torch.tensor(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
    )
    return value.expand(*leading, 3, 3).clone()


def test_max_coords_matches_official_width_and_is_heading_local() -> None:
    batch, bodies = 2, 7
    position = torch.randn(batch, bodies, 3)
    rotation = yaw_rotation(0.0, batch, bodies)
    velocity = torch.randn_like(position)
    angular_velocity = torch.randn_like(position)
    first = build_max_coords_observation(
        position, rotation, velocity, angular_velocity, torch.zeros(batch)
    )
    assert first.shape == (batch, 15 * bodies - 2)

    yaw = yaw_rotation(0.8, batch)
    second = build_max_coords_observation(
        (yaw[:, None] @ position.unsqueeze(-1)).squeeze(-1),
        yaw[:, None] @ rotation,
        (yaw[:, None] @ velocity.unsqueeze(-1)).squeeze(-1),
        (yaw[:, None] @ angular_velocity.unsqueeze(-1)).squeeze(-1),
        torch.zeros(batch),
    )
    torch.testing.assert_close(first, second, atol=2.0e-6, rtol=0)


def test_privileged_future_contains_full_unmasked_reference() -> None:
    batch, future, bodies = 2, 7, 6
    position = torch.randn(batch, bodies, 3)
    rotation = yaw_rotation(0.0, batch, bodies)
    velocity = torch.randn_like(position)
    target_position = torch.randn(batch, future, bodies, 3)
    target_rotation = yaw_rotation(0.0, batch, future, bodies)
    target_velocity = torch.randn_like(target_position)
    inputs = build_privileged_posterior_inputs(
        position,
        rotation,
        velocity,
        velocity,
        torch.zeros(batch),
        target_position,
        target_rotation,
        target_velocity,
        target_velocity,
    )
    assert inputs.max_coords_obs.shape == (batch, 15 * bodies - 2)
    assert inputs.mimic_target_poses.shape == (batch, future * bodies * 24)
    changed = target_position.clone()
    changed[:, :, -1, 0] += 10.0
    changed_inputs = build_privileged_posterior_inputs(
        position,
        rotation,
        velocity,
        velocity,
        torch.zeros(batch),
        changed,
        target_rotation,
        target_velocity,
        target_velocity,
    )
    assert not torch.equal(inputs.mimic_target_poses, changed_inputs.mimic_target_poses)


def test_prior_modules_do_not_accept_privileged_reference_fields() -> None:
    from h2_metatron.sensor_contract import build_current_sensor_inputs

    names = build_current_sensor_inputs.__code__.co_varnames[
        : build_current_sensor_inputs.__code__.co_argcount
    ]
    forbidden = ("target", "reference", "future", "contact", "ground_height")
    assert all(not any(term in name for term in forbidden) for name in names)
