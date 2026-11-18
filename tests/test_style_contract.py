from __future__ import annotations

import math

import torch

from h2_metatron.style_contract import (
    NUM_STYLE_FRAMES,
    STYLE_MASKS_PER_FRAME,
    build_style_features,
    sample_style_plan,
    style_frames,
)


BODY_IDS = torch.tensor((0, 1, 2, 3, 4))


def yaw_rotation(angle: float, *leading: int) -> torch.Tensor:
    cosine, sine = math.cos(angle), math.sin(angle)
    value = torch.tensor(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
    )
    return value.expand(*leading, 3, 3).clone()


def test_style_plan_supports_zero_to_five_visible_frames() -> None:
    hidden = sample_style_plan(
        16,
        "cpu",
        torch.Generator().manual_seed(1),
        visible_frame_count_probabilities=(1, 0, 0, 0, 0, 0),
    )
    assert not hidden.frame_masks.any()
    assert not hidden.condition_masks.any()

    full = sample_style_plan(
        16,
        "cpu",
        torch.Generator().manual_seed(2),
        visible_frame_count_probabilities=(0, 0, 0, 0, 0, 1),
    )
    assert full.frame_masks.all()
    assert full.condition_masks.shape == (16, NUM_STYLE_FRAMES, STYLE_MASKS_PER_FRAME)


def test_style_frames_clamp_to_clip_end() -> None:
    plan = sample_style_plan(
        2,
        "cpu",
        torch.Generator().manual_seed(3),
        visible_frame_count_probabilities=(0, 0, 0, 0, 0, 1),
    )
    frames, masks = style_frames(torch.tensor((10, 99)), torch.tensor((20, 100)), plan)
    assert (frames <= torch.tensor((20, 100))[:, None]).all()
    assert masks.all()


def test_style_features_are_world_translation_and_yaw_invariant() -> None:
    batch, bodies = 2, 5
    position = torch.randn(batch, NUM_STYLE_FRAMES, bodies, 3)
    rotation = yaw_rotation(0.0, batch, NUM_STYLE_FRAMES, bodies)
    velocity = torch.randn_like(position)
    angular_velocity = torch.randn_like(position)
    plan = sample_style_plan(
        batch,
        "cpu",
        torch.Generator().manual_seed(4),
        visible_frame_count_probabilities=(0, 0, 0, 0, 0, 1),
        profile_probabilities=(1, 0, 0),
        velocity_probability=1.0,
    )
    first = build_style_features(
        position, rotation, velocity, angular_velocity, BODY_IDS, plan
    )
    yaw = yaw_rotation(1.1, batch, NUM_STYLE_FRAMES)
    transformed_position = (
        yaw[:, :, None] @ position.unsqueeze(-1)
    ).squeeze(-1) + torch.tensor((8.0, -3.0, 2.0))
    transformed_rotation = yaw[:, :, None] @ rotation
    transformed_velocity = (
        yaw[:, :, None] @ velocity.unsqueeze(-1)
    ).squeeze(-1)
    transformed_angular_velocity = (
        yaw[:, :, None] @ angular_velocity.unsqueeze(-1)
    ).squeeze(-1)
    second = build_style_features(
        transformed_position,
        transformed_rotation,
        transformed_velocity,
        transformed_angular_velocity,
        BODY_IDS,
        plan,
    )
    torch.testing.assert_close(first.poses, second.poses, atol=2.0e-6, rtol=0)
    torch.testing.assert_close(first.velocities, second.velocities, atol=2.0e-6, rtol=0)


def test_hidden_style_values_are_zeroed() -> None:
    batch, bodies = 2, 5
    position = torch.randn(batch, NUM_STYLE_FRAMES, bodies, 3)
    rotation = yaw_rotation(0.0, batch, NUM_STYLE_FRAMES, bodies)
    velocity = torch.randn_like(position)
    plan = sample_style_plan(
        batch,
        "cpu",
        torch.Generator().manual_seed(5),
        visible_frame_count_probabilities=(1, 0, 0, 0, 0, 0),
    )
    features = build_style_features(
        position, rotation, velocity, velocity, BODY_IDS, plan
    )
    assert not features.poses.any()
    assert not features.velocities.any()
