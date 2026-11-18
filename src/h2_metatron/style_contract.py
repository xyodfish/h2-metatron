"""Untimed Metatron style prompts aligned with the official MaskedMimic contract."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import Tensor

from .goal_contract import NUM_CONDITIONABLE_BODIES
from .sensor_contract import heading_matrix, rotation_6d


NUM_STYLE_FRAMES = 5
STYLE_POSE_FEATURES_PER_BODY = 9
STYLE_VELOCITY_FEATURES_PER_BODY = 6
STYLE_MASKS_PER_FRAME = NUM_CONDITIONABLE_BODIES * 2 + 1


@dataclass(frozen=True)
class StylePlan:
    offsets_seconds: Tensor
    frame_masks: Tensor
    condition_masks: Tensor


@dataclass(frozen=True)
class StyleFeatures:
    poses: Tensor
    velocities: Tensor
    condition_masks: Tensor
    frame_masks: Tensor


def _profile_body_masks(
    profile_ids: Tensor,
    generator: torch.Generator | None,
) -> Tensor:
    num_envs = profile_ids.shape[0]
    device = profile_ids.device
    dense = profile_ids == 0
    sparse = profile_ids == 2
    body_count = (
        torch.rand(num_envs, device=device, generator=generator)
        * (NUM_CONDITIONABLE_BODIES - 1)
        + 1
    ).round().long()
    body_count[dense] = NUM_CONDITIONABLE_BODIES
    body_count[sparse] = 1
    constraint_states = torch.randint(
        3,
        (num_envs, NUM_CONDITIONABLE_BODIES),
        device=device,
        generator=generator,
    )
    body_order = torch.rand(
        num_envs,
        NUM_CONDITIONABLE_BODIES,
        device=device,
        generator=generator,
    ).argsort(1)
    body_ranks = torch.empty_like(body_order).scatter_(
        1,
        body_order,
        torch.arange(NUM_CONDITIONABLE_BODIES, device=device).expand_as(body_order),
    )
    selected = body_ranks < body_count.unsqueeze(-1)
    masks = torch.stack(
        (constraint_states <= 1, constraint_states >= 1), dim=-1
    )
    masks &= selected.unsqueeze(-1)
    masks[dense] = True
    return masks


def sample_style_plan(
    num_envs: int,
    device: torch.device | str,
    generator: torch.Generator | None = None,
    *,
    window_seconds: float = 2.0,
    near_time_bias_power: float = 2.0,
    velocity_probability: float = 0.5,
    visible_frame_count_probabilities: Sequence[float] = (
        0.5,
        0.1,
        0.1,
        0.1,
        0.1,
        0.1,
    ),
    profile_probabilities: Sequence[float] = (0.2, 0.6, 0.2),
) -> StylePlan:
    """Sample the official episode-fixed, untimed five-frame style plan."""
    if num_envs < 0:
        raise ValueError("num_envs must be nonnegative")

    if not math.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be finite and positive")

    if not math.isfinite(near_time_bias_power) or near_time_bias_power < 1:
        raise ValueError("near_time_bias_power must be finite and at least one")

    if not 0 <= velocity_probability <= 1:
        raise ValueError("velocity_probability must be in [0, 1]")

    count_weights = torch.tensor(
        visible_frame_count_probabilities, dtype=torch.float32, device=device
    )
    if count_weights.shape != (NUM_STYLE_FRAMES + 1,):
        raise ValueError("style count weights must cover counts zero through five")

    profile_weights = torch.tensor(
        profile_probabilities, dtype=torch.float32, device=device
    )
    if profile_weights.shape != (3,):
        raise ValueError("profile probabilities must contain three weights")

    for weights, name in (
        (count_weights, "style count weights"),
        (profile_weights, "profile probabilities"),
    ):
        if not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError(f"{name} must have finite nonnegative mass")

    offsets = (
        torch.rand(
            num_envs, NUM_STYLE_FRAMES, device=device, generator=generator
        ).pow(near_time_bias_power)
        * window_seconds
    )
    counts = torch.multinomial(
        count_weights / count_weights.sum(),
        num_envs,
        replacement=True,
        generator=generator,
    )
    ranks = (
        torch.rand(
            num_envs, NUM_STYLE_FRAMES, device=device, generator=generator
        )
        .argsort(-1)
        .argsort(-1)
    )
    frame_masks = ranks < counts[:, None]
    profile_ids = torch.multinomial(
        profile_weights / profile_weights.sum(),
        num_envs,
        replacement=True,
        generator=generator,
    )
    body_masks = _profile_body_masks(profile_ids, generator)
    velocity_mask = (
        torch.rand(num_envs, 1, device=device, generator=generator)
        < velocity_probability
    )
    conditions = torch.cat((body_masks.flatten(1), velocity_mask), dim=-1)
    condition_masks = conditions[:, None] & frame_masks[..., None]
    return StylePlan(offsets, frame_masks, condition_masks)


def style_frames(
    current_frames: Tensor,
    clip_end_frames: Tensor,
    plan: StylePlan,
    *,
    dt: float = 0.02,
) -> tuple[Tensor, Tensor]:
    if current_frames.ndim != 1 or clip_end_frames.shape != current_frames.shape:
        raise ValueError("current_frames and clip_end_frames must be aligned vectors")

    if plan.offsets_seconds.shape != (current_frames.shape[0], NUM_STYLE_FRAMES):
        raise ValueError("style plan batch does not match frames")

    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")

    offsets = (plan.offsets_seconds / dt).round().long().clamp_min(0)
    frames = torch.minimum(current_frames[:, None] + offsets, clip_end_frames[:, None])
    valid = current_frames <= clip_end_frames
    return frames, plan.frame_masks & valid[:, None]


def build_style_features(
    reference_position: Tensor,
    reference_rotation: Tensor,
    reference_linear_velocity: Tensor,
    reference_angular_velocity: Tensor,
    conditionable_tracked_indices: Tensor,
    plan: StylePlan,
) -> StyleFeatures:
    """Canonicalize each style frame in its own pelvis-heading and ground frame."""
    if reference_position.ndim != 4 or reference_position.shape[-1] != 3:
        raise ValueError("reference_position must have shape [batch, frames, bodies, 3]")

    batch, frames, bodies = reference_position.shape[:3]
    if frames != NUM_STYLE_FRAMES:
        raise ValueError("style input must contain five frames")

    if reference_rotation.shape != (batch, frames, bodies, 3, 3):
        raise ValueError("reference_rotation must match style positions")

    if reference_linear_velocity.shape != reference_position.shape:
        raise ValueError("reference_linear_velocity must match style positions")

    if reference_angular_velocity.shape != reference_position.shape:
        raise ValueError("reference_angular_velocity must match style positions")

    if plan.condition_masks.shape != (batch, frames, STYLE_MASKS_PER_FRAME):
        raise ValueError("style condition mask shape is invalid")

    if conditionable_tracked_indices.shape != (NUM_CONDITIONABLE_BODIES,):
        raise ValueError("conditionable_tracked_indices must select five bodies")

    indices = conditionable_tracked_indices.to(
        device=reference_position.device, dtype=torch.long
    )
    selected_position = reference_position.index_select(2, indices)
    selected_rotation = reference_rotation.index_select(2, indices)
    selected_velocity = reference_linear_velocity.index_select(2, indices)
    selected_angular_velocity = reference_angular_velocity.index_select(2, indices)
    anchor_position = reference_position[:, :, 0]
    heading_inverse = heading_matrix(reference_rotation[:, :, 0]).transpose(-1, -2)
    relative_xy = selected_position[..., :2] - anchor_position[:, :, None, :2]
    relative_xy3 = torch.cat(
        (relative_xy, torch.zeros_like(relative_xy[..., :1])), dim=-1
    )
    local_xy = (
        heading_inverse[:, :, None] @ relative_xy3.unsqueeze(-1)
    ).squeeze(-1)[..., :2]
    lowest = reference_position[..., 2].amin(dim=-1, keepdim=True)
    local_z = selected_position[..., 2:3] - lowest[:, :, None]
    local_position = torch.cat((local_xy, local_z), dim=-1)
    local_rotation = heading_inverse[:, :, None] @ selected_rotation
    local_velocity = (
        heading_inverse[:, :, None] @ selected_velocity.unsqueeze(-1)
    ).squeeze(-1)
    local_angular_velocity = (
        heading_inverse[:, :, None] @ selected_angular_velocity.unsqueeze(-1)
    ).squeeze(-1)

    body_masks = plan.condition_masks[..., :-1].view(
        batch, frames, NUM_CONDITIONABLE_BODIES, 2
    )
    pose = torch.cat((local_position, rotation_6d(local_rotation)), dim=-1)
    pose[..., :3] *= body_masks[..., 0:1]
    pose[..., 3:] *= body_masks[..., 1:2]
    velocity = torch.cat((local_velocity, local_angular_velocity), dim=-1)
    visible_bodies = body_masks.any(dim=-1, keepdim=True)
    velocity_active = plan.condition_masks[..., -1:].unsqueeze(2)
    velocity *= visible_bodies & velocity_active
    return StyleFeatures(
        poses=pose.flatten(2),
        velocities=velocity.flatten(2),
        condition_masks=plan.condition_masks,
        frame_masks=plan.frame_masks,
    )
