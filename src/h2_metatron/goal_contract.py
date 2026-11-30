"""Masked Metatron goal plans and H2 task-space feature construction."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
import torch.nn.functional as functional
from torch import Tensor

from .sensor_contract import heading_matrix, rotation_6d


NUM_FUTURE_SLOTS = 5
NUM_CONDITIONABLE_BODIES = 5
ANCHOR_CONDITIONABLE_INDEX = 0
GLOBAL_FEATURES_PER_BODY = 12
LOCAL_FEATURES_PER_BODY = 9
GLOBAL_MASKS_PER_SLOT = NUM_CONDITIONABLE_BODIES * 2 + 4
LOCAL_MASKS_PER_SLOT = NUM_CONDITIONABLE_BODIES * 2


@dataclass(frozen=True)
class TargetPlan:
    offsets_seconds: Tensor
    body_masks: Tensor
    frame_masks: Tensor
    profile_ids: Tensor
    anchor_translation_masks: Tensor
    anchor_rotation_masks: Tensor


@dataclass(frozen=True)
class TimedTargetFrames:
    frames: Tensor
    time_offsets: Tensor
    frame_masks: Tensor


def _validate_probability(value: float, name: str) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1]")


def sample_target_plan(
    num_envs: int,
    device: torch.device | str,
    generator: torch.Generator | None = None,
    *,
    dt: float = 0.02,
    profile_probabilities: Sequence[float] = (0.2, 0.6, 0.2),
    gap_min_seconds: float = 0.1,
    gap_max_seconds: float = 2.0,
    visible_frame_probability: float = 0.8,
    stream_probability: float = 0.5,
) -> TargetPlan:
    """Sample the official episode-fixed dense/intermediate/sparse prompt plan."""
    if num_envs < 0:
        raise ValueError("num_envs must be nonnegative")

    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")

    if len(profile_probabilities) != 3:
        raise ValueError("profile_probabilities must contain dense/intermediate/sparse")

    weights = torch.tensor(profile_probabilities, dtype=torch.float32, device=device)
    if not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("profile probabilities must have finite nonnegative mass")

    if not 0 < gap_min_seconds <= gap_max_seconds:
        raise ValueError("target gap range must be positive and ordered")

    _validate_probability(visible_frame_probability, "visible_frame_probability")
    _validate_probability(stream_probability, "stream_probability")
    weights = weights / weights.sum()
    profile_ids = torch.multinomial(
        weights, num_envs, replacement=True, generator=generator
    )
    dense = profile_ids == 0
    sparse = profile_ids == 2

    gap_span = gap_max_seconds - gap_min_seconds
    lower = weights.new_tensor((0.0, 0.25, 0.65))[profile_ids]
    upper = weights.new_tensor((0.25, 0.65, 1.0))[profile_ids]
    gap_low = gap_min_seconds + gap_span * lower
    gap_high = gap_min_seconds + gap_span * upper
    gap = gap_low + torch.rand(
        num_envs, device=device, generator=generator
    ) * (gap_high - gap_low)
    slots = torch.arange(1, NUM_FUTURE_SLOTS + 1, device=device)
    offsets = gap.clamp_min(dt).unsqueeze(-1) * slots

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
        num_envs, NUM_CONDITIONABLE_BODIES, device=device, generator=generator
    ).argsort(1)
    body_ranks = torch.empty_like(body_order).scatter_(
        1,
        body_order,
        torch.arange(NUM_CONDITIONABLE_BODIES, device=device).expand_as(body_order),
    )
    selected_bodies = body_ranks < body_count.unsqueeze(-1)
    body_mask = torch.stack(
        (constraint_states <= 1, constraint_states >= 1), dim=-1
    )
    body_mask &= selected_bodies.unsqueeze(-1)
    body_mask[dense] = True

    frame_visible = (
        torch.rand(
            num_envs, NUM_FUTURE_SLOTS, device=device, generator=generator
        )
        < visible_frame_probability
    )
    frame_visible[dense] = True
    sparse_ids = sparse.nonzero().squeeze(-1)
    if sparse_ids.numel() > 0:
        frame_visible[sparse_ids] = False
        visible_ids = torch.randint(
            NUM_FUTURE_SLOTS,
            (len(sparse_ids),),
            device=device,
            generator=generator,
        )
        frame_visible[sparse_ids, visible_ids] = True

    body_masks = body_mask.unsqueeze(1) & frame_visible[:, :, None, None]
    if stream_probability == 0.0:
        body_masks.zero_()
    elif stream_probability < 1.0:
        enabled = (
            torch.rand(num_envs, device=device, generator=generator)
            < stream_probability
        )
        body_masks &= enabled[:, None, None, None]

    translation_mode = torch.randint(
        3, (num_envs,), device=device, generator=generator
    )
    rotation_mode = torch.randint(
        2, (num_envs,), device=device, generator=generator
    )
    translation = torch.stack(
        (translation_mode != 1, translation_mode != 0), dim=-1
    )
    rotation = torch.stack((rotation_mode == 0, rotation_mode == 1), dim=-1)
    translation[dense] = True
    rotation[dense, 0] = True
    rotation[dense, 1] = False
    anchor_active = body_masks[:, :, ANCHOR_CONDITIONABLE_INDEX]
    anchor_translation = translation[:, None] & anchor_active[..., 0:1]
    anchor_rotation = rotation[:, None] & anchor_active[..., 1:2]
    frame_masks = body_masks.flatten(2).any(-1)
    return TargetPlan(
        offsets_seconds=offsets,
        body_masks=body_masks,
        frame_masks=frame_masks,
        profile_ids=profile_ids,
        anchor_translation_masks=anchor_translation,
        anchor_rotation_masks=anchor_rotation,
    )


def rebase_target_frames(
    current_frames: Tensor,
    clip_end_frames: Tensor,
    plan: TargetPlan,
    dt: float = 0.02,
    episode_step: Tensor | None = None,
) -> TimedTargetFrames:
    if current_frames.ndim != 1 or clip_end_frames.shape != current_frames.shape:
        raise ValueError("current_frames and clip_end_frames must be 1D and aligned")

    if plan.offsets_seconds.shape != (current_frames.shape[0], NUM_FUTURE_SLOTS):
        raise ValueError("target plan batch does not match frames")

    offset_frames = (plan.offsets_seconds / dt).round().long().clamp_min(1)
    phase = 0 if episode_step is None else episode_step.remainder(offset_frames[:, 0])
    anchor = current_frames - phase
    frames = torch.minimum(
        anchor[:, None] + offset_frames, clip_end_frames[:, None]
    )
    time_offsets = (frames - current_frames[:, None]).to(plan.offsets_seconds.dtype) * dt
    valid = frames > current_frames[:, None]
    return TimedTargetFrames(
        frames=frames,
        time_offsets=time_offsets,
        frame_masks=plan.frame_masks & valid,
    )


def _validate_pose_inputs(
    current_position: Tensor,
    current_rotation: Tensor,
    target_position: Tensor,
    target_rotation: Tensor,
    conditionable_tracked_indices: Tensor,
    plan: TargetPlan,
) -> None:
    if current_position.ndim != 3 or current_position.shape[-1] != 3:
        raise ValueError("current_position must have shape [batch, bodies, 3]")

    if current_rotation.shape != (*current_position.shape[:2], 3, 3):
        raise ValueError("current_rotation must match current_position bodies")

    expected_target = (
        current_position.shape[0],
        NUM_FUTURE_SLOTS,
        current_position.shape[1],
    )
    if target_position.shape != (*expected_target, 3):
        raise ValueError("target_position must have shape [batch, 5, bodies, 3]")

    if target_rotation.shape != (*expected_target, 3, 3):
        raise ValueError("target_rotation must match target_position bodies")

    if tuple(conditionable_tracked_indices.shape) != (NUM_CONDITIONABLE_BODIES,):
        raise ValueError("conditionable_tracked_indices must select exactly five bodies")

    if plan.body_masks.shape != (
        current_position.shape[0],
        NUM_FUTURE_SLOTS,
        NUM_CONDITIONABLE_BODIES,
        2,
    ):
        raise ValueError("body mask shape does not match goal tensors")


def build_global_goal_features(
    current_position: Tensor,
    current_rotation: Tensor,
    target_position: Tensor,
    target_rotation: Tensor,
    conditionable_tracked_indices: Tensor,
    plan: TargetPlan,
    *, current_ground: Tensor | None = None, target_ground: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Official body-relative, independently grounded global target features."""
    _validate_pose_inputs(
        current_position,
        current_rotation,
        target_position,
        target_rotation,
        conditionable_tracked_indices,
        plan,
    )
    indices = conditionable_tracked_indices.to(
        device=current_position.device, dtype=torch.long
    )
    if current_ground is None:
        current_ground = current_position[..., 2].amin(dim=-1, keepdim=True)
    if target_ground is None:
        target_ground = target_position[..., 2].amin(dim=-1, keepdim=True)
    grounded_current = current_position.clone()
    grounded_target = target_position.clone()
    grounded_current[..., 2] -= current_ground
    grounded_target[..., 2] -= target_ground
    selected_current_position = grounded_current.index_select(1, indices)
    selected_current_rotation = current_rotation.index_select(1, indices)
    selected_target_position = grounded_target.index_select(2, indices)
    selected_target_rotation = target_rotation.index_select(2, indices)

    heading_inverse = heading_matrix(current_rotation[:, 0]).transpose(-1, -2)
    relative_position = (
        heading_inverse[:, None, None]
        @ (selected_target_position - selected_current_position[:, None]).unsqueeze(-1)
    ).squeeze(-1)
    position_features = functional.pad(relative_position, (0, 3))
    relative_rotation = (
        selected_current_rotation[:, None].transpose(-1, -2)
        @ selected_target_rotation
    )
    rotation_features = rotation_6d(relative_rotation)

    anchor = ANCHOR_CONDITIONABLE_INDEX
    translation_masks = plan.anchor_translation_masks
    anchor_position = position_features[:, :, anchor]
    xy_active = translation_masks[..., 0:1]
    z_active = translation_masks[..., 1:2]
    anchor_position[..., :2] *= xy_active
    anchor_position[..., 2:3] *= z_active
    position_features[:, :, anchor] = anchor_position

    full_active = plan.anchor_rotation_masks[..., 0:1]
    heading_active = plan.anchor_rotation_masks[..., 1:2]
    current_heading = heading_matrix(current_rotation[:, 0])
    target_heading = heading_matrix(target_rotation[:, :, 0])
    heading_relative = current_heading[:, None].transpose(-1, -2) @ target_heading
    heading_features = rotation_6d(heading_relative)
    rotation_features[:, :, anchor] = torch.where(
        full_active,
        rotation_features[:, :, anchor],
        heading_features * heading_active,
    )

    position_features *= plan.body_masks[..., 0:1]
    rotation_features *= plan.body_masks[..., 1:2]
    features = torch.cat((position_features, rotation_features), dim=-1)
    masks = torch.cat(
        (
            plan.body_masks.flatten(2),
            plan.anchor_translation_masks,
            plan.anchor_rotation_masks,
        ),
        dim=-1,
    )
    return features.flatten(2), masks


def build_local_goal_features(
    target_position: Tensor,
    target_rotation: Tensor,
    conditionable_tracked_indices: Tensor,
    plan: TargetPlan,
) -> tuple[Tensor, Tensor]:
    """Express targets in their own pelvis-heading and ground frame."""
    batch, steps, bodies = target_position.shape[:3]
    if (batch, steps) != plan.body_masks.shape[:2] or steps != NUM_FUTURE_SLOTS:
        raise ValueError("target poses and plan must share batch and five slots")

    if target_rotation.shape != (batch, steps, bodies, 3, 3):
        raise ValueError("target_rotation must match target_position")

    indices = conditionable_tracked_indices.to(
        device=target_position.device, dtype=torch.long
    )
    selected_position = target_position.index_select(2, indices)
    selected_rotation = target_rotation.index_select(2, indices)
    anchor_position = target_position[:, :, 0]
    heading_inverse = heading_matrix(target_rotation[:, :, 0]).transpose(-1, -2)
    relative_xy = selected_position[..., :2] - anchor_position[:, :, None, :2]
    relative_xy3 = torch.cat((relative_xy, torch.zeros_like(relative_xy[..., :1])), -1)
    local_xy = (
        heading_inverse[:, :, None] @ relative_xy3.unsqueeze(-1)
    ).squeeze(-1)[..., :2]
    lowest = target_position[..., 2].amin(dim=-1, keepdim=True)
    local_z = selected_position[..., 2:3] - lowest[:, :, None]
    local_position = torch.cat((local_xy, local_z), dim=-1)
    local_rotation = heading_inverse[:, :, None] @ selected_rotation
    position = local_position * plan.body_masks[..., 0:1]
    rotation = rotation_6d(local_rotation) * plan.body_masks[..., 1:2]
    return torch.cat((position, rotation), dim=-1).flatten(2), plan.body_masks.flatten(2)


def build_velocity_command(
    current_root_rotation: Tensor,
    current_root_position: Tensor,
    future_root_position: Tensor,
    duration_seconds: Tensor,
    visible: Tensor,
) -> Tensor:
    if duration_seconds.ndim != 1 or visible.shape != (duration_seconds.shape[0], 1):
        raise ValueError("velocity duration and mask must be batched")

    average = (future_root_position - current_root_position) / duration_seconds.clamp_min(
        1.0e-6
    )[:, None]
    local = (
        heading_matrix(current_root_rotation).transpose(-1, -2)
        @ average.unsqueeze(-1)
    ).squeeze(-1)
    valid = visible.bool() & (duration_seconds > 0)[:, None]
    return torch.where(valid, local[:, :2], torch.zeros_like(local[:, :2]))
