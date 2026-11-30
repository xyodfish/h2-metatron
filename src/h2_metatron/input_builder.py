"""One H2 MotionLib boundary for deployable prior and privileged posterior inputs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

import torch
from torch import Tensor

from .goal_contract import (
    TargetPlan,
    build_global_goal_features,
    build_local_goal_features,
    build_velocity_command,
    rebase_target_frames,
)
from .privileged_contract import (
    PrivilegedPosteriorInputs,
    build_privileged_posterior_inputs,
)
from .sensor_contract import (
    CurrentSensorInputs,
    H2Kinematics,
    build_current_sensor_inputs,
    build_history_tokens,
)
from .style_contract import (
    StyleFeatures,
    StylePlan,
    build_style_features,
    style_frames,
)


PRIVILEGED_FUTURE_OFFSETS = (1, 2, 5, 7, 12, 18, 25)
VELOCITY_HORIZON_FRAMES = 25


class H2MotionLib(Protocol):
    body_p: Tensor
    body_R: Tensor
    body_v: Tensor
    body_w: Tensor
    root_p: Tensor
    root_R: Tensor
    clip_id: Tensor
    clip_end: Tensor


@dataclass(frozen=True)
class SimulationState:
    body_position: Tensor
    body_rotation: Tensor
    body_linear_velocity: Tensor
    body_angular_velocity: Tensor
    joint_position: Tensor
    joint_velocity: Tensor
    root_rotation: Tensor
    root_local_angular_velocity: Tensor
    last_action: Tensor
    ground_height: Tensor
    projected_gravity: Tensor | None = None


@dataclass(frozen=True)
class SensorHistory:
    joint_position: Tensor
    joint_velocity: Tensor
    root_rotation: Tensor
    root_local_angular_velocity: Tensor
    incoming_action: Tensor
    projected_gravity: Tensor | None = None


@dataclass(frozen=True)
class PriorInputs:
    current: CurrentSensorInputs
    history: Tensor
    global_target_poses: Tensor
    global_target_masks: Tensor
    global_target_times: Tensor
    global_target_frame_masks: Tensor
    local_target_poses: Tensor
    local_target_masks: Tensor
    local_target_times: Tensor
    local_target_frame_masks: Tensor
    style: StyleFeatures
    velocity_command: Tensor
    velocity_command_mask: Tensor


@dataclass(frozen=True)
class MetatronInputs:
    prior: PriorInputs
    posterior: PrivilegedPosteriorInputs


def _clip_end_frames(motion: H2MotionLib, frames: Tensor) -> Tensor:
    if frames.ndim != 1:
        raise ValueError("frames must be a vector")

    return motion.clip_end[motion.clip_id[frames]]


def _gather_future(
    values: Tensor,
    current_frames: Tensor,
    clip_end_frames: Tensor,
    offsets: tuple[int, ...],
) -> Tensor:
    offset_tensor = current_frames.new_tensor(offsets)
    frames = torch.minimum(
        current_frames[:, None] + offset_tensor[None], clip_end_frames[:, None]
    )
    return values[frames]


def _effective_target_plan(plan: TargetPlan, valid_frames: Tensor) -> TargetPlan:
    body_masks = plan.body_masks & valid_frames[..., None, None]
    return replace(
        plan,
        body_masks=body_masks,
        frame_masks=valid_frames,
        anchor_translation_masks=(
            plan.anchor_translation_masks & valid_frames[..., None]
        ),
        anchor_rotation_masks=plan.anchor_rotation_masks & valid_frames[..., None],
    )


def _effective_style_plan(plan: StylePlan, valid_frames: Tensor) -> StylePlan:
    return replace(
        plan,
        frame_masks=valid_frames,
        condition_masks=plan.condition_masks & valid_frames[..., None],
    )


def build_motion_inputs(
    motion: H2MotionLib,
    kinematics: H2Kinematics,
    frames: Tensor,
    simulation: SimulationState,
    history: SensorHistory,
    conditionable_tracked_indices: Tensor,
    global_plan: TargetPlan,
    local_plan: TargetPlan,
    style_plan: StylePlan,
    velocity_command_mask: Tensor,
    *,
    dt: float = 0.02,
    episode_step: Tensor | None = None,
    current_command_mask: Tensor | None = None,
    initial_pelvis_observation: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
) -> MetatronInputs:
    """Build all train-time inputs while keeping prior and posterior fields separate."""
    batch = frames.shape[0]
    if velocity_command_mask.shape != (batch, 1):
        raise ValueError("velocity_command_mask must have shape [batch, 1]")

    clip_end = _clip_end_frames(motion, frames)
    global_timed = rebase_target_frames(frames, clip_end, global_plan, dt, episode_step)
    local_timed = rebase_target_frames(frames, clip_end, local_plan, dt, episode_step)
    effective_global = _effective_target_plan(global_plan, global_timed.frame_masks)
    effective_local = _effective_target_plan(local_plan, local_timed.frame_masks)

    command_frames = global_timed.frames
    if current_command_mask is not None:
        command_frames = torch.where(current_command_mask[:, None], frames[:, None], command_frames)
    global_position = motion.body_p[command_frames]
    global_rotation = motion.body_R[command_frames]
    local_position = motion.body_p[local_timed.frames]
    local_rotation = motion.body_R[local_timed.frames]
    if initial_pelvis_observation is None:
        global_features, global_masks = build_global_goal_features(
            simulation.body_position,
            simulation.body_rotation,
            global_position,
            global_rotation,
            conditionable_tracked_indices,
            effective_global,
        )
    else:
        from .initial_pelvis import encode_initial_pelvis_goals
        estimated_xyz, estimated_rot, origin, plane_to_initial = initial_pelvis_observation
        target_xyz = global_position[:, :, conditionable_tracked_indices] - origin[:, None, None]
        target_xyz = (plane_to_initial[:, None, None] @ target_xyz.unsqueeze(-1)).squeeze(-1)
        target_rot = plane_to_initial[:, None, None] @ global_rotation[:, :, conditionable_tracked_indices]
        global_features, global_masks = encode_initial_pelvis_goals(
            estimated_xyz, estimated_rot, target_xyz, target_rot, effective_global
        )
    local_features, local_masks = build_local_goal_features(
        local_position,
        local_rotation,
        conditionable_tracked_indices,
        effective_local,
    )

    sampled_style_frames, style_valid = style_frames(
        frames, clip_end, style_plan, dt=dt
    )
    effective_style = _effective_style_plan(style_plan, style_valid)
    style = build_style_features(
        motion.body_p[sampled_style_frames],
        motion.body_R[sampled_style_frames],
        motion.body_v[sampled_style_frames],
        motion.body_w[sampled_style_frames],
        conditionable_tracked_indices,
        effective_style,
    )

    velocity_frames = torch.minimum(
        frames + VELOCITY_HORIZON_FRAMES, clip_end
    )
    duration = (velocity_frames - frames).to(motion.root_p.dtype) * dt
    velocity_command = build_velocity_command(
        (simulation.body_rotation[:, 0] if initial_pelvis_observation is None else
         plane_to_initial.mT @ estimated_rot[:, 0]),
        motion.root_p[frames],
        motion.root_p[velocity_frames],
        duration,
        velocity_command_mask,
    )

    current = build_current_sensor_inputs(
        kinematics,
        simulation.joint_position,
        simulation.joint_velocity,
        simulation.root_rotation,
        simulation.root_local_angular_velocity,
        simulation.last_action,
        conditionable_tracked_indices,
        simulation.projected_gravity,
    )
    history_tokens = build_history_tokens(
        kinematics,
        history.joint_position,
        history.joint_velocity,
        history.root_rotation,
        history.root_local_angular_velocity,
        history.incoming_action,
        conditionable_tracked_indices,
        dt,
        projected_gravity_history=history.projected_gravity,
    )

    posterior = build_privileged_posterior_inputs(
        simulation.body_position,
        simulation.body_rotation,
        simulation.body_linear_velocity,
        simulation.body_angular_velocity,
        simulation.ground_height,
        _gather_future(
            motion.body_p, frames, clip_end, PRIVILEGED_FUTURE_OFFSETS
        ),
        _gather_future(
            motion.body_R, frames, clip_end, PRIVILEGED_FUTURE_OFFSETS
        ),
        _gather_future(
            motion.body_v, frames, clip_end, PRIVILEGED_FUTURE_OFFSETS
        ),
        _gather_future(
            motion.body_w, frames, clip_end, PRIVILEGED_FUTURE_OFFSETS
        ),
    )
    return MetatronInputs(
        prior=PriorInputs(
            current=current,
            history=history_tokens,
            global_target_poses=global_features,
            global_target_masks=global_masks,
            global_target_times=global_timed.time_offsets,
            global_target_frame_masks=global_timed.frame_masks,
            local_target_poses=local_features,
            local_target_masks=local_masks,
            local_target_times=local_timed.time_offsets,
            local_target_frame_masks=local_timed.frame_masks,
            style=style,
            velocity_command=velocity_command,
            velocity_command_mask=velocity_command_mask,
        ),
        posterior=posterior,
    )
