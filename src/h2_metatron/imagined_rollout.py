"""Short Metatron imagined rollouts anchored to the current real MJLab state."""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import torch
from torch import Tensor

from .input_builder import SensorHistory, SimulationState, build_motion_inputs
from .training_batch import TrainingBatch, index_batch
from .world_model import H2WorldModel


def _rows(value: Any, indices: Tensor) -> Any:
    return type(value)(
        **{
            field.name: getattr(value, field.name)[indices].clone()
            for field in fields(value)
        }
    )


def _append(history: Tensor, value: Tensor) -> Tensor:
    return torch.cat((history[:, 1:], value[:, None]), dim=1)


class MetatronImaginedRollout:
    """Build supervised batches on WM states without mutating the real timeline."""

    def __init__(self, runtime: Any, world_model: H2WorldModel, max_steps: int = 4) -> None:
        if not 1 <= max_steps <= 4:
            raise ValueError("qualified Metatron imagination is limited to 1-4 steps")

        self.runtime = runtime
        self.world_model = world_model
        self.max_steps = max_steps

    @torch.no_grad()
    def collect(self) -> tuple[list[TrainingBatch], dict[str, float]]:
        runtime = self.runtime
        env = runtime.env
        clip_end = runtime.motion.clip_end[runtime.motion.clip_id[env.f]]
        active = (
            (env.ep_step > 0)
            & (env.f + self.max_steps < clip_end)
            & (env.ep_step + self.max_steps < env.max_episode_steps)
        )
        active[:runtime.recovery_envs] = False
        indices = active.nonzero(as_tuple=False).squeeze(-1)
        if indices.numel() == 0:
            return [], {"active_envs": 0.0, "imagined_steps": 0.0}

        all_indices = torch.arange(runtime.num_envs, device=runtime.device)
        state = tuple(value.clone() for value in env.state())
        frames = env.f.clone()
        frame_limit = runtime.motion.clip_end[runtime.motion.clip_id[frames]]
        xi = env.xi.clone()
        previous_action = env.a_prev.clone()
        teacher_history = runtime.teacher_history.clone()
        joint_position_history = runtime.joint_position_history.clone()
        joint_velocity_history = runtime.joint_velocity_history.clone()
        root_rotation_history = runtime.root_rotation_history.clone()
        gyro_history = runtime.gyro_history.clone()
        gravity_history = runtime.gravity_history.clone()
        action_history = runtime.action_history.clone()
        global_plan = _rows(runtime.global_plan, all_indices)
        local_plan = _rows(runtime.local_plan, all_indices)
        style_plan = _rows(runtime.style_plan, all_indices)
        velocity_mask = runtime.velocity_mask.clone()
        episode_noise = runtime.episode_noise.clone()
        teacher_episode = runtime.teacher_episode.clone()
        previous_privileged_action = runtime.previous_privileged_action.clone()
        previous_solution_features = runtime.previous_solution_features.clone()
        previous_valid = runtime.previous_valid.clone()
        imu_mount_rotation = env.dr.imu_mount_rotation

        batches: list[TrainingBatch] = []
        qdes_max = 0.0
        from src.tasks.supermimic.randomization import advance_context, sample_feedback_delay

        for offset in range(self.max_steps):
            if offset == 0:
                observation = env.observation(state)
            elif env.dr.cfg.enabled and env.dr.cfg.feedback_delay_s_range[1] > 0:
                delay = sample_feedback_delay(env.feedback_delay_s, env.dr.cfg)
                observation = runtime.mdp.feedback_obs(previous_state, state, delay, previous_action, xi, frames, imu_mount_rotation)
            else:
                observation = runtime.mdp.obs(state, previous_action, xi, frames, imu_mount_rotation)
            teacher_observation = runtime.mdp.add_noise(observation)
            snapshot = runtime._sensor_snapshot(state, teacher_observation)
            teacher_history = _append(teacher_history, teacher_observation)
            teacher_goal = runtime.motion.goal(frames, runtime.teacher_goal_frames)
            teacher_raw_action = runtime.teacher(teacher_history, teacher_goal)
            body_position, body_rotation, body_velocity, body_angular_velocity = (
                runtime.kinematics.forward(*state[:6])
            )
            tracked = int(runtime.recipe["tracked_body_count"])
            if offset:
                failed = runtime.tracking_failure(body_position, frames, env.ep_step + offset)
                indices = indices[~failed[indices]]
                if indices.numel() == 0:
                    break
            simulation = SimulationState(
                body_position=body_position[:, :tracked],
                body_rotation=body_rotation[:, :tracked],
                body_linear_velocity=body_velocity[:, :tracked],
                body_angular_velocity=body_angular_velocity[:, :tracked],
                joint_position=snapshot["joint_position"],
                joint_velocity=snapshot["joint_velocity"],
                root_rotation=snapshot["root_rotation"],
                root_local_angular_velocity=snapshot["gyro"],
                last_action=snapshot["last_action"],
                ground_height=torch.zeros(runtime.num_envs, device=runtime.device),
                projected_gravity=snapshot["gravity"],
            )
            history = SensorHistory(
                joint_position=joint_position_history,
                joint_velocity=joint_velocity_history,
                root_rotation=root_rotation_history,
                root_local_angular_velocity=gyro_history,
                incoming_action=action_history,
                projected_gravity=gravity_history,
            )
            inputs = build_motion_inputs(
                runtime.metatron_motion,
                runtime.kinematics,
                frames,
                simulation,
                history,
                runtime.conditionable_indices,
                global_plan,
                local_plan,
                style_plan,
                velocity_mask,
                episode_step=env.ep_step + offset,
            )
            outputs = runtime.model(inputs.prior, episode_noise, inputs.posterior)
            if (
                outputs.privileged_action is None
                or outputs.privileged_solution_features is None
            ):
                raise RuntimeError("imagined posterior did not produce privileged outputs")

            full_batch = TrainingBatch(
                prior=inputs.prior,
                posterior=inputs.posterior,
                episode_noise=episode_noise.clone(),
                expert_raw_action=teacher_raw_action.clone(),
                previous_privileged_action=previous_privileged_action.clone(),
                previous_solution_features=previous_solution_features.clone(),
                previous_valid=previous_valid.clone(),
            )
            selected_batch = index_batch(full_batch, indices)
            batches.append(selected_batch)
            previous_privileged_action = outputs.privileged_action
            previous_solution_features = outputs.privileged_solution_features
            previous_valid = torch.ones_like(previous_valid)
            joint_position_history = _append(
                joint_position_history, snapshot["joint_position"]
            )
            joint_velocity_history = _append(
                joint_velocity_history, snapshot["joint_velocity"]
            )
            root_rotation_history = _append(
                root_rotation_history, snapshot["root_rotation"]
            )
            gyro_history = _append(gyro_history, snapshot["gyro"])
            gravity_history = _append(gravity_history, snapshot["gravity"])
            action_history = _append(action_history, snapshot["last_action"])
            execution_raw = torch.where(
                teacher_episode[:, None],
                teacher_raw_action,
                outputs.privileged_action,
            )
            execution_action = runtime.mdp.policy_action(execution_raw)
            _, q_des = runtime.action_contract.target_with_clamp(
                execution_action,
                xi[:, runtime.calibration_index],
            )
            qdes_max = max(qdes_max, float(q_des.abs().max()))
            previous_state = state
            state = self.world_model.step(state, q_des, xi)
            xi = advance_context(xi, env.dr.cfg, execution_action)
            frames = torch.minimum(frames + 1, frame_limit)
            previous_action = execution_action

        return batches, {
            "active_envs": float(indices.numel()),
            "imagined_steps": float(len(batches)),
            "qdes_abs_max": qdes_max,
        }
