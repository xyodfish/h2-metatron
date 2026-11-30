"""Exact H2 SuperMimic Teacher and MJLab rollout path for Metatron."""

from __future__ import annotations

from dataclasses import fields
import json
import os
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch import Tensor

from .asset_audit import resolve_asset_root, sha256
from .goal_contract import TargetPlan, sample_target_plan
from .input_builder import (
    SensorHistory,
    SimulationState,
    build_motion_inputs,
)
from .initial_pelvis import SupportOdometry
from .sensor_contract import heading_matrix
from .held_hand import STANCE, append_held_hand_clips, correct_held_wrists
from .model import MetatronStudent
from .style_contract import StylePlan, sample_style_plan
from .training_batch import TrainingBatch


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT = REPOSITORY_ROOT / "config" / "contract.json"
CONDITIONABLE_BODIES = (
    "pelvis",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
)


def corrected_teacher_goal(motion, frames, pelvis, horizon):
    goal = motion.goal(frames, horizon).reshape(len(frames), horizon, -1)
    velocity = (motion.root_p[frames] - pelvis) * 3.0
    velocity[:, 2] = 0
    velocity = velocity * (0.6 / velocity.norm(dim=-1, keepdim=True).clamp_min(0.6))
    local = (heading_matrix(motion.root_R[frames]).mT @ velocity.unsqueeze(-1)).squeeze(-1)
    times = torch.arange(1, horizon + 1, device=frames.device) * 0.02
    goal[:, :, :3] += times[None, :, None] * local[:, None]
    future_rotation = motion.root_R[motion.future_frames(frames, horizon)]
    goal[:, :, 9:12] += (future_rotation.mT @ velocity[:, None, :, None]).squeeze(-1)
    return goal.flatten(1)


class _TrackedMotionView:
    """Expose the 14-body Metatron posterior while retaining MotionLib metadata."""

    def __init__(self, motion: Any, tracked_body_count: int) -> None:
        self._motion = motion
        self.body_p = motion.body_p[:, :tracked_body_count]
        self.body_R = motion.body_R[:, :tracked_body_count]
        self.body_v = motion.body_v[:, :tracked_body_count]
        self.body_w = motion.body_w[:, :tracked_body_count]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._motion, name)


def _copy_rows(destination: Any, source: Any, indices: Tensor) -> None:
    for field in fields(destination):
        target = getattr(destination, field.name)
        value = getattr(source, field.name)
        target[indices] = value


def _require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


class H2MetatronMJLabRuntime:
    """Own the frozen Teacher, randomized H2 plant, and episode contracts."""

    def __init__(
        self,
        model: MetatronStudent,
        *,
        num_envs: int,
        device: str = "cuda:0",
        seed: int = 42,
        asset_root: Path | None = None,
        contract_path: Path = DEFAULT_CONTRACT,
        evaluation_actor: str | None = None,
        evaluation_clips: tuple[str, ...] | None = None,
        evaluation_motion: tuple[Path, Path] | None = None,
        randomized_eval: bool = False,
        initial_pelvis: bool = False,
    ) -> None:
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")

        if not device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("the real MJLab rollout requires a CUDA device")

        self.initial_pelvis = initial_pelvis
        self.model = model
        self.recovery_envs = 0
        self.evaluation_body_indices = None
        self.evaluation_motion = evaluation_motion
        self.randomized_eval = randomized_eval
        self.evaluation_masks = None
        self.evaluation_clips = evaluation_clips
        self.evaluation_actor = evaluation_actor
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.seed = int(seed)
        self.asset_root = resolve_asset_root(asset_root)
        self.contract = json.loads(contract_path.read_text(encoding="utf-8"))
        self.recipe = self.contract["metatron_recipe"]
        self._configure_external_runtime()
        modules = self._import_external_modules()
        self._build_external_runtime(modules)
        self.generator = torch.Generator(device=self.device).manual_seed(seed + 10_000)
        self.conditionable_indices = torch.tensor(
            [self.tracked_bodies.index(name) for name in CONDITIONABLE_BODIES],
            dtype=torch.long,
            device=self.device,
        )
        self.metatron_motion = _TrackedMotionView(
            self.motion, int(self.recipe["tracked_body_count"])
        )
        self._initialize_episode_buffers()
        self.base_termination = self.env.termination
        self.env.termination = self._termination

    def tracking_failure(self, positions, frames, episode_step):
        motion = self.metatron_motion
        ages = torch.arange(75, -1, -1, device=frames.device)
        start = motion.clip_start[motion.clip_id[frames]]
        history = torch.maximum(frames[:, None] - ages, start[:, None])
        weights = torch.exp(-ages[-51:] / 10) * (1 - math.exp(-0.1))
        weights[0] = math.exp(-5)
        height = (motion.root_p[history, 2].unfold(-1, 51, 1) * weights).sum(-1).amin(-1)
        delta = positions[:, :motion.body_p.shape[1]] - motion.body_p[frames]
        distance = delta.norm(dim=-1)
        upper = distance[:, self.conditionable_indices[:3]].amax(-1)
        feet = delta[:, self.conditionable_indices[3:], 2].abs().amax(-1)
        failed = torch.where(height < 0.5, (upper > 0.5) | (feet > 0.3), distance.amax(-1) > 0.25)
        return failed & (episode_step >= 5)

    def _termination(self, state, frame, episode_step):
        base, reasons = self.base_termination(state, frame, episode_step)
        positions = self.kinematics.forward(*state[:6])[0]
        failed = self.tracking_failure(positions, frame, episode_step + 1)
        return base | failed, {**reasons, "metatron_tracking_failure": failed}

    def _configure_external_runtime(self) -> None:
        os.environ["XEE_SUPERMIMIC_STANDALONE"] = "1"
        selected = os.environ.get("XEE_SUPERMIMIC_EMBODIMENT")
        if selected not in (None, "h2"):
            raise ValueError(
                "Metatron requires XEE_SUPERMIMIC_EMBODIMENT=h2; "
                f"the process selected {selected!r}"
            )

        os.environ["XEE_SUPERMIMIC_EMBODIMENT"] = "h2"
        os.environ["XEE_SUPERMIMIC_H2_TRACK_HEAD"] = "1"
        mjlab_root = self.asset_root / "rl_training" / "mjlab"
        if str(mjlab_root) not in sys.path:
            sys.path.insert(0, str(mjlab_root))

    @staticmethod
    def _import_external_modules() -> dict[str, Any]:
        from src.algorithms.supermimic import networks
        from src.algorithms.supermimic.networks import Policy
        from src.tasks.supermimic.action_contract import AsymmetricTargetContract
        from src.tasks.supermimic.env import TrackingSim
        from src.tasks.supermimic.kinematics import Kinematics
        from src.tasks.supermimic.mdp import MDP, OBS_DIM, RewardCfg
        from src.tasks.supermimic.motion import GOAL_FRAME_DIM, MotionLib
        from src.tasks.supermimic.randomization import CALIBRATION, RandomizationCfg
        from src.tasks.supermimic.robot_contract import (
            JOINT_NAMES,
            TRACKED_BODIES,
            default_joint_pos_list,
            robot_signature,
        )

        return locals()

    def _build_external_runtime(self, modules: dict[str, Any]) -> None:
        teacher_spec = self.contract["teacher"]
        checkpoint_path = (self.asset_root / teacher_spec["path"]).resolve()
        _require_equal(sha256(checkpoint_path), teacher_spec["sha256"], "Teacher hash")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        _require_equal(checkpoint.get("iteration"), teacher_spec["iteration"], "Teacher iteration")
        _require_equal(checkpoint["args"]["embodiment"], "h2", "Teacher embodiment")
        _require_equal(
            checkpoint["args"]["hist"], teacher_spec["history_frames"], "Teacher history"
        )
        _require_equal(
            checkpoint["args"]["goal_frames"],
            teacher_spec["reference_frames"],
            "Teacher goal horizon",
        )
        _require_equal(
            checkpoint["robot"], modules["robot_signature"](), "Teacher robot signature"
        )
        joint_names = tuple(modules["JOINT_NAMES"])
        _require_equal(
            tuple(checkpoint["action_contract"]["joint_names"]),
            joint_names,
            "Teacher action joint order",
        )
        self.tracked_bodies = tuple(modules["TRACKED_BODIES"])
        expected_tracked = int(self.recipe["tracked_body_count"])
        if tuple(self.tracked_bodies[:expected_tracked]) != tuple(
            checkpoint["robot"]["tracked_bodies"][:expected_tracked]
        ):
            raise ValueError("Metatron posterior body order differs from the Teacher")

        self.checkpoint = checkpoint
        self.checkpoint_path = checkpoint_path
        args = checkpoint["args"]
        kinematics = modules["Kinematics"](str(self.device))
        motion_path = (self.asset_root / self.contract["motion_data"]["path"]).resolve()
        family_path = (self.asset_root / self.contract["motion_data"]["families_path"]).resolve()
        alignment_path = (self.asset_root / self.contract["motion_data"]["alignment_path"]).resolve()
        if self.evaluation_motion:
            if not self.evaluation_clips or self.evaluation_actor is None:
                raise ValueError("alternate motion pack requires fixed evaluation clips")
            motion_path, alignment_path = self.evaluation_motion
        self.motion = modules["MotionLib"].from_packed(
            str(motion_path),
            str(family_path),
            str(alignment_path),
            kinematics,
            str(self.device),
            infer_foot_contacts=bool(args.get("infer_reference_contacts", False)),
            **({"clip_suffixes": self.evaluation_clips} if self.evaluation_clips else {}),
        )
        action_path = (self.asset_root / self.contract["action_contract"]["path"]).resolve()
        self.action_contract = modules["AsymmetricTargetContract"](
            action_path, self.device
        )
        _require_equal(
            self.action_contract.metadata(),
            {**checkpoint["action_contract"], "path": str(action_path)},
            "active/Teacher action contract",
        )
        reward = modules["RewardCfg"].from_dict(checkpoint["reward_config"])
        default_q = torch.tensor(
            modules["default_joint_pos_list"](), device=self.device
        )
        self.mdp = modules["MDP"](
            kinematics, self.motion, default_q, reward, self.action_contract
        )
        self.kinematics = kinematics
        randomization = modules["RandomizationCfg"](**checkpoint["randomization"])
        self.env = modules["TrackingSim"](
            self.num_envs,
            self.motion,
            self.mdp,
            device=str(self.device),
            gamma=float(args["gamma"]),
            randomization=randomization,
            eval_mode=self.evaluation_actor is not None,
            randomized_eval=self.randomized_eval,
            contact_labels=self.initial_pelvis,
        )
        if "sampler_state" in checkpoint and not self.evaluation_clips:
            self.env.load_sampler_state(checkpoint["sampler_state"])

        self.hand_clips = None
        if self.initial_pelvis and (not self.evaluation_clips or STANCE in self.evaluation_clips):
            angles = (-.24, -.12, .12, .24) if self.evaluation_actor is None else (-.18, .18)
            self.hand_clips = append_held_hand_clips(self.motion, kinematics, joint_names, angles)
            self.env.bin_G = torch.cat((self.env.bin_G, self.env.bin_G.new_zeros(len(self.hand_clips))))
            self.env.bin_w_avg = torch.cat((self.env.bin_w_avg, self.env.bin_w_avg.mean().expand(len(self.hand_clips))))
        self.env.set_curriculum_iteration(int(checkpoint["iteration"]))
        all_ids = torch.arange(self.num_envs, device=self.device)
        self.env.reset(all_ids)
        modules["networks"].AMP_DTYPE = (
            torch.bfloat16 if args.get("amp") == "bf16" else None
        )
        self.teacher = modules["Policy"](
            modules["OBS_DIM"],
            modules["GOAL_FRAME_DIM"] * int(args["goal_frames"]),
            hist=int(args["hist"]),
        ).to(self.device)
        self.teacher.load_state_dict(checkpoint["pi"])
        self.teacher.eval()
        self.teacher.requires_grad_(False)
        self.teacher_history_length = int(args["hist"])
        self.teacher_goal_frames = int(args["goal_frames"])
        self.calibration_index = modules["CALIBRATION"]

    def _initialize_episode_buffers(self) -> None:
        count = self.num_envs
        device = self.device
        if self.initial_pelvis:
            self.odometry = SupportOdometry(count, device)
            self.origin = torch.zeros(count, 3, device=device)
            self.plane_to_initial = torch.eye(3, device=device).repeat(count, 1, 1)
            self.previous_raw = torch.zeros(count, 31, device=device)
        self.teacher_history = torch.zeros(count, self.teacher_history_length, 105, device=device)
        self.joint_position_history = torch.zeros(count, 8, 31, device=device)
        self.joint_velocity_history = torch.zeros_like(self.joint_position_history)
        self.root_rotation_history = torch.eye(3, device=device).expand(count, 8, -1, -1).clone()
        self.gyro_history = torch.zeros(count, 8, 3, device=device)
        self.gravity_history = torch.zeros(count, 8, 3, device=device)
        self.action_history = torch.zeros_like(self.joint_position_history)
        self.global_plan = sample_target_plan(count, device, self.generator)
        self.local_plan = sample_target_plan(count, device, self.generator)
        self.style_plan = sample_style_plan(count, device, self.generator)
        self.velocity_mask = torch.zeros(count, 1, dtype=torch.bool, device=device)
        self.teacher_episode = torch.zeros(count, dtype=torch.bool, device=device)
        latent = int(self.recipe["latent_dim"])
        self.episode_noise = torch.zeros(count, latent, device=device)
        self.previous_privileged_action = torch.zeros(count, 31, device=device)
        self.previous_solution_features = torch.zeros(count, latent, device=device)
        self.previous_valid = torch.zeros(count, dtype=torch.bool, device=device)

    def enable_straight_recovery(self, count, train_clips, held_clips):
        if not 0 < count < self.num_envs:
            raise ValueError("straight recovery requires a mixed environment batch")
        self.recovery_envs = count
        starts = self.motion.clip_start[train_clips]
        excluded = torch.zeros_like(self.motion.clip_start, dtype=torch.bool)
        excluded[held_clips] = True

        def select_frames(ids):
            targeted = ids < count
            general_count = int((~targeted).sum())
            frames = torch.empty_like(ids)
            if general_count:
                general, _ = self.env.sample_frames(general_count)
                rejected = excluded[self.motion.clip_id[general]]
                while rejected.any():
                    general[rejected], _ = self.env.sample_frames(int(rejected.sum()))
                    rejected = excluded[self.motion.clip_id[general]]
                frames[~targeted] = general
            n = len(ids) - general_count
            frames[targeted] = starts[torch.randint(len(starts), (n,), device=self.device)] + torch.randint(6, (n,), device=self.device)
            if self.hand_clips is not None:
                held_hand = (ids >= count) & (ids < count + max(1, self.num_envs // 16))
                chosen = torch.randint(len(self.hand_clips), (int(held_hand.sum()),), device=self.device)
                frames[held_hand] = self.motion.clip_start[self.hand_clips[chosen]]
            return frames

        self.env.reset_frame_selector = select_frames
        self.env.reset(torch.arange(self.num_envs, device=self.device))

    def _resample_episodes(self, indices: Tensor) -> None:
        count = int(indices.numel())
        if count == 0:
            return

        _copy_rows(
            self.global_plan,
            sample_target_plan(count, self.device, self.generator),
            indices,
        )
        _copy_rows(
            self.local_plan,
            sample_target_plan(count, self.device, self.generator),
            indices,
        )
        _copy_rows(
            self.style_plan,
            sample_style_plan(count, self.device, self.generator, **(
                {"visible_frame_count_probabilities": (.50, .15, .15, .10, .07, .03)}
                if self.initial_pelvis else {})),
            indices,
        )
        self.velocity_mask[indices] = (
            torch.rand(count, 1, device=self.device, generator=self.generator) < 0.5
        )
        self.teacher_episode[indices] = (
            torch.rand(count, device=self.device, generator=self.generator)
            < float(self.recipe["expert_rollout_probability"])
        )
        self.episode_noise[indices] = torch.randn(
            count,
            int(self.recipe["latent_dim"]),
            device=self.device,
            generator=self.generator,
        )
        self.previous_privileged_action[indices] = 0
        self.previous_solution_features[indices] = 0
        self.previous_valid[indices] = False

    def _sensor_snapshot(
        self, state: tuple[Tensor, ...], noisy_observation: Tensor
    ) -> dict[str, Tensor]:
        up = torch.nn.functional.normalize(-noisy_observation[:, 65:68], dim=-1)
        roll = torch.atan2(up[:, 1], up[:, 2])
        pitch = torch.atan2(-up[:, 0], up[:, 1:].norm(dim=-1))
        cr, sr, cp, sp = roll.cos(), roll.sin(), pitch.cos(), pitch.sin()
        rotation = torch.stack((cp, sp * sr, sp * cr, torch.zeros_like(cp), cr,
                                -sr, -sp, cp * sr, cp * cr), dim=-1).reshape(-1, 3, 3)
        return {
            "joint_position": noisy_observation[:, :31] + self.mdp.default_q,
            "joint_velocity": noisy_observation[:, 31:62],
            "root_rotation": rotation,
            "gyro": noisy_observation[:, 62:65],
            "gravity": noisy_observation[:, 65:68],
            "last_action": noisy_observation[:, 68:99],
        }

    def _reset_histories(
        self,
        indices: Tensor,
        snapshot: dict[str, Tensor],
        teacher_observation: Tensor,
    ) -> None:
        if indices.numel() == 0:
            return

        self.teacher_history[indices] = teacher_observation[indices, None].expand(
            -1, self.teacher_history_length, -1
        )
        for destination, key in (
            (self.joint_position_history, "joint_position"),
            (self.joint_velocity_history, "joint_velocity"),
            (self.root_rotation_history, "root_rotation"),
            (self.gyro_history, "gyro"),
            (self.gravity_history, "gravity"),
            (self.action_history, "last_action"),
        ):
            destination[indices] = snapshot[key][indices, None].expand_as(
                destination[indices]
            )

    @staticmethod
    def _append_history(history: Tensor, value: Tensor) -> Tensor:
        return torch.cat((history[:, 1:], value[:, None]), dim=1)

    @torch.no_grad()
    def _collect_step(
        self, *, profile_timing: bool = False, capture_transition: bool = False,
        teacher_execution_mask: Tensor | None = None,
    ) -> tuple[TrainingBatch, dict[str, float], dict[str, Tensor] | None]:
        if profile_timing:
            torch.cuda.synchronize(self.device)

        teacher_started = time.perf_counter()
        state = self.env.state()
        teacher_observation = self.mdp.add_noise(self.env.observation(state))
        snapshot = self._sensor_snapshot(state, teacher_observation)
        fresh = self.env.ep_step == 0
        fresh_ids = fresh.nonzero(as_tuple=False).squeeze(-1)
        self._resample_episodes(fresh_ids)
        dense_ids = fresh_ids
        if self.evaluation_actor is not None and dense_ids.numel():
            dense = sample_target_plan(len(dense_ids), self.device, self.generator,
                                       profile_probabilities=(1, 0, 0), stream_probability=1)
            if self.evaluation_body_indices is not None:
                hidden = [i for i in range(5) if i not in self.evaluation_body_indices]
                dense.body_masks[:, :, hidden] = False
                if 0 in hidden:
                    dense.anchor_translation_masks.zero_()
                    dense.anchor_rotation_masks.zero_()
            if self.evaluation_masks is not None:
                keep = self.evaluation_masks[dense_ids]
                dense.body_masks.logical_and_(keep[:, None, :, None])
                dense.anchor_translation_masks.logical_and_(keep[:, None, :1])
                dense.anchor_rotation_masks.logical_and_(keep[:, None, :1])
            _copy_rows(self.global_plan, dense, dense_ids)
            self.local_plan.frame_masks[dense_ids] = False
            self.style_plan.frame_masks[dense_ids] = False
            self.velocity_mask[dense_ids] = False
            self.episode_noise[dense_ids] = 0
        if self.hand_clips is not None:
            hand_ids = fresh_ids[self.motion.clip_id[self.env.f[fresh_ids]] >= self.hand_clips[0]]
            if hand_ids.numel():
                self.global_plan.frame_masks[hand_ids] = True
                if self.evaluation_actor is None or self.evaluation_body_indices is None:
                    self.global_plan.body_masks[hand_ids, :, :, 0] = True
                self.global_plan.body_masks[hand_ids, :, :, 1] = False
                self.global_plan.anchor_translation_masks[hand_ids] = self.global_plan.body_masks[hand_ids, :, :1, 0]
                self.global_plan.anchor_rotation_masks[hand_ids] = False
                self.local_plan.frame_masks[hand_ids] = False
                self.style_plan.frame_masks[hand_ids] = False
                self.velocity_mask[hand_ids] = False
        observation = None
        if self.initial_pelvis:
            # The simulator registers the command frame once, as a scene editor would.
            plane = self.env.dr.rotation[fresh_ids]
            axes = heading_matrix(plane @ state[1][fresh_ids])
            self.plane_to_initial[fresh_ids] = axes.mT @ plane
            self.origin[fresh_ids] = state[0][fresh_ids]
            self.previous_raw[fresh_ids] = 0
            snapshot["last_action"] = self.previous_raw.clone()
            estimated_xyz, estimated_rot = self.odometry.update(
                self.kinematics, snapshot, self.conditionable_indices[-2:],
                self.env.contacts[..., 0].bool(), fresh,
            )
            observation = (estimated_xyz[:, self.conditionable_indices],
                           estimated_rot[:, self.conditionable_indices], self.origin, self.plane_to_initial)
        self._reset_histories(fresh_ids, snapshot, teacher_observation)
        active = ~fresh
        self.teacher_history[active] = self._append_history(
            self.teacher_history[active], teacher_observation[active]
        )
        if self.initial_pelvis:
            teacher_goal = corrected_teacher_goal(self.motion, self.env.f, state[0], self.teacher_goal_frames)
        else:
            teacher_goal = self.motion.goal(self.env.f, self.teacher_goal_frames)
        teacher_raw_action = self.teacher(self.teacher_history, teacher_goal)
        hand_prompt = None
        if self.hand_clips is not None:
            hand_prompt = self.motion.clip_id[self.env.f] >= self.hand_clips[0]
            indices = hand_prompt.nonzero().flatten()
            if indices.numel():
                teacher_raw_action = correct_held_wrists(self, state, teacher_raw_action, indices)
        if profile_timing:
            torch.cuda.synchronize(self.device)

        teacher_seconds = time.perf_counter() - teacher_started
        student_started = time.perf_counter()

        body_position, body_rotation, body_velocity, body_angular_velocity = (
            self.kinematics.forward(*state[:6])
        )
        simulation = SimulationState(
            body_position=body_position[:, : int(self.recipe["tracked_body_count"])],
            body_rotation=body_rotation[:, : int(self.recipe["tracked_body_count"])],
            body_linear_velocity=body_velocity[:, : int(self.recipe["tracked_body_count"])],
            body_angular_velocity=body_angular_velocity[
                :, : int(self.recipe["tracked_body_count"])
            ],
            joint_position=snapshot["joint_position"],
            joint_velocity=snapshot["joint_velocity"],
            root_rotation=snapshot["root_rotation"],
            root_local_angular_velocity=snapshot["gyro"],
            last_action=snapshot["last_action"],
            ground_height=torch.zeros(self.num_envs, device=self.device),
            projected_gravity=snapshot["gravity"],
        )
        history = SensorHistory(
            joint_position=self.joint_position_history,
            joint_velocity=self.joint_velocity_history,
            root_rotation=self.root_rotation_history,
            root_local_angular_velocity=self.gyro_history,
            incoming_action=self.action_history,
            projected_gravity=self.gravity_history,
        )
        inputs = build_motion_inputs(
            self.metatron_motion,
            self.kinematics,
            self.env.f,
            simulation,
            history,
            self.conditionable_indices,
            self.global_plan,
            self.local_plan,
            self.style_plan,
            self.velocity_mask,
            episode_step=self.env.ep_step,
            initial_pelvis_observation=observation,
            current_command_mask=hand_prompt,
        )
        if self.evaluation_actor is None:
            self.model.update_normalizers(inputs.prior, inputs.posterior)
        outputs = self.model(inputs.prior, self.episode_noise, inputs.posterior)
        if outputs.privileged_action is None or outputs.privileged_solution_features is None:
            raise RuntimeError("posterior rollout did not produce privileged outputs")

        if profile_timing:
            torch.cuda.synchronize(self.device)

        student_seconds = time.perf_counter() - student_started

        batch = TrainingBatch(
            prior=inputs.prior,
            posterior=inputs.posterior,
            episode_noise=self.episode_noise.clone(),
            expert_raw_action=teacher_raw_action.clone(),
            previous_privileged_action=self.previous_privileged_action.clone(),
            previous_solution_features=self.previous_solution_features.clone(),
            previous_valid=self.previous_valid.clone() & ~fresh,
        )
        self.previous_privileged_action.copy_(outputs.privileged_action)
        self.previous_solution_features.copy_(outputs.privileged_solution_features)
        self.previous_valid.fill_(True)
        for name, value in snapshot.items():
            if name == "last_action":
                self.action_history = self._append_history(self.action_history, value)
            elif name == "gyro":
                self.gyro_history = self._append_history(self.gyro_history, value)
            elif name == "gravity":
                self.gravity_history = self._append_history(self.gravity_history, value)
            elif name == "root_rotation":
                self.root_rotation_history = self._append_history(
                    self.root_rotation_history, value
                )
            elif name == "joint_position":
                self.joint_position_history = self._append_history(
                    self.joint_position_history, value
                )
            elif name == "joint_velocity":
                self.joint_velocity_history = self._append_history(
                    self.joint_velocity_history, value
                )

        execution_raw = torch.where(
            self.teacher_episode[:, None],
            teacher_raw_action,
            outputs.privileged_action,
        )
        execution_action = self.mdp.policy_action(execution_raw)
        if self.evaluation_actor is not None:
            raw = {"teacher": teacher_raw_action, "posterior": outputs.privileged_action,
                   "prior": outputs.action}[self.evaluation_actor]
            if teacher_execution_mask is not None:
                raw = torch.where(teacher_execution_mask[:, None], teacher_raw_action, raw)
            execution_raw = raw
            execution_action = self.mdp.policy_action(raw)
        if self.initial_pelvis:
            self.previous_raw = execution_raw.detach().clone()
        calibration = self.env.xi[:, self.calibration_index]
        _, expected_qdes = self.action_contract.target_with_clamp(
            execution_action, calibration
        )
        if profile_timing:
            torch.cuda.synchronize(self.device)

        simulation_started = time.perf_counter()
        transition = self.env.step(execution_action)
        if profile_timing:
            torch.cuda.synchronize(self.device)

        simulation_seconds = time.perf_counter() - simulation_started
        qdes_error = (transition["qdes"] - expected_qdes).abs().max()
        reference_position = self.motion.body_p[transition["f"]]
        tracked_position_error = torch.linalg.vector_norm(
            body_position[:, self.conditionable_indices]
            - reference_position[:, self.conditionable_indices],
            dim=-1,
        )
        if not torch.isfinite(teacher_raw_action).all():
            raise FloatingPointError("Teacher produced a non-finite raw action")

        if not torch.isfinite(outputs.privileged_action).all():
            raise FloatingPointError("Student produced a non-finite raw action")

        if qdes_error.item() > 1.0e-6:
            raise RuntimeError(
                f"raw action to q_des parity failed: max error {qdes_error.item()}"
            )

        metrics = {
            "reward_mean": float(transition["r"].mean()),
            "termination_count": float(transition["term"].sum()),
            "done_count": float(transition["done"].sum()),
            "teacher_execution_fraction": float(self.teacher_episode.float().mean()),
            "qdes_parity_max_abs": float(qdes_error),
            "teacher_raw_abs_max": float(teacher_raw_action.abs().max()),
            "student_raw_abs_max": float(outputs.privileged_action.abs().max()),
            "mean_5point_error_cm": float(tracked_position_error.mean() * 100.0),
            "pelvis_error_cm": float(tracked_position_error[:, 0].mean() * 100.0),
            "left_hand_error_cm": float(tracked_position_error[:, 1].mean() * 100.0),
            "right_hand_error_cm": float(tracked_position_error[:, 2].mean() * 100.0),
            "left_foot_error_cm": float(tracked_position_error[:, 3].mean() * 100.0),
            "right_foot_error_cm": float(tracked_position_error[:, 4].mean() * 100.0),
            "nonfoot_ground_termination_count": float(
                transition["terms"]["nonfoot_ground_termination"].sum()
            ),
            "action_delta_rms": float(
                (execution_action - transition["a_prev"]).square().mean().sqrt()
            ),
            "prior_posterior_action_rms": float(
                (outputs.action - outputs.privileged_action).square().mean().sqrt()
            ),
            "teacher_seconds": teacher_seconds if profile_timing else 0.0,
            "student_input_and_forward_seconds": (
                student_seconds if profile_timing else 0.0
            ),
            "simulation_seconds": simulation_seconds if profile_timing else 0.0,
        }
        if observation is not None:
            metrics["held_hand_samples"] = int(hand_prompt.sum()) if hand_prompt is not None else 0
            actual = body_position[:, self.conditionable_indices]
            ref = reference_position[:, self.conditionable_indices]
            def to_initial(points):
                return (self.plane_to_initial[:, None] @ (points - self.origin[:, None]).unsqueeze(-1)).squeeze(-1)
            metrics["five_point_estimation_error_cm"] = float((observation[0] - to_initial(actual)).norm(dim=-1).mean() * 100)
            metrics["estimated_five_point_tracking_error_cm"] = float((observation[0] - to_initial(ref)).norm(dim=-1).mean() * 100)
        if self.recovery_envs:
            n = self.recovery_envs
            deviation = (body_position[:n, :14] - self.motion.body_p[transition["f"][:n], :14]).norm(dim=-1).amax(-1)
            metrics["straight_deviations"] = (~fresh[:n] & ~self.teacher_episode[:n] & (deviation >= .08) & (deviation < .25)).tolist()
        captured = None
        if capture_transition:
            captured = {
                key: transition[key].clone()
                for key in (
                    "s",
                    "s1",
                    "a",
                    "a_prev",
                    "f",
                    "xi",
                    "term",
                    "done",
                    "qdes",
                )
            }
            captured["teacher_history"] = self.teacher_history.clone()
            captured["tracking_failure"] = transition["terms"]["metatron_tracking_failure"].clone()
            captured["plant_failure"] = transition["terms"]["track_lost_termination"].clone()
            captured["nonfoot_ground"] = transition["terms"]["nonfoot_ground_termination"].clone()
            captured["teacher_goal"] = teacher_goal.clone()
            captured["teacher_raw_action"] = teacher_raw_action.clone()

        return batch, metrics, captured

    def training_state(self) -> dict[str, Any]:
        """State that remains meaningful when resuming at an update boundary."""
        return {
            "metatron_generator_state": self.generator.get_state(),
            "sampler_state": self.env.sampler_state(),
            "rollout_boundary": True,
            "physical_world_serialized": False,
        }

    def load_training_state(self, state: dict[str, Any]) -> None:
        if state.get("rollout_boundary") is not True:
            raise ValueError("P5 checkpoints must be saved at a rollout boundary")

        if state.get("physical_world_serialized") is not False:
            raise ValueError("unexpected physical-world checkpoint semantics")

        self.generator.set_state(state["metatron_generator_state"])
        self.env.load_sampler_state(state["sampler_state"])

    def collect_step(
        self, *, profile_timing: bool = False
    ) -> tuple[TrainingBatch, dict[str, float]]:
        batch, metrics, _ = self._collect_step(profile_timing=profile_timing)
        return batch, metrics

    def collect_step_with_transition(
        self, *, profile_timing: bool = False, teacher_execution_mask: Tensor | None = None
    ) -> tuple[TrainingBatch, dict[str, float], dict[str, Tensor]]:
        """Collect one step and expose the exact physical transition for WM gates."""
        batch, metrics, transition = self._collect_step(
            profile_timing=profile_timing,
            capture_transition=True,
            teacher_execution_mask=teacher_execution_mask,
        )
        if transition is None:
            raise RuntimeError("physical transition capture unexpectedly missing")

        return batch, metrics, transition

    @torch.no_grad()
    def verify_teacher_replay_alignment(self, clip: int = 0) -> dict[str, float]:
        """Compare this loader/action path with the repository replay entry point."""
        from src.tasks.supermimic.replay import PolicyReplay

        replay = PolicyReplay(
            {**self.checkpoint, "action_contract": self.action_contract.metadata()},
            motion_files=[str(self.asset_root / self.contract["motion_data"]["path"])],
            device=str(self.device),
            randomized=False,
            seed=self.seed,
        )
        replay.reset(clip)
        observation = replay.env.observation()
        history = observation[:, None].expand(
            -1, replay.hist_len, -1
        ).clone()
        goal = replay.motion.goal(replay.env.f, replay.goal_frames)
        active_raw = self.teacher(history, goal)
        replay_raw = replay.pi(history, goal)
        active_action = self.mdp.policy_action(active_raw)
        replay_action = replay.mdp.policy_action(replay_raw)
        raw_max_abs = float((active_raw - replay_raw).abs().max())
        action_max_abs = float((active_action - replay_action).abs().max())
        replay.pose_at(1)
        if raw_max_abs != 0.0 or action_max_abs != 0.0 or replay.failed:
            raise RuntimeError(
                "Teacher replay alignment failed: "
                f"raw={raw_max_abs}, action={action_max_abs}, failed={replay.failed}"
            )

        return {
            "raw_action_max_abs": raw_max_abs,
            "processed_action_max_abs": action_max_abs,
            "replay_failed_after_one_step": float(replay.failed),
        }
