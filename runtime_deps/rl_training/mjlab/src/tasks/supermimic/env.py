"""X1 tracking on mjlab/MuJoCo-Warp, 200 Hz physics and 50 Hz control."""
from dataclasses import replace
import os
import mujoco
import torch
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import Simulation, SimulationCfg, MujocoCfg
from .mdp import (MAX_STEP_REWARD, MDP, flatten_state, reference_stance_anchor_drift,
                  unflatten_state, STATE_DIM, XI_DIM)
from .motion import CONTROL_DT, MotionLib
from .robot_contract import (BACKLASH_GROUND_V3, BACKLASH_JOINT_NAMES, JOINT_NAMES, NUM_J,
                             EPA_HORIZON_CAPACITY, TORQUE_SPEED_LIMITER, action_scale,
                             robot_cfg)
from .rotations import mat_to_quat, quat_to_mat, so3_exp
from .randomization import RandomizationCfg, DomainRandomizer, transform_state, CALIBRATION, sample_feedback_delay, ALIGNED_DR, COMMAND_DELAY, PREVIOUS_COMMAND
from .drive import TorqueSpeedLimiter
from .standing import normalize_reset_config, validate_standing_motion, action_for_current_q

COMPACT_DISCO = os.environ.get('XEE_SUPERMIMIC_COMPACT_DISCO') == '1'
RUNTIME_X1 = os.environ.get('XEE_SUPERMIMIC_RUNTIME_X1', '0') == '1'


def add_ground(spec):
    if RUNTIME_X1:
        spec.worldbody.add_geom(name='ground', type=mujoco.mjtGeom.mjGEOM_PLANE,
                               size=[0., 0., .05], group=0)
        return

    spec.worldbody.add_geom(name='ground', type=mujoco.mjtGeom.mjGEOM_PLANE,
                           size=[0., 0., 0.1], contype=1, conaffinity=7,
                           friction=[1., 0.005, 0.0001], condim=3)
    if BACKLASH_GROUND_V3:
        from .backlash_ground import add_explicit_ground_pairs

        add_explicit_ground_pairs(spec)


class TrackingSim:
    def __init__(self, num_envs, motion: MotionLib, mdp: MDP, device='cuda:0', gamma=0.99,
                 eval_mode=False, max_episode_steps=500, reset_noise=True, randomization=None, randomized_eval=False, reset_config=None,
                 contact_labels=False, real_instanttrack_reward=False):
        self.device = device
        self.N, self.motion, self.mdp, self.gamma = num_envs, motion, mdp, gamma
        self.eval_mode = eval_mode
        self.real_instanttrack_reward = bool(real_instanttrack_reward)
        self.reward_override = None
        self.target_override = None
        self.h2_termination_cfg = None
        self.reference_target = None
        self.reference_max_delta = None
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self.reset_noise = reset_noise and not eval_mode
        self.reset_config = normalize_reset_config(reset_config)
        if self.reset_config is not None:
            validate_standing_motion(motion)
        self.scene = Scene(SceneCfg(num_envs=num_envs, env_spacing=0.,
                           entities={'robot': robot_cfg()}, spec_fn=add_ground), device=device)
        # MJWarp 3.8.1 allocates the EPA edge workspace from this module constant.
        # Expand before graph capture: overflow aborts penetration computation.
        # This changes allocation only, not geometry, collision pairs or tolerances.
        from mujoco_warp._src import collision_convex
        collision_convex.MJ_MAX_EPAHORIZON = max(collision_convex.MJ_MAX_EPAHORIZON, EPA_HORIZON_CAPACITY)
        self.sim = Simulation(num_envs, SimulationCfg(
                              njmax=1024 if RUNTIME_X1 else 768 if BACKLASH_GROUND_V3 else 500, nconmax=128,
                              mujoco=MujocoCfg(timestep=0.005, integrator='implicitfast')),
                              self.scene.compile(), device)
        self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
        self.robot = self.scene['robot']
        self.policy_joint_ids = torch.tensor(
            [self.robot.joint_names.index(name) for name in JOINT_NAMES],
            dtype=torch.long,
            device=device,
        )
        physical_names = set(self.robot.joint_names)
        gap_names = tuple(n+'__backlash_gap' for n in JOINT_NAMES) if RUNTIME_X1 else BACKLASH_JOINT_NAMES
        expected_names = set(JOINT_NAMES) | (set(gap_names) if BACKLASH_GROUND_V3 or RUNTIME_X1 else set())
        if physical_names != expected_names:
            raise ValueError('mjlab physical joint names differ from the robot contract')
        self.gap_joint_ids = torch.tensor(
            [self.robot.joint_names.index(name) for name in gap_names],
            dtype=torch.long,
            device=device,
        ) if BACKLASH_GROUND_V3 or RUNTIME_X1 else None
        self.runtime = None
        if RUNTIME_X1:
            from .runtime_x1_physics import RuntimePhysics
            self.runtime = RuntimePhysics(self.sim)
        self.default_q = self.robot.data.default_joint_pos[0, self.policy_joint_ids].clone()
        self.alpha = torch.tensor([action_scale(n) for n in JOINT_NAMES], device=device)
        cfg = randomization or RandomizationCfg()
        if eval_mode and not randomized_eval:
            cfg = replace(cfg, enabled=False)
        self.dr = DomainRandomizer(self.sim, self.robot, cfg)
        if self.runtime is not None:
            from .robot_contract import pd_gains
            from .randomization import KP, KD
            self.runtime.install_control(JOINT_NAMES, [pd_gains(n) for n in JOINT_NAMES],
                                         self.dr.xi[:, KP], self.dr.xi[:, KD])
        self.backlash_ground = None
        if BACKLASH_GROUND_V3:
            from .backlash_ground import BacklashGroundCfg, BacklashGroundRandomizer

            self.backlash_ground = BacklashGroundRandomizer(
                self.sim, self.robot, self.dr, BacklashGroundCfg(enabled=not eval_mode or randomized_eval)
            )
        if self.mdp.action_contract is not None or self.dr.base_cfg.v3_contract:
            self.dr.set_v2_curriculum(0, force=True)
        self.drive = (
            TorqueSpeedLimiter(self.sim, self.robot, self.dr.effort_scale)
            if TORQUE_SPEED_LIMITER else None
        )
        self.xi = self.dr.xi
        self.f = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.ep_step = torch.zeros_like(self.f)
        self.a_prev = torch.zeros(num_envs, NUM_J, device=device)
        self.start_bin = torch.zeros_like(self.f)
        self.ep_disc_ret = torch.zeros(num_envs, device=device)
        self.ep_ret = torch.zeros_like(self.ep_disc_ret)
        instanttrack_max = 2. * mdp.cfg.w_instanttrack_contact if self.real_instanttrack_reward else 0.
        self.max_step_reward = (
            MAX_STEP_REWARD + (mdp.cfg.w_reference_contact_phase + instanttrack_max) * CONTROL_DT
        )
        self.G_max = self.max_step_reward / (1 - gamma)
        self.bin_G = torch.zeros(motion.num_bins, device=device)
        self.bin_w_avg = torch.full((motion.num_bins,), 1 / motion.num_bins, device=device)
        family_count = len(motion.group_names) if motion.bin_group is not None else 0
        self.family_sample_count = torch.zeros(family_count, dtype=torch.long, device=device)
        self.family_episode_count = torch.zeros(family_count, dtype=torch.long, device=device)
        self.family_return_sum = torch.zeros(family_count, device=device)
        self.curriculum_iteration = 0
        self.tracking_entry = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.tracking_entry_q_error_rms = torch.zeros(num_envs, device=device)
        if self.mdp.action_contract is not None or self.dr.base_cfg.v3_contract:
            self.mdp.obs_noise_scale = .25
        self.done_eval = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.failed_eval = torch.zeros_like(self.done_eval)
        self.feedback_previous_state = torch.zeros(num_envs, STATE_DIM, device=device)
        self.feedback_delay_s = torch.zeros(num_envs, device=device)
        self.contact_reader = None
        if contact_labels or mdp.cfg.foot_slip_mode == 'actual_contact':
            from .actual_contacts import ActualFootContacts
            self.contact_reader = ActualFootContacts(self.sim,self.dr.ground_id,self.dr.rotation)
            self.contacts = torch.zeros(num_envs,2,6,device=device)
            self.contact_valid = torch.zeros(num_envs,1,device=device)
        anchor_mode = mdp.cfg.stance_anchor_mode
        if anchor_mode == 'match_slip':
            anchor_mode = (
                'actual_contact'
                if mdp.cfg.foot_slip_mode == 'actual_contact'
                else 'reference_phase'
            )
        self.actual_anchor_enabled = bool(
            mdp.cfg.w_stance_anchor_drift and anchor_mode == 'actual_contact'
        )
        self.reference_anchor_enabled = bool(
            mdp.cfg.w_stance_anchor_drift and anchor_mode == 'reference_phase'
        )
        if self.actual_anchor_enabled and self.contact_reader is None:
            raise ValueError('Actual-contact stance anchor requires physical contact labels')
        self.stance_anchor_enabled = self.actual_anchor_enabled or self.reference_anchor_enabled
        if self.stance_anchor_enabled:
            self.stance_anchor = torch.zeros(num_envs, 2, 2, device=device)
            self.stance_was_contact = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
        self.reset(torch.arange(num_envs, device=device))

    def enable_h2_reference_target(self, max_delta: float = .12) -> None:
        """Enable H2's rate-limited q_cmd stream for residual actions."""
        if not max_delta > 0.:
            raise ValueError("H2 reference max_delta must be positive")

        self.reference_max_delta = float(max_delta)
        self.reference_target = self.motion.q[self.f].clone()

    def enable_h2_termination(
        self,
        height_threshold: float = .18,
        turn_heading_threshold: float = 1.,
        turn_yaw_rate_eps: float = .3,
        min_steps: int = 25,
        joint_acc_limit: float = 10_000.,
    ) -> None:
        """Use the effective H2-281.5k termination contract."""
        if height_threshold <= 0. or turn_heading_threshold <= 0.:
            raise ValueError("H2 tracking thresholds must be positive")

        if turn_yaw_rate_eps < 0. or min_steps < 0 or joint_acc_limit <= 0.:
            raise ValueError("Invalid H2 termination parameter")

        self.h2_termination_cfg = {
            "height_threshold": float(height_threshold),
            "turn_heading_threshold": float(turn_heading_threshold),
            "turn_yaw_rate_eps": float(turn_yaw_rate_eps),
            "min_steps": int(min_steps),
            "joint_acc_limit": float(joint_acc_limit),
        }

    def termination(self, state, frame: torch.Tensor, episode_step: torch.Tensor):
        if self.h2_termination_cfg is None:
            terminated = self.mdp.termination(state, frame)
            return terminated, {"track_lost_termination": terminated}

        cfg = self.h2_termination_cfg
        position, rotation = state[0], state[1]
        reference_rotation = self.motion.root_R[frame]
        heading = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
        reference_heading = torch.atan2(
            reference_rotation[:, 1, 0], reference_rotation[:, 0, 0]
        )
        heading_delta = heading - reference_heading
        heading_error = torch.atan2(
            torch.sin(heading_delta), torch.cos(heading_delta)
        ).abs()
        reference_turning = (
            self.motion.root_w_local[frame, 2].abs() > cfg["turn_yaw_rate_eps"]
        )
        height_error = (position[:, 2] - self.motion.root_p[frame, 2]).abs()
        ready = episode_step >= cfg["min_steps"]
        track_lost = ready & (
            (reference_turning & (heading_error > cfg["turn_heading_threshold"]))
            | (height_error > cfg["height_threshold"])
        )

        joint_acceleration = self.robot.data.joint_acc[:, self.policy_joint_ids]
        excessive_joint_acceleration = (
            ~torch.isfinite(joint_acceleration).all(dim=-1)
            | (joint_acceleration.abs().amax(dim=-1) > cfg["joint_acc_limit"])
        )
        state_finite = torch.stack(
            [value.flatten(1).isfinite().all(dim=-1) for value in state], dim=-1
        ).all(dim=-1)
        nan_detection = ~state_finite
        terminated = track_lost | excessive_joint_acceleration | nan_detection
        return terminated, {
            "track_lost_termination": track_lost,
            "excessive_joint_acc_termination": excessive_joint_acceleration,
            "nan_termination": nan_detection,
            "joint_acceleration_abs_max": joint_acceleration.abs().amax(dim=-1),
            "track_height_error": height_error,
            "track_heading_error": heading_error,
        }

    def observation(self, S=None):
        S = (self.state() if RUNTIME_X1 else self.drive_state()) if S is None else S
        if self.dr.cfg.enabled and self.dr.cfg.feedback_delay_s_range[1] > 0:
            return self.mdp.feedback_obs(unflatten_state(self.feedback_previous_state), S,
                                         self.feedback_delay_s, self.a_prev, self.xi, self.f,
                                         self.dr.imu_mount_rotation)
        return self.mdp.obs(S, self.a_prev, self.xi, self.f, self.dr.imu_mount_rotation)

    def state(self):
        # All learning/reference states use plane coordinates. Gravity stays world-vertical.
        return transform_state(self.world_state(), self.dr.rotation.transpose(-1, -2))

    def drive_state(self):
        if RUNTIME_X1:
            return self.state()

        return transform_state(self.world_state(load_side=False), self.dr.rotation.transpose(-1, -2))

    def world_state(self, load_side=True):
        # qpos/qvel are current after integration; xpos/cvel can lag one physics step.
        ix = self.robot.indexing
        pose = self.sim.data.qpos[:, ix.free_joint_q_adr].clone()
        vel = self.sim.data.qvel[:, ix.free_joint_v_adr].clone()
        R = quat_to_mat(pose[:, 3:7])  # MuJoCo and our math both use wxyz.
        q = self.robot.data.joint_pos[:, self.policy_joint_ids].clone()
        qd = self.robot.data.joint_vel[:, self.policy_joint_ids].clone()
        if load_side and self.gap_joint_ids is not None:
            gaps = self.robot.data.joint_pos[:, self.gap_joint_ids]
            gap_vel = self.robot.data.joint_vel[:, self.gap_joint_ids]
            if RUNTIME_X1:
                q += gaps
                qd += gap_vel
            else:
                q[:, JOINT_NAMES.index('left_knee')] += gaps[:, 0]
                q[:, JOINT_NAMES.index('right_knee')] += gaps[:, 1]
                qd[:, JOINT_NAMES.index('left_knee')] += gap_vel[:, 0]
                qd[:, JOINT_NAMES.index('right_knee')] += gap_vel[:, 1]
        state = (pose[:, :3], R, vel[:, :3], (R @ vel[:, 3:].unsqueeze(-1)).squeeze(-1), q, qd)
        return state + (gaps.clone(), gap_vel.clone()) if RUNTIME_X1 and load_side else state

    def sample_frames(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.motion
        if self.reset_config is not None:
            clips = torch.randint(len(m.clip_start), (n,), device=self.device)
            frames = m.clip_start[clips]
            return frames, m.frame_bin[frames]
        if m.bin_group is None:
            soft = torch.softmax(-25.0 * self.bin_G / self.G_max, 0)
            self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
            probs = 0.5 / m.num_bins + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        else:
            probabilities = self.source_probabilities()
            hard_mix = self.hard_mix()
            probs = torch.zeros(m.num_bins, device=self.device)
            for index, budget in enumerate(probabilities):
                mask = m.bin_group == index
                count = mask.sum()
                low_return = torch.softmax(-25.0 * self.bin_G[mask] / self.G_max, 0)
                source_probs = (1. - hard_mix) / count + hard_mix * low_return
                probs[mask] = budget * self.cap_clip_probability(source_probs, mask)

        if not torch.isfinite(probs).all() or (probs < 0).any() or probs.sum() <= 0:
            torch.save({"probs": probs.cpu(), "bin_G": self.bin_G.cpu(),
                        "bin_clip": m.bin_clip.cpu(), "bin_group": m.bin_group.cpu() if m.bin_group is not None else None,
                        "iteration": self.curriculum_iteration, "G_max": self.G_max},
                       "/tmp/x1_supermimic_sampler_failure.pt")
            raise FloatingPointError("Invalid motion sampling probabilities; saved /tmp/x1_supermimic_sampler_failure.pt")

        bins = torch.multinomial(probs, n, replacement=True)
        if m.bin_group is not None:
            groups = m.bin_group[bins]
            self.family_sample_count.scatter_add_(
                0, groups, torch.ones_like(groups, dtype=self.family_sample_count.dtype)
            )

        start = torch.minimum(m.bin_start[bins], m.clip_end[m.bin_clip[bins]] - 1)
        end = torch.minimum(start + 50, m.clip_end[m.bin_clip[bins]])  # keep >= 1 step before the clip end
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        return f, bins

    def cap_clip_probability(self, bin_probs: torch.Tensor, bin_mask: torch.Tensor,
                             max_clip_probability: float = .05) -> torch.Tensor:
        """Cap one clip's share within a source, preserving its within-clip bin mix."""
        clips = self.motion.bin_clip[bin_mask]
        unique_clips, inverse = torch.unique(clips, return_inverse=True)
        effective_cap = max(max_clip_probability, 1. / len(unique_clips))
        clip_probs = torch.zeros(len(unique_clips), device=self.device)
        clip_probs.scatter_add_(0, inverse, bin_probs)
        original_clip_probs = clip_probs.clone()

        for _ in range(len(unique_clips)):
            over = clip_probs > effective_cap + 1e-7
            if not over.any():
                break

            excess = (clip_probs[over] - effective_cap).sum()
            clip_probs[over] = effective_cap
            free = ~over
            free_mass = clip_probs[free].sum()
            if not free.any() or free_mass <= 0:
                break

            clip_probs[free] += excess * clip_probs[free] / free_mass

        scale = clip_probs / original_clip_probs.clamp_min(1e-12)
        capped = bin_probs * scale[inverse]
        return capped / capped.sum()

    def set_curriculum_iteration(self, iteration: int) -> None:
        self.curriculum_iteration = int(iteration)
        if self.mdp.action_contract is not None or self.dr.base_cfg.v3_contract:
            self.mdp.obs_noise_scale = self.sensor_noise_scale()
            self.dr.set_v2_curriculum(iteration)
            if self.backlash_ground is not None:
                self.backlash_ground.sync(torch.arange(self.N, device=self.device))

    def reset_noise_scale(self) -> float:
        iteration = self.curriculum_iteration * (10 if COMPACT_DISCO else 1)
        if self.dr.base_cfg.v3_contract:
            if iteration < 5_000:
                return .25
            if iteration < 15_000:
                return .25 + .75 * (iteration - 5_000) / 10_000
            return 1.
        if iteration < 5_000:
            return .25
        if iteration < 30_000:
            return .25 + .75 * (iteration - 5_000) / 25_000
        return 1.

    def sensor_noise_scale(self) -> float:
        iteration = self.curriculum_iteration * (10 if COMPACT_DISCO else 1)
        if self.dr.base_cfg.v3_contract:
            if iteration < 5_000:
                return .25
            if iteration < 15_000:
                return .25 + .75 * (iteration - 5_000) / 10_000
            return 1.
        if iteration < 10_000:
            return .25
        if iteration < 40_000:
            return .25 + .75 * (iteration - 10_000) / 30_000
        return 1.

    def tracking_entry_curriculum(self) -> tuple[float, float]:
        """Episode fraction and maximum stand-pose blend for tracking entry."""
        iteration = self.curriculum_iteration * (10 if COMPACT_DISCO else 1)
        if iteration < 5_000:
            return 0., 0.

        if iteration < 20_000:
            progress = (iteration - 5_000) / 15_000
            return .15 * progress, .15 + .25 * progress

        if iteration < 40_000:
            progress = (iteration - 20_000) / 20_000
            return .15 + .10 * progress, .40 + .20 * progress

        return .25, .60

    def hard_mix(self) -> float:
        iteration = self.curriculum_iteration * (10 if COMPACT_DISCO else 1)
        if iteration < 5_000:
            return 0.
        if iteration < 20_000:
            return .25 * (iteration - 5_000) / 15_000
        if iteration < 40_000:
            return .25 + .15 * (iteration - 20_000) / 20_000
        return .4

    def source_probabilities(self) -> torch.Tensor:
        if COMPACT_DISCO:
            if set(self.motion.group_names) != {'lafan1', 'disco_special'}:
                raise ValueError(f'Compact curriculum requires LAFAN1 and Disco: {self.motion.group_names}')

            progress = min(1., max(0., (self.curriculum_iteration - 5_000) / 5_000))
            disco = .20 + .80 * progress
            budget = {'lafan1': 1. - disco, 'disco_special': disco}
            return torch.tensor([budget[name] for name in self.motion.group_names], device=self.device)

        h2_budget = {
            "walk": .28344,
            "stand": .12787,
            "turn": .12625,
            "upper": .11245,
            "jump": .08,
            "squat": .08,
            "back": .06,
            "jog": .08,
            "dance": .05,
        }
        if set(self.motion.group_names) == set(h2_budget):
            selected = torch.tensor(
                [h2_budget[group] for group in self.motion.group_names],
                device=self.device,
            )
            return selected / selected.sum()

        expected = ("lafan40_baseline", "amass_gmr_online_qp", "mocap_recorded", "mocap_augmented")
        if any(group not in expected for group in self.motion.group_names):
            raise ValueError(f"Unexpected V2 source group: {self.motion.group_names}")

        iteration = self.curriculum_iteration
        if iteration < 10_000:
            values = (.35, .45, .10, .10)
        elif iteration < 30_000:
            progress = (iteration - 10_000) / 20_000
            values = (.35 - .10 * progress, .45 + .05 * progress, .10, .10 + .05 * progress)
        else:
            values = (.25, .50, .10, .15)

        budget = {group: value for group, value in zip(expected, values)}
        selected = torch.tensor([budget[group] for group in self.motion.group_names], device=self.device)
        return selected / selected.sum()

    def sampler_state(self) -> dict:
        return {"iteration": self.curriculum_iteration, "bin_G": self.bin_G.cpu(),
                "bin_w_avg": self.bin_w_avg.cpu(),
                "family_sample_count": self.family_sample_count.cpu(),
                "family_episode_count": self.family_episode_count.cpu(),
                "family_return_sum": self.family_return_sum.cpu()}

    def load_sampler_state(self, state: dict) -> None:
        if state["bin_G"].numel() != self.motion.num_bins:
            raise ValueError("Sampler bin count differs from the checkpoint")

        self.curriculum_iteration = int(state["iteration"])
        self.bin_G.copy_(state["bin_G"].to(self.device))
        self.bin_w_avg.copy_(state["bin_w_avg"].to(self.device))
        for name in ("family_sample_count", "family_episode_count", "family_return_sum"):
            saved = state.get(name)
            current = getattr(self, name)
            if saved is not None:
                if saved.numel() != current.numel():
                    raise ValueError(f"Sampler {name} family count differs from the checkpoint")

                current.copy_(saved.to(self.device))

    def family_metrics(self) -> dict[str, tuple[int, int, float]]:
        if self.motion.bin_group is None:
            return {}

        means = self.family_return_sum / self.family_episode_count.clamp(min=1)
        return {
            name: (
                int(self.family_sample_count[index]),
                int(self.family_episode_count[index]),
                float(means[index]),
            )
            for index, name in enumerate(self.motion.group_names)
        }

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device
        if frames is None and getattr(self, "reset_frame_selector", None) is not None:
            frames = self.reset_frame_selector(env_ids)
        if frames is None:
            frames, bins = self.sample_frames(n)
        else:
            bins = self.motion.frame_bin[frames]
        self.sim.reset(env_ids)
        self.scene.reset(env_ids)
        self.dr.reset(env_ids)
        if self.dr.runtime_ground is not None:
            self.dr.runtime_ground.reset(env_ids)

        if self.backlash_ground is not None:
            self.backlash_ground.reset(env_ids)
        m = self.motion
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        reference_q = q.clone()
        tracking_entry = torch.zeros(n, dtype=torch.bool, device=dev)
        if self.reset_noise and ALIGNED_DR:
            from .runtime_x1 import alignment_config
            ranges = alignment_config()['training_alignment']['ranges']
            scale = self.reset_noise_scale()
            def noise(value, prefix, axes):
                bounds = value.new_tensor([ranges[prefix + axis][1] for axis in axes])
                return (2 * torch.rand_like(value) - 1) * bounds * scale
            p += noise(p, 'reset_position_', 'xyz')
            R = so3_exp(noise(p, 'reset_rotation_', 'xyz')) @ R
            v += noise(v, 'reset_velocity_', 'xyz')
            w += noise(w, 'reset_angular_', 'xyz')
            q += (2 * torch.rand_like(q)-1) * ranges['reset_joint_position_rad'][1] * scale
        elif self.reset_noise and (
            self.mdp.action_contract is not None or self.dr.base_cfg.v3_contract
        ):
            scale = self.reset_noise_scale()
            if self.dr.base_cfg.v3_contract:
                root_position_noise = (.02, .02, .015)
                root_rotation_noise = (.04, .04, .08)
                root_linear_velocity_noise = (.12, .12, .05)
                root_angular_velocity_noise = (.12, .12, .18)
                joint_position_noise = .04
                joint_velocity_noise = .20
            else:
                root_position_noise = (.01, .01, .0075)
                root_rotation_noise = (.02, .02, .04)
                root_linear_velocity_noise = (.06, .06, .025)
                root_angular_velocity_noise = (.06, .06, .09)
                joint_position_noise = .015
                joint_velocity_noise = .08

            p += (torch.rand_like(p) * 2 - 1) * p.new_tensor(root_position_noise) * scale
            rv = (torch.rand_like(p) * 2 - 1) * p.new_tensor(root_rotation_noise) * scale
            R = so3_exp(rv) @ R
            v += (torch.rand_like(v) * 2 - 1) * v.new_tensor(root_linear_velocity_noise) * scale
            w += (torch.rand_like(w) * 2 - 1) * w.new_tensor(root_angular_velocity_noise) * scale
            q += (torch.rand_like(q) * 2 - 1) * joint_position_noise * scale
            qd += (torch.rand_like(qd) * 2 - 1) * joint_velocity_noise * scale
            entry_fraction, max_blend = self.tracking_entry_curriculum()
            if entry_fraction > 0:
                tracking_entry = torch.rand(n, device=dev) < entry_fraction
                blend = torch.empty(n, 1, device=dev).uniform_(.15, max_blend)
                q = torch.where(
                    tracking_entry[:, None],
                    torch.lerp(q, self.default_q.unsqueeze(0), blend),
                    q,
                )
                qd = torch.where(tracking_entry[:, None], qd * (1. - blend), qd)

        elif self.reset_noise and self.reset_config is not None:
            cfg = self.reset_config
            p += torch.empty_like(p).uniform_(-1, 1) * p.new_tensor(cfg['root_pos_noise'])
            rv = torch.empty_like(p).uniform_(-1, 1) * p.new_tensor(cfg['root_rot_noise'])
            R = so3_exp(rv) @ R
            v += torch.empty_like(v).uniform_(-cfg['root_lin_vel_noise'], cfg['root_lin_vel_noise'])
            w += torch.empty_like(w).uniform_(-cfg['root_ang_vel_noise'], cfg['root_ang_vel_noise'])
            q += torch.empty_like(q).uniform_(-cfg['joint_pos_noise'], cfg['joint_pos_noise'])
        elif self.reset_noise:
            p = p + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.05, 0.05), torch.empty(n, device=dev).uniform_(-0.05, 0.05),
                 torch.empty(n, device=dev).uniform_(-0.01, 0.01)), -1)  # fmt: skip
            rv = torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.1, 0.1), torch.empty(n, device=dev).uniform_(-0.1, 0.1),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            R = so3_exp(rv) @ R
            v = v + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.5, 0.5), torch.empty(n, device=dev).uniform_(-0.5, 0.5),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            w = w + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.52, 0.52), torch.empty(n, device=dev).uniform_(-0.52, 0.52),
                 torch.empty(n, device=dev).uniform_(-0.78, 0.78)), -1)  # fmt: skip
            q = q + torch.empty_like(q).uniform_(-0.1, 0.1)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        self.tracking_entry[env_ids] = tracking_entry
        self.tracking_entry_q_error_rms[env_ids] = (q - reference_q).square().mean(-1).sqrt()
        p, R, v, w, q, qd = transform_state((p, R, v, w, q, qd), self.dr.rotation[env_ids])
        quat = mat_to_quat(R)
        pose = torch.cat((p, quat), -1)
        self.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(torch.cat((v, w), -1), env_ids=env_ids)
        self.robot.write_joint_position_to_sim(q, joint_ids=self.policy_joint_ids, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim(qd, joint_ids=self.policy_joint_ids, env_ids=env_ids)
        if self.gap_joint_ids is not None:
            zeros = torch.zeros(n, len(self.gap_joint_ids), device=dev)
            self.robot.write_joint_position_to_sim(zeros, joint_ids=self.gap_joint_ids, env_ids=env_ids)
            self.robot.write_joint_velocity_to_sim(zeros, joint_ids=self.gap_joint_ids, env_ids=env_ids)
        self.robot.set_joint_position_target(
            q,
            joint_ids=self.policy_joint_ids,
            env_ids=env_ids[:, None],
        )
        if self.runtime is not None:
            import warp as wp
            self.runtime.target[env_ids] = q
            wp.to_torch(self.runtime.invalid)[env_ids] = False
        self.f[env_ids] = frames
        if self.reference_target is not None:
            self.reference_target[env_ids] = self.motion.q[frames]

        self.ep_step[env_ids] = 0
        self.a_prev[env_ids] = (action_for_current_q(q, self.default_q, self.alpha, self.xi[env_ids])
                               if self.reset_config is not None and self.mdp.cfg.w_initial_action is None else 0.0)
        self.start_bin[env_ids] = bins
        self.ep_disc_ret[env_ids] = 0.0
        self.ep_ret[env_ids] = 0.0
        self.feedback_previous_state[env_ids] = flatten_state(self.drive_state())[env_ids]
        if ALIGNED_DR:
            self.xi[env_ids, PREVIOUS_COMMAND] = self.a_prev[env_ids]
        self.feedback_delay_s[env_ids] = sample_feedback_delay(self.feedback_delay_s[env_ids], self.dr.cfg)
        if self.contact_reader is not None:
            self.contacts[env_ids] = 0.
            self.contact_valid[env_ids] = 0.
        if self.stance_anchor_enabled:
            self.stance_anchor[env_ids] = 0.
            self.stance_was_contact[env_ids] = False

    def step(self, a: torch.Tensor) -> dict:
        # The H2 reference-residual contract is deliberately unbounded. Legacy
        # SuperMimic paths retain their historical clipping below.
        if self.target_override is None:
            a = a.clamp(-1., 1.) if self.mdp.action_contract is not None else a.clamp(-20., 20.)

        S = self.state()
        observation = self.observation()
        f = self.f.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()
        tracking_entry = self.tracking_entry.clone()
        tracking_entry_q_error_rms = self.tracking_entry_q_error_rms.clone()
        if self.target_override is None:
            target = self.mdp.joint_target(a, self.xi[:, CALIBRATION])
            previous_target = self.mdp.joint_target(a_prev, self.xi[:, CALIBRATION])
            target_overflow = torch.zeros_like(a)
            hard_clamp = torch.zeros_like(a, dtype=torch.bool)
            if self.mdp.action_contract is not None:
                sent, target = self.mdp.action_contract.target_with_clamp(
                    a, self.xi[:, CALIBRATION]
                )
                hard_clamp = sent != target
                if ALIGNED_DR:
                    _, previous_target = self.mdp.action_contract.target_with_clamp(
                        self.xi[:, PREVIOUS_COMMAND], self.xi[:, CALIBRATION])
        else:
            target, target_overflow = self.target_override(a, f)
            previous_target, _ = self.target_override(a_prev, f)
            hard_clamp = target_overflow > 0.

        self.robot.set_joint_position_target(target, joint_ids=self.policy_joint_ids)
        self.scene.write_data_to_sim()
        if self.runtime is not None:
            self.runtime.target.copy_(target)
        push_force_world = self.dr.apply_push()
        contact_history = []
        collision_history = []
        actuator_force_history = []
        if self.contact_reader is not None:
            from .contacts import summarize_contacts
            previous_contacts, previous_valid = self.contacts.clone(), self.contact_valid.clone()
        if self.stance_anchor_enabled:
            previous_anchor = self.stance_anchor.clone()
            previous_was_contact = self.stance_was_contact.clone()
        for substep in range(4):
            if ALIGNED_DR:
                self.runtime.target.copy_(torch.where(
                    (self.xi[:, COMMAND_DELAY] > substep)[:, None], previous_target, target))
            self.sim.step()
            actuator_force_history.append(
                self.sim.data.actuator_force[:, self.robot.indexing.ctrl_ids].clone()
            )

            if self.contact_reader is not None:
                contact_sample = self.contact_reader.read()
                contact_history.append(summarize_contacts(contact_sample))
                collision_history.append(torch.stack((
                    contact_sample["self_collision_40"],
                    contact_sample["nonfoot_ground_10"],
                    contact_sample["nonfoot_ground_40"],
                ), dim=-1))
        self.scene.update(CONTROL_DT)
        S1 = self.state()
        f1 = f + 1
        next_reference_target = None
        if self.reference_target is not None:
            raw_reference = self.motion.q[f1]
            reference_step = torch.clamp(
                raw_reference - self.reference_target,
                -self.reference_max_delta,
                self.reference_max_delta,
            )
            next_reference_target = self.reference_target + reference_step

        contact_targets = torch.stack(contact_history,1) if self.contact_reader is not None else None
        anchor_cost = None
        if self.actual_anchor_enabled:
            from .contacts import stance_anchor_drift
            anchor_cost, _anchor_drift, updated_anchor, updated_contact = stance_anchor_drift(
                self.mdp.foot_site_xy(S1), contact_targets, previous_anchor, previous_was_contact,
                deadzone=self.mdp.cfg.stance_anchor_deadzone,
                distance_scale=self.mdp.cfg.stance_anchor_distance_scale,
                max_normalized_drift=self.mdp.cfg.stance_anchor_max_normalized_drift,
            )
        elif self.reference_anchor_enabled:
            anchor_cost, _anchor_drift, updated_anchor, updated_contact = reference_stance_anchor_drift(
                self.mdp.foot_site_xy(S1), self.motion.foot_contacts[f1], previous_anchor,
                previous_was_contact, deadzone=self.mdp.cfg.stance_anchor_deadzone,
                distance_scale=self.mdp.cfg.stance_anchor_distance_scale,
                max_normalized_drift=self.mdp.cfg.stance_anchor_max_normalized_drift,
            )
        r, terms = self.mdp.reward(S1, f1, a, a_prev, terms=True, episode_step=ep_step,
                                   contacts=contact_targets, q_before=S[4], xi=xi,
                                   anchor_drift_cost=anchor_cost,
                                   w_instanttrack_contact=(self.mdp.cfg.w_instanttrack_contact
                                                           if self.real_instanttrack_reward else 0.))
        if collision_history:
            collision_events = torch.stack(collision_history, dim=1)
            self_collision_cost = collision_events[..., 0].float().sum(-1)
            nonfoot_ground_cost = collision_events[..., 1].float().sum(-1)
            nonfoot_ground_termination = (
                (ep_step >= 25) & collision_events[..., 2].any(-1)
            )
        else:
            self_collision_cost = torch.zeros_like(r)
            nonfoot_ground_cost = torch.zeros_like(r)
            nonfoot_ground_termination = torch.zeros_like(r, dtype=torch.bool)
        terms.update(
            self_collision_cost=self_collision_cost,
            self_collision_penalty=-.1 * self_collision_cost * CONTROL_DT,
            nonfoot_ground_cost=nonfoot_ground_cost,
            nonfoot_ground_penalty=-1. * nonfoot_ground_cost * CONTROL_DT,
            qdes_limit_overflow=target_overflow,
        )
        actuator_forces = torch.stack(actuator_force_history, dim=1)
        effort_limits = self.sim.get_default_field("actuator_forcerange")[
            self.robot.indexing.ctrl_ids, 1
        ]
        torque_saturated = actuator_forces.abs().amax(dim=1) >= .99 * effort_limits
        if next_reference_target is not None:
            terms["joint_reference"] = next_reference_target

        base_termination, termination_terms = self.termination(S1, f1, ep_step)
        term = base_termination | nonfoot_ground_termination
        if self.runtime is not None:
            import warp as wp
            term |= wp.to_torch(self.runtime.invalid).any(dim=-1)
        terms.update(termination_terms)
        terms["nonfoot_ground_termination"] = nonfoot_ground_termination
        if self.reward_override is not None:
            r, override_terms = self.reward_override(S, S1, f1, a, a_prev, term, terms)
            terms.update(override_terms)
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        done = term | timeout
        out = {
            "s": flatten_state(S), "obs": observation, "a": a.clone(), "a_prev": a_prev, "f": f, "s1": flatten_state(S1), "r": r,
            "push_force_world": push_force_world, "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms,
            "action_saturated": a.abs() > .98,
            "qdes_hard_clamp": hard_clamp, "qdes": target,
            "qdes_rate_rms_rad_s": ((target - previous_target) / CONTROL_DT).square().mean(-1).sqrt(),
            "qdes_error_rms_rad": (target - S[4]).square().mean(-1).sqrt(),
            "torque_saturated": torque_saturated,
            "tracking_entry": tracking_entry, "tracking_entry_q_error_rms": tracking_entry_q_error_rms,
        }  # fmt: skip
        finite = (torch.isfinite(out['s']).all(-1)
                  & torch.isfinite(out['s1']).all(-1)
                  & torch.isfinite(out['a']).all(-1)
                  & torch.isfinite(r))
        if not finite.all():
            # Stop before returns, sampler statistics, replay or normalizers can
            # consume a numerical failure. Ordinary finite terminal transitions
            # remain valid training data.
            bad = ~finite
            path = f'/tmp/supermimic_transition_failure_{os.getpid()}.pt'
            torch.save({
                'iteration': self.curriculum_iteration,
                'world_ids': bad.nonzero().flatten().cpu(),
                **{key: out[key][bad].detach().cpu() for key in
                   ('s', 's1', 'a', 'a_prev', 'f', 'r', 'xi', 'term', 'ep_step')},
            }, path)
            raise FloatingPointError(f'Non-finite simulator transition; saved {path}')

        if self.backlash_ground is not None:
            out["backlash_context"] = self.backlash_ground.context.clone()
            out["backlash_state_s1"] = torch.cat(
                (
                    self.robot.data.joint_pos[:, self.gap_joint_ids].clone(),
                    self.robot.data.joint_vel[:, self.gap_joint_ids].clone(),
                ),
                dim=-1,
            )
            out["effort_scale"] = self.dr.effort_scale.clone()
        if next_reference_target is not None:
            out["reference_target_s1"] = next_reference_target.clone()

        if self.contact_reader is not None:
            out.update(contacts=previous_contacts,contact_valid=previous_valid,contact_targets=contact_targets)
            self.contacts.copy_(contact_targets[:,-1])
            self.contact_valid.fill_(1.)
        if self.stance_anchor_enabled:
            out.update(stance_anchor=previous_anchor,stance_was_contact=previous_was_contact)
            self.stance_anchor.copy_(updated_anchor)
            self.stance_was_contact.copy_(updated_contact)
        # bookkeeping
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = f1
        if next_reference_target is not None:
            self.reference_target.copy_(next_reference_target)

        self.ep_step = ep_step + 1
        self.a_prev = a.clone()
        self.feedback_previous_state.copy_(flatten_state(self.drive_state()))
        self.feedback_delay_s.copy_(sample_feedback_delay(self.feedback_delay_s, self.dr.cfg))
        self.dr.advance(a)
        if self.eval_mode:
            self.failed_eval |= term & ~self.done_eval
            self.done_eval |= done
            return out
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            # bin return estimate; truncated episodes bootstrap with their mean reward
            T = self.ep_step[ids].float()
            boot = torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1 - self.gamma))
            G = self.ep_disc_ret[ids] + boot
            b = self.start_bin[ids]
            sums = torch.zeros_like(self.bin_G).scatter_add_(0, b, G)
            counts = torch.zeros_like(self.bin_G).scatter_add_(0, b, torch.ones_like(G))
            self.bin_G = torch.where(counts > 0, 0.8 * self.bin_G + 0.2 * sums / counts.clamp(min=1), self.bin_G)
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * self.max_step_reward)
            if self.motion.bin_group is not None:
                groups = self.motion.bin_group[b]
                self.family_episode_count.scatter_add_(
                    0, groups, torch.ones_like(groups, dtype=self.family_episode_count.dtype)
                )
                self.family_return_sum.scatter_add_(0, groups, out["ep_ret_norm"])

            self.reset(ids)
        return out
