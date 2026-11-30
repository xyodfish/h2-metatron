"""From-zero X1 H2-TCN PPO on real MuJoCo with backlash/contact randomization."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn


CONTRACT_VERSION = "x1-h2-tcn-h2mdp-effective281500-v3-contact-warmup-fromzero-200k"
CONTACT_REWARD_INITIAL_SCALE = .10
CONTACT_REWARD_FULL_ITERATION = 5_000
MANIFEST_SHA256 = "f6c7a7b44dec78409c50fd87915bc7693cbc475f92fc486c60b82ea6a0d1a707"
H2_SOURCE_DIR = Path(
    "/home/xiayu/Workspace/xee-teleop-rl/rl_training/mjlab/logs/rsl_rl/"
    "h2_gmt_matched29_fast_recovery_v2/"
    "2026-10-28_10-14-27_matched29_fast_recovery_v2_narrow_"
    "from231500_to331500_seed42_resume277000"
)
H2_SOURCE_CHECKPOINT = H2_SOURCE_DIR / "model_281500.pt"
H2_SOURCE_SHA256 = "e26356e58984a82c51b2f85aa115f2590fe6190d72f0ce3d9d420b73d3684b64"
H2_AGENT_CONFIG = H2_SOURCE_DIR / "params/agent.yaml"
H2_AGENT_CONFIG_SHA256 = "3077dbfdc929a7d383a59cad06ca0b71d01a40119db201d8f8a631ec5b2813ca"
H2_ENV_CONFIG = H2_SOURCE_DIR / "params/env.yaml"
H2_ENV_CONFIG_SHA256 = "8aaae677196c93f83ea330b3509abd3fb0dac552339f5c197b8a2636a8601c93"


def parse_args() -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[5]
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--iterations", type=int, default=200_000)
    parser.add_argument("--num_envs", type=int, default=4_096)
    parser.add_argument("--rollout_steps", type=int, default=24)
    parser.add_argument("--ppo_epochs", type=int, default=5)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1.0e-3)
    parser.add_argument("--min_learning_rate", type=float, default=1.0e-5)
    parser.add_argument("--gamma", type=float, default=.99)
    parser.add_argument("--lam", type=float, default=.95)
    parser.add_argument("--clip_ratio", type=float, default=.2)
    parser.add_argument("--entropy_coef", type=float, default=.01)
    parser.add_argument("--desired_kl", type=float, default=.01)
    parser.add_argument("--ckpt_every", type=int, default=500)
    parser.add_argument("--last_every", type=int, default=10)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--max_episode_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--max_clips", type=int, default=0)
    parser.add_argument("--stop_after_iteration", type=int)
    parser.add_argument(
        "--split_manifest",
        default="/media/xiayu/xee-motion/motion_datasets/x1_supermimic/"
        "v2_split_seed20261028/split_manifest.json",
    )
    parser.add_argument(
        "--robot_xml",
        default=str(
            repo
            / "rl_training/mjlab/assets/x1/supermimic/x1_98cb506/mjcf/"
            "xeeform_x1_v3_multicontact.xml"
        ),
    )
    args = parser.parse_args()

    positive = (
        "iterations", "num_envs", "rollout_steps", "ppo_epochs", "minibatches",
        "learning_rate", "min_learning_rate", "gamma", "lam", "clip_ratio",
        "entropy_coef", "desired_kl", "ckpt_every", "last_every",
        "log_every", "max_episode_steps",
    )
    for name in positive:
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")

    if args.num_envs < args.minibatches:
        parser.error("--num_envs must be at least --minibatches")
    if args.max_clips < 0:
        parser.error("--max_clips must be nonnegative")
    if args.stop_after_iteration is not None and not 0 < args.stop_after_iteration <= args.iterations:
        parser.error("--stop_after_iteration must lie within (0, iterations]")

    return args


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def atomic_torch_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def atomic_json(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def reconcile_csv_for_resume(
    path: Path, columns: tuple[str, ...], checkpoint_iteration: int
) -> None:
    """Discard log rows newer than the atomic checkpoint before resuming."""
    if not path.is_file():
        raise ValueError("Resume checkpoint exists but train_log.csv is missing")

    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != columns:
            raise ValueError("Resume CSV schema differs from the training contract")

        rows = list(reader)

    iterations = [int(row["iteration"]) for row in rows]
    committed = [value for value in iterations if value <= checkpoint_iteration]
    if committed != list(range(1, checkpoint_iteration + 1)):
        raise ValueError("Resume CSV is incomplete or non-monotonic before checkpoint")

    kept = [row for row in rows if int(row["iteration"]) <= checkpoint_iteration]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(kept)

    os.replace(temporary, path)


def optimizer_to(optimizer: torch.optim.Optimizer, device: str) -> None:
    for state in optimizer.state.values():
        for name, value in state.items():
            if isinstance(value, torch.Tensor):
                state[name] = value.to(device)


def gaussian_entropy(log_std: torch.Tensor) -> torch.Tensor:
    return (log_std + .5 * (1. + math.log(2. * math.pi))).sum()


def mean(values: list[float]) -> float:
    return float(sum(values) / max(len(values), 1))


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("The X1 H2-TCN production trainer requires CUDA")

    manifest_path = Path(args.split_manifest).resolve()
    if sha256(manifest_path) != MANIFEST_SHA256:
        raise ValueError("SuperMimic X1 split manifest digest mismatch")
    if not H2_SOURCE_CHECKPOINT.is_file() or sha256(H2_SOURCE_CHECKPOINT) != H2_SOURCE_SHA256:
        raise ValueError("Pinned H2 281.5k source checkpoint digest mismatch")
    if sha256(H2_AGENT_CONFIG) != H2_AGENT_CONFIG_SHA256:
        raise ValueError("Pinned H2 281.5k agent config digest mismatch")
    if sha256(H2_ENV_CONFIG) != H2_ENV_CONFIG_SHA256:
        raise ValueError("Pinned H2 281.5k environment config digest mismatch")

    os.environ["BFM_X1_XML"] = str(Path(args.robot_xml).resolve())
    os.environ["BFM_X1_BACKLASH_GROUND_V3"] = "1"

    from src.algorithms.supermimic import networks
    from src.algorithms.supermimic.h2_tcn import (
        ACTOR_OBS_DIM,
        HISTORY_LENGTH,
        RAW_OBS_DIM,
        REFERENCE_DIM,
        X1H2TcnActor,
        flatten_history_term_major,
    )
    from src.algorithms.supermimic.h2_tcn_reward import X1H2Reward
    from src.algorithms.supermimic.model_free import (
        gaussian_log_prob,
        generalized_advantage_estimate,
    )
    from src.tasks.supermimic.action_contract import (
        H2ReferenceResidualTargetContract,
    )
    from src.tasks.supermimic.env import TrackingSim
    from src.tasks.supermimic.kinematics import Kinematics
    from src.tasks.supermimic.mdp import MDP, RewardCfg, normalize_xi, unflatten_state
    from src.tasks.supermimic.motion import CONTROL_DT, MotionLib
    from src.tasks.supermimic.randomization import RandomizationCfg, advance_context
    from src.tasks.supermimic.robot import default_joint_pos_list, robot_signature
    from rsl_rl.modules import EmpiricalNormalization

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
    device = args.device

    payload = json.loads(manifest_path.read_text())
    records = [record for record in payload["records"] if record["split"] == "train"]
    if len(records) != 2_794:
        raise ValueError(f"Expected 2794 X1 training clips, found {len(records)}")
    if args.max_clips:
        records = records[:args.max_clips]

    kin = Kinematics(device)
    motion = MotionLib(
        [record["path"] for record in records],
        kin,
        device,
        groups=[record["group"] for record in records],
        infer_foot_contacts=True,
    )
    action_contract = H2ReferenceResidualTargetContract(device)
    contact_reward = RewardCfg(
        foot_slip_mode="actual_contact",
        w_foot_slip=-.8,
        foot_slip_deadzone=.02,
        foot_slip_speed_scale=.20,
        foot_slip_normalize_by_contact_count=True,
        w_stance_anchor_drift=-.5,
        stance_anchor_mode="actual_contact",
        stance_anchor_deadzone=.02,
        stance_anchor_distance_scale=.05,
        stance_anchor_max_normalized_drift=3.,
        w_reference_contact_phase=0.,
    )
    mdp = MDP(
        kin,
        motion,
        torch.tensor(default_joint_pos_list(), device=device),
        contact_reward,
        None,
    )
    # Match the mature H2 raw-sensor contract. Only joint velocity is filtered.
    mdp.obs_noise[30:60] = 1.5
    randomization = RandomizationCfg(
        v3_contract=True,
        mass_range=(1., 1.),
        inertia_range=(1., 1.),
        coupled_mass_inertia_alpha_range=(-.025, .025),
        kp_range=(.9, 1.1),
        kd_range=(.85, 1.15),
        effort_range=(.9, 1.1),
        joint_friction_range=(.5, 1.5),
        contact_friction_range=(.4, 1.2),
        com_bound=(.04, .04, .05),
        calibration_bound=.025,
        slope_degrees=0.,
        flat_fraction=1.,
        push_force_range=(0., 0.),
        imu_mount_rpy_bias_degrees=(2., 2., 0.),
        velocity_push_range=(.2, .2, .05, .15, .15, .2),
        velocity_push_interval_s=(4., 10.),
    )
    env = TrackingSim(
        args.num_envs,
        motion,
        mdp,
        device=device,
        gamma=args.gamma,
        max_episode_steps=args.max_episode_steps,
        randomization=randomization,
    )
    env.enable_h2_reference_target(max_delta=.12)
    env.enable_h2_termination(
        height_threshold=.18,
        turn_heading_threshold=1.,
        turn_yaw_rate_eps=.3,
        min_steps=25,
        joint_acc_limit=10_000.,
    )

    def h2_target_override(
        action: torch.Tensor, frame: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del frame
        return action_contract.target_with_overflow(
            action, env.reference_target
        )

    env.target_override = h2_target_override
    zero_action = torch.zeros(args.num_envs, 30, device=device)
    zero_target, zero_overflow = h2_target_override(zero_action, env.f)
    if not torch.equal(zero_target, motion.q[env.f]):
        raise RuntimeError("H2 action invariant failed: action=0 must yield q_des=q_ref")
    if zero_overflow.max() > 1.0e-6:
        raise RuntimeError("X1 reference contains a joint target outside the hard range")

    reward = X1H2Reward(mdp)

    actor = X1H2TcnActor().to(device)
    actor_normalizer = EmpiricalNormalization(
        shape=[ACTOR_OBS_DIM], until=1.0e8
    ).to(device)
    action_std = nn.Parameter(torch.ones(30, device=device))

    def actor_observation(
        history: torch.Tensor, reference: torch.Tensor
    ) -> torch.Tensor:
        observation = torch.cat(
            (history[:, -1], reference, flatten_history_term_major(history)),
            dim=-1,
        )
        if observation.shape[-1] != ACTOR_OBS_DIM:
            raise RuntimeError("X1 H2 actor observation schema mismatch")

        return actor_normalizer(observation)

    def backlash_state() -> torch.Tensor:
        ids = env.gap_joint_ids
        return torch.cat(
            (env.robot.data.joint_pos[:, ids], env.robot.data.joint_vel[:, ids]),
            dim=-1,
        )

    def critic_input(state, frame, context, reference, bgr_context, gap_state, effort_scale):
        bgr = torch.cat(((bgr_context[:, :2] - 8.) / 3., (bgr_context[:, 2:] - .55) / .45), -1)
        gap = torch.cat((gap_state[:, :2] / math.radians(5.5), gap_state[:, 2:] / 2.), -1)
        effort = (effort_scale - 1.) / .1
        return torch.cat(
            (mdp.critic_features(state, frame, normalize_xi(context)), reference, bgr, gap, effort),
            dim=-1,
        )

    probe_state = env.state()
    probe_reference = motion.h2_tcn_reference(
        env.f, env.default_q, env.reference_target
    )
    probe_critic = critic_input(
        probe_state,
        env.f,
        env.xi,
        probe_reference,
        env.backlash_ground.context,
        backlash_state(),
        env.dr.effort_scale,
    )
    if env.observation().shape[-1] != RAW_OBS_DIM:
        raise ValueError("X1 raw observation dimension differs from the 102-D contract")
    if probe_reference.shape[-1] != REFERENCE_DIM:
        raise ValueError("X1 H2 reference dimension differs from the 129-D contract")

    critic = networks.mlp(
        probe_critic.shape[-1], [512, 256, 128], 1
    ).to(device)
    critic_normalizer = EmpiricalNormalization(
        shape=[probe_critic.shape[-1]], until=1.0e8
    ).to(device)

    def normalized_critic_value(observation: torch.Tensor) -> torch.Tensor:
        return networks.run_mlp(critic, observation).squeeze(-1)

    def normalize_critic_without_update(observation: torch.Tensor) -> torch.Tensor:
        return (
            (observation - critic_normalizer._mean)
            / (critic_normalizer._std + critic_normalizer.eps)
        )

    trainable_parameters = (
        list(actor.parameters()) + list(critic.parameters()) + [action_std]
    )
    optimizer = torch.optim.Adam(trainable_parameters, lr=args.learning_rate)
    current_lr = args.learning_rate

    start_iteration = 0
    wall_offset = 0.
    sim_steps = 0
    resume = None
    if args.resume:
        resume = torch.load(Path(args.resume).resolve(), map_location="cpu", weights_only=False)
        if resume.get("contract_version") != CONTRACT_VERSION:
            raise ValueError("Resume checkpoint belongs to another training contract")
        for name in (
            "iterations", "num_envs", "rollout_steps", "ppo_epochs", "minibatches",
            "seed", "max_episode_steps",
        ):
            if resume["args"][name] != getattr(args, name):
                raise ValueError(f"Resume must preserve --{name}")

        actor.load_state_dict(resume["actor"])
        actor_normalizer.load_state_dict(resume["actor_normalizer"])
        critic.load_state_dict(resume["critic"])
        critic_normalizer.load_state_dict(resume["critic_normalizer"])
        action_std.data.copy_(resume["action_std"].to(device))
        optimizer.load_state_dict(resume["optimizer"])
        optimizer_to(optimizer, device)
        current_lr = float(resume["learning_rate"])
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        start_iteration = int(resume["iteration"])
        wall_offset = float(resume["wall_time"])
        sim_steps = int(resume["sim_steps"])
        env.load_sampler_state(resume["sampler_state"])
        torch.set_rng_state(resume["rng_cpu"])
        torch.cuda.set_rng_state_all(resume["rng_cuda"])
        np.random.set_state(resume["rng_numpy"])
        random.setstate(resume["rng_python"])

    if start_iteration >= args.iterations:
        print(f"Target already reached at iteration {start_iteration}", flush=True)
        return

    log_dir = Path(args.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    if resume is None and (log_dir / "last.pt").exists():
        raise ValueError("Run directory already contains last.pt; use --resume")

    contract = {
        "version": CONTRACT_VERSION,
        "from_zero": True,
        "world_model": False,
        "imagined_rollout": False,
        "contact_predictor": False,
        "engine": "MuJoCo/MJWarp",
        "data": {
            "manifest": str(manifest_path),
            "sha256": MANIFEST_SHA256,
            "train_clips": len(records),
        },
        "h2_mdp_source": {
            "checkpoint": str(H2_SOURCE_CHECKPOINT),
            "sha256": H2_SOURCE_SHA256,
            "agent_config": str(H2_AGENT_CONFIG),
            "agent_config_sha256": H2_AGENT_CONFIG_SHA256,
            "environment_config": str(H2_ENV_CONFIG),
            "environment_config_sha256": H2_ENV_CONFIG_SHA256,
            "iteration": 281_500,
            "weights_loaded": False,
        },
        "actor": {
            "raw_observation_dim": RAW_OBS_DIM,
            "history": HISTORY_LENGTH,
            "reference_dim": REFERENCE_DIM,
            "total_observation_dim": ACTOR_OBS_DIM,
            "normalizer": "H2 empirical 1251D, until=1e8",
            "history_layout": "term-major, oldest-to-newest within each term",
            "tcn": {"channels": 128, "kernel": 3, "dilations": [1, 2, 4]},
            "mlp": [512, 256, 128, 30],
            "root_linear_velocity_observation": False,
        },
        "ppo": {
            "num_envs": args.num_envs,
            "rollout_steps": args.rollout_steps,
            "epochs": args.ppo_epochs,
            "minibatches": args.minibatches,
            "learning_rate": args.learning_rate,
            "schedule": "adaptive",
            "desired_kl": args.desired_kl,
            "gamma": args.gamma,
            "lambda": args.lam,
            "clip_ratio": args.clip_ratio,
            "entropy_coef": args.entropy_coef,
            "distribution": "30 independent unsquashed Gaussian std parameters",
            "initial_action_std": 1.0,
            "optimizer": "single Adam over actor+critic+std",
            "max_adaptive_learning_rate": 1.0e-2,
        },
        "action": {
            **action_contract.metadata(),
            "initial_std_source": "H2 from-zero agent.yaml init_noise_std=1.0",
        },
        "critic": {
            "hidden": [512, 256, 128],
            "normalizer": "H2 empirical privileged-observation normalizer, until=1e8",
        },
        "reward": {
            "tracking": "H2-281.5k mapped to X1; root linear velocity reward removed",
            "contact": asdict(contact_reward),
            "contact_curriculum": {
                "initial_scale": CONTACT_REWARD_INITIAL_SCALE,
                "full_scale_iteration": CONTACT_REWARD_FULL_ITERATION,
                "schedule": "linear",
                "reason": (
                    "prevent actual-contact slip from dominating the X1 random-policy "
                    "tracking signal; final H2 weights remain unchanged"
                ),
            },
        },
        "randomization": randomization.to_dict(),
        "backlash_ground": {
            "knee_total_width_deg": [5., 11.],
            "ground_scale": [.1, 1.],
            "explicit_pairs": 22,
        },
        "curriculum": {
            "0_5000": "25% dynamic/reset/sensor; full structural; no push",
            "5000_15000": "linear dynamic/reset/sensor/push ramp to 100%",
            "15000_200000": "full robust randomization and velocity kicks",
        },
        "termination": {
            "source": "H2 281.5k effective env.yaml",
            "height_error_m": .18,
            "turn_heading_error_rad": 1.,
            "turn_yaw_rate_threshold_rad_s": .3,
            "grace_steps": 25,
            "nonfoot_force_N": 40.,
            "joint_acc_limit_rad_s2": 10_000.,
            "nan_detection": True,
        },
    }
    if not (log_dir / "training_contract.json").exists():
        atomic_json(log_dir / "training_contract.json", contract)
        atomic_json(log_dir / "args.json", vars(args))
        atomic_json(log_dir / "randomization.json", randomization.to_dict())
        atomic_json(log_dir / "reward_config.json", asdict(contact_reward))
        atomic_json(log_dir / "motions.json", motion.files)

    columns = (
        "iteration", "wall_h", "sim_steps", "reward", "slip_rms_m_s",
        "contact_reward_scale", "foot_slip_penalty", "foot_slip_penalty_raw",
        "anchor_cost", "anchor_penalty", "anchor_penalty_raw", "term_frac",
        "self_collision_penalty", "nonfoot_ground_penalty",
        "episode_length", "episode_return", "policy_loss", "value_loss",
        "entropy", "kl", "clip_fraction", "grad_norm", "learning_rate",
        "action_std", "action_std_min", "action_std_max",
        "qdes_limit_overflow_rad", "qdes_out_of_range_fraction",
        "track_lost_fraction", "nonfoot_termination_fraction",
        "joint_acc_termination_fraction", "nan_termination_fraction",
        "joint_acc_abs_max_rad_s2",
        "tracking_positive", "joint_acceleration_penalty",
        "termination_penalty", "action_rate_penalty", "joint_limit_penalty",
        "iterations_per_second",
    )
    log_path = log_dir / "train_log.csv"
    if resume is not None:
        reconcile_csv_for_resume(log_path, columns, start_iteration)
    elif not log_path.exists():
        with log_path.open("w", newline="") as stream:
            csv.writer(stream).writerow(columns)

    history = torch.zeros(args.num_envs, HISTORY_LENGTH, RAW_OBS_DIM, device=device)
    filtered_joint_velocity = torch.zeros(args.num_envs, 30, device=device)
    root_height_anchor = env.state()[0][:, 2].clone()
    filter_alpha = 1. - math.exp(-2. * math.pi * 30. * CONTROL_DT)
    env.max_step_reward = 17. * CONTROL_DT
    env.G_max = env.max_step_reward / (1. - args.gamma)

    contact_reward_scale = CONTACT_REWARD_INITIAL_SCALE

    def h2_reward_override(before, after, frame, action, action_previous, terminated, terms):
        effective_slip_penalty = terms["foot_slip_penalty"] * contact_reward_scale
        effective_anchor_penalty = (
            terms["stance_anchor_penalty"] * contact_reward_scale
        )
        value, reward_terms = reward(
            before,
            after,
            frame,
            action,
            action_previous,
            root_height_anchor,
            terminated,
            effective_slip_penalty,
            effective_anchor_penalty,
            terms["joint_reference"],
            env.robot.data.joint_acc[:, env.policy_joint_ids],
        )
        collision_penalty = terms["self_collision_penalty"] + terms["nonfoot_ground_penalty"]
        reward_terms.update(
            self_collision_penalty=terms["self_collision_penalty"],
            nonfoot_ground_penalty=terms["nonfoot_ground_penalty"],
            foot_slip_penalty=effective_slip_penalty,
            foot_slip_penalty_raw=terms["foot_slip_penalty"],
            stance_anchor_penalty=effective_anchor_penalty,
            stance_anchor_penalty_raw=terms["stance_anchor_penalty"],
        )
        return value + collision_penalty, reward_terms

    env.reward_override = h2_reward_override
    with torch.no_grad():
        initial_observation = env.observation()
        filtered_joint_velocity.copy_(initial_observation[:, 30:60])
        initial_observation[:, 30:60] = filtered_joint_velocity
        initial_observation = mdp.add_noise(initial_observation)
        history.copy_(
            initial_observation[:, None].expand(-1, HISTORY_LENGTH, -1)
        )

    t_start = time.time() - wall_offset
    t_log = time.time()
    log_window: dict[str, list[float]] = {
        name: [] for name in columns if name not in ("iteration", "sim_steps")
    }

    def save_checkpoint(iteration: int, named: bool) -> None:
        checkpoint = {
            "contract_version": CONTRACT_VERSION,
            "iteration": iteration,
            "wall_time": time.time() - t_start,
            "sim_steps": sim_steps,
            "args": vars(args),
            "actor": {name: tensor.detach().cpu() for name, tensor in actor.state_dict().items()},
            "pi": {name: tensor.detach().cpu() for name, tensor in actor.state_dict().items()},
            "actor_normalizer": {
                name: tensor.detach().cpu()
                for name, tensor in actor_normalizer.state_dict().items()
            },
            "critic": {name: tensor.detach().cpu() for name, tensor in critic.state_dict().items()},
            "critic_normalizer": {
                name: tensor.detach().cpu()
                for name, tensor in critic_normalizer.state_dict().items()
            },
            "action_std": action_std.detach().cpu(),
            "optimizer": optimizer.state_dict(),
            "learning_rate": current_lr,
            "training_contract": contract,
            "robot": robot_signature(),
            "randomization": randomization.to_dict(),
            "reward_config": asdict(contact_reward),
            "motion_files": motion.files,
            "motion_groups": motion.groups,
            "action_contract": action_contract.metadata(),
            "sampler_state": env.sampler_state(),
            "world_model": None,
            "contact_predictor": None,
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all(),
            "rng_numpy": np.random.get_state(),
            "rng_python": random.getstate(),
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        }
        atomic_torch_save(checkpoint, log_dir / "last.pt")
        if named:
            evaluation = {
                key: checkpoint[key]
                for key in (
                    "contract_version", "iteration", "wall_time", "sim_steps", "args",
                    "actor", "pi", "actor_normalizer", "action_std",
                    "training_contract", "robot",
                    "randomization", "reward_config", "motion_files", "motion_groups",
                    "action_contract", "sampler_state", "world_model",
                    "contact_predictor", "saved_at",
                )
            }
            atomic_torch_save(evaluation, log_dir / f"ckpt_{iteration:06d}.pt")

    print(
        f"X1 H2-TCN PPO from zero: envs={args.num_envs} rollout={args.rollout_steps} "
        f"motions={len(motion.files)} target={args.iterations}",
        flush=True,
    )
    print(
        "Real MuJoCo only; WM=off; contact predictor=off; "
        "knee backlash + 22 ground pairs + H2 slip/anchor reward=on",
        flush=True,
    )

    for iteration_index in range(start_iteration, args.iterations):
        iteration_begin = time.time()
        env.set_curriculum_iteration(iteration_index)
        contact_reward_scale = min(
            1.,
            CONTACT_REWARD_INITIAL_SCALE
            + (1. - CONTACT_REWARD_INITIAL_SCALE)
            * iteration_index
            / CONTACT_REWARD_FULL_ITERATION,
        )
        rollout = {
            key: []
            for key in (
                "actor_observation", "critic", "raw_action", "mean_action", "old_log_prob",
                "reward", "value", "next_value", "terminated", "done",
            )
        }
        metrics = {
            key: []
            for key in (
                "reward", "slip_sum", "support", "slip_penalty",
                "slip_penalty_raw", "anchor", "anchor_penalty",
                "anchor_penalty_raw", "term", "done", "episode_length",
                "episode_return",
                "self_collision_penalty", "nonfoot_ground_penalty",
                "qdes_limit_overflow", "qdes_out_of_range",
                "track_lost", "nonfoot_termination", "joint_acc_termination",
                "nan_termination", "joint_acc_abs_max",
                "tracking_positive", "joint_acceleration_penalty",
                "termination_penalty", "action_rate_penalty",
                "joint_limit_penalty",
            )
        }

        with torch.no_grad():
            behavior_std = action_std.detach().clamp_min(1.0e-6).clone()
            behavior_log_std = torch.log(behavior_std)

            for _step in range(args.rollout_steps):
                state = env.state()
                frame = env.f.clone()
                context = env.xi.clone()
                reference = motion.h2_tcn_reference(
                    frame, env.default_q, env.reference_target
                )
                bgr_context = env.backlash_ground.context.clone()
                gaps = backlash_state().clone()
                effort = env.dr.effort_scale.clone()
                value_input = critic_input(
                    state, frame, context, reference, bgr_context, gaps, effort
                )
                normalized_critic_observation = critic_normalizer(value_input)
                value = normalized_critic_value(normalized_critic_observation)
                normalized_actor_observation = actor_observation(history, reference)
                mean_action = actor(normalized_actor_observation)
                raw_action = mean_action + behavior_std * torch.randn_like(mean_action)
                action = raw_action
                old_log_prob = gaussian_log_prob(
                    raw_action, mean_action, behavior_log_std
                )
                output = env.step(action)

                after = unflatten_state(output["s1"])
                terms = output["terms"]
                external_reward = output["r"]

                next_frame = output["f"] + 1
                next_context = advance_context(output["xi"], randomization)
                next_reference = motion.h2_tcn_reference(
                    next_frame,
                    env.default_q,
                    output["reference_target_s1"],
                )
                next_gap = output["backlash_state_s1"]
                next_bgr = output["backlash_context"]
                next_effort = output["effort_scale"]
                next_critic_input = critic_input(
                    after,
                    next_frame,
                    next_context,
                    next_reference,
                    next_bgr,
                    next_gap,
                    next_effort,
                )
                next_value = normalized_critic_value(
                    normalize_critic_without_update(next_critic_input)
                )

                rollout["actor_observation"].append(
                    normalized_actor_observation.clone()
                )
                rollout["critic"].append(
                    normalized_critic_observation.to(torch.bfloat16)
                )
                rollout["raw_action"].append(raw_action)
                rollout["mean_action"].append(mean_action)
                rollout["old_log_prob"].append(old_log_prob)
                rollout["reward"].append(external_reward)
                rollout["value"].append(value)
                rollout["next_value"].append(next_value)
                rollout["terminated"].append(output["term"])
                rollout["done"].append(output["done"])

                metrics["reward"].append(external_reward.mean())
                metrics["slip_sum"].append(2. * terms["foot_slip_sq"].sum())
                metrics["support"].append(terms["foot_support_count"].sum())
                metrics["slip_penalty"].append(terms["foot_slip_penalty"].mean())
                metrics["slip_penalty_raw"].append(
                    terms["foot_slip_penalty_raw"].mean()
                )
                metrics["anchor"].append(terms["stance_anchor_cost"].mean())
                metrics["anchor_penalty"].append(terms["stance_anchor_penalty"].mean())
                metrics["anchor_penalty_raw"].append(
                    terms["stance_anchor_penalty_raw"].mean()
                )
                metrics["self_collision_penalty"].append(
                    terms["self_collision_penalty"].mean()
                )
                metrics["nonfoot_ground_penalty"].append(
                    terms["nonfoot_ground_penalty"].mean()
                )
                metrics["qdes_limit_overflow"].append(
                    terms["qdes_limit_overflow"].mean()
                )
                metrics["qdes_out_of_range"].append(
                    (terms["qdes_limit_overflow"] > 0.).float().mean()
                )
                metrics["track_lost"].append(
                    terms["track_lost_termination"].float().mean()
                )
                metrics["nonfoot_termination"].append(
                    terms["nonfoot_ground_termination"].float().mean()
                )
                metrics["joint_acc_termination"].append(
                    terms["excessive_joint_acc_termination"].float().mean()
                )
                metrics["nan_termination"].append(
                    terms["nan_termination"].float().mean()
                )
                metrics["joint_acc_abs_max"].append(
                    terms["joint_acceleration_abs_max"].max()
                )
                for name in (
                    "tracking_positive", "joint_acceleration_penalty",
                    "termination_penalty", "action_rate_penalty",
                    "joint_limit_penalty",
                ):
                    metrics[name].append(terms[name].mean())

                metrics["term"].append(output["term"].float().sum())
                metrics["done"].append(output["done"].float().sum())
                if "ep_len" in output:
                    metrics["episode_length"].append(output["ep_len"].mean())
                    metrics["episode_return"].append(output["ep_ret_norm"].mean())

                fresh = env.ep_step == 0
                root_height_anchor[fresh] = env.state()[0][fresh, 2]
                raw_observation = env.observation()
                filtered_joint_velocity[fresh] = raw_observation[fresh, 30:60]
                active = ~fresh
                filtered_joint_velocity[active] += filter_alpha * (
                    raw_observation[active, 30:60] - filtered_joint_velocity[active]
                )
                raw_observation[:, 30:60] = filtered_joint_velocity
                observation = mdp.add_noise(raw_observation)
                shifted = torch.cat((history[:, 1:], observation[:, None]), 1)
                history = torch.where(
                    fresh[:, None, None],
                    observation[:, None].expand_as(history),
                    shifted,
                )

        stacked = {key: torch.stack(value) for key, value in rollout.items()}
        advantages, returns = generalized_advantage_estimate(
            stacked["reward"],
            stacked["value"],
            stacked["next_value"],
            stacked["terminated"],
            stacked["done"],
            args.gamma,
            args.lam,
        )
        advantages = (
            (advantages - advantages.mean())
            / (advantages.std() + 1.0e-8)
        )
        flat = {key: value.flatten(0, 1) for key, value in stacked.items()}
        flat["advantages"] = advantages.flatten()
        flat["returns"] = returns.flatten()
        sample_count = flat["returns"].shape[0]
        minibatch_size = sample_count // args.minibatches
        stats = {key: [] for key in ("policy", "value", "entropy", "kl", "clip", "grad")}

        for _epoch in range(args.ppo_epochs):
            permutation = torch.randperm(sample_count, device=device)
            for minibatch_index in range(args.minibatches):
                begin = minibatch_index * minibatch_size
                end = sample_count if minibatch_index + 1 == args.minibatches else begin + minibatch_size
                indices = permutation[begin:end]

                old_value = flat["value"][indices]
                value_prediction = normalized_critic_value(
                    flat["critic"][indices].float()
                )
                value_clipped = old_value + (value_prediction - old_value).clamp(
                    -args.clip_ratio, args.clip_ratio
                )
                value_error = (value_prediction - flat["returns"][indices]).square()
                clipped_error = (value_clipped - flat["returns"][indices]).square()
                value_loss = torch.maximum(value_error, clipped_error).mean()

                new_mean = actor(flat["actor_observation"][indices].float())
                current_std = action_std.clamp_min(1.0e-6)
                current_log_std = torch.log(current_std)
                with torch.no_grad():
                    approximate_kl = (
                        torch.log(current_std / behavior_std + 1.0e-5)
                        + (
                            behavior_std.square()
                            + (flat["mean_action"][indices] - new_mean).square()
                        ) / (2. * current_std.square())
                        - .5
                    ).sum(-1).mean()
                    if approximate_kl > 2. * args.desired_kl:
                        current_lr = max(
                            args.min_learning_rate, current_lr / 1.5
                        )
                    elif 0. < approximate_kl < .5 * args.desired_kl:
                        current_lr = min(1.0e-2, current_lr * 1.5)

                    for group in optimizer.param_groups:
                        group["lr"] = current_lr

                new_log_prob = gaussian_log_prob(
                    flat["raw_action"][indices], new_mean, current_log_std
                )
                ratio = torch.exp(new_log_prob - flat["old_log_prob"][indices])
                advantage = flat["advantages"][indices]
                surrogate = torch.minimum(
                    ratio * advantage,
                    ratio.clamp(1. - args.clip_ratio, 1. + args.clip_ratio) * advantage,
                )
                entropy = gaussian_entropy(current_log_std)
                surrogate_loss = -surrogate.mean()
                total_loss = (
                    surrogate_loss + value_loss - args.entropy_coef * entropy
                )
                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(
                    trainable_parameters, 1., error_if_nonfinite=True
                )
                optimizer.step()
                with torch.no_grad():
                    action_std.clamp_(min=1.0e-6)

                clip_fraction = ((ratio - 1.).abs() > args.clip_ratio).float().mean()
                stats["policy"].append(float(surrogate_loss.detach()))
                stats["value"].append(float(value_loss.detach()))
                stats["entropy"].append(float(entropy.detach()))
                stats["kl"].append(float(approximate_kl.detach()))
                stats["clip"].append(float(clip_fraction.detach()))
                stats["grad"].append(float(grad_norm.detach()))

        sim_steps += args.num_envs * args.rollout_steps
        slip_rms = math.sqrt(
            float(
                torch.stack(metrics["slip_sum"]).sum()
                / torch.stack(metrics["support"]).sum().clamp_min(1.)
            )
        )
        term_fraction = float(
            torch.stack(metrics["term"]).sum()
            / torch.stack(metrics["done"]).sum().clamp_min(1.)
        )
        iteration_seconds = time.time() - iteration_begin
        values = {
            "wall_h": (time.time() - t_start) / 3600.,
            "reward": float(torch.stack(metrics["reward"]).mean()),
            "contact_reward_scale": contact_reward_scale,
            "slip_rms_m_s": slip_rms,
            "foot_slip_penalty": float(torch.stack(metrics["slip_penalty"]).mean()),
            "foot_slip_penalty_raw": float(
                torch.stack(metrics["slip_penalty_raw"]).mean()
            ),
            "anchor_cost": float(torch.stack(metrics["anchor"]).mean()),
            "anchor_penalty": float(torch.stack(metrics["anchor_penalty"]).mean()),
            "anchor_penalty_raw": float(
                torch.stack(metrics["anchor_penalty_raw"]).mean()
            ),
            "self_collision_penalty": float(
                torch.stack(metrics["self_collision_penalty"]).mean()
            ),
            "nonfoot_ground_penalty": float(
                torch.stack(metrics["nonfoot_ground_penalty"]).mean()
            ),
            "qdes_limit_overflow_rad": float(
                torch.stack(metrics["qdes_limit_overflow"]).mean()
            ),
            "qdes_out_of_range_fraction": float(
                torch.stack(metrics["qdes_out_of_range"]).mean()
            ),
            "track_lost_fraction": float(torch.stack(metrics["track_lost"]).mean()),
            "nonfoot_termination_fraction": float(
                torch.stack(metrics["nonfoot_termination"]).mean()
            ),
            "joint_acc_termination_fraction": float(
                torch.stack(metrics["joint_acc_termination"]).mean()
            ),
            "nan_termination_fraction": float(
                torch.stack(metrics["nan_termination"]).mean()
            ),
            "joint_acc_abs_max_rad_s2": float(
                torch.stack(metrics["joint_acc_abs_max"]).max()
            ),
            "tracking_positive": float(
                torch.stack(metrics["tracking_positive"]).mean()
            ),
            "joint_acceleration_penalty": float(
                torch.stack(metrics["joint_acceleration_penalty"]).mean()
            ),
            "termination_penalty": float(
                torch.stack(metrics["termination_penalty"]).mean()
            ),
            "action_rate_penalty": float(
                torch.stack(metrics["action_rate_penalty"]).mean()
            ),
            "joint_limit_penalty": float(
                torch.stack(metrics["joint_limit_penalty"]).mean()
            ),
            "term_frac": term_fraction,
            "episode_length": (
                float(torch.stack(metrics["episode_length"]).mean())
                if metrics["episode_length"] else 0.
            ),
            "episode_return": (
                float(torch.stack(metrics["episode_return"]).mean())
                if metrics["episode_return"] else 0.
            ),
            "policy_loss": mean(stats["policy"]),
            "value_loss": mean(stats["value"]),
            "entropy": mean(stats["entropy"]),
            "kl": mean(stats["kl"]),
            "clip_fraction": mean(stats["clip"]),
            "grad_norm": mean(stats["grad"]),
            "learning_rate": current_lr,
            "action_std": float(action_std.detach().mean()),
            "action_std_min": float(action_std.detach().min()),
            "action_std_max": float(action_std.detach().max()),
            "iterations_per_second": 1. / max(iteration_seconds, 1.0e-6),
        }
        for key, value in values.items():
            log_window[key].append(value)

        completed = iteration_index + 1
        print(
            f"it {completed}/{args.iterations} | r {values['reward']:.4f} "
            f"slip {slip_rms:.3f}m/s anchor {values['anchor_cost']:.3f} "
            f"contact_scale {contact_reward_scale:.3f} "
            f"term {term_fraction:.3f} "
            f"(track {values['track_lost_fraction']:.3f}, "
            f"contact {values['nonfoot_termination_fraction']:.3f}, "
            f"acc {values['joint_acc_termination_fraction']:.3f}) | "
            f"pi {values['policy_loss']:.4f} "
            f"v {values['value_loss']:.4f} kl {values['kl']:.4g} "
            f"lr {current_lr:.2e} | {values['iterations_per_second']:.3f} it/s",
            flush=True,
        )

        if completed % args.log_every == 0 or completed == args.iterations:
            row = {
                "iteration": completed,
                "sim_steps": sim_steps,
                **{key: mean(value) for key, value in log_window.items()},
            }
            row["wall_h"] = values["wall_h"]
            row["iterations_per_second"] = args.log_every / max(time.time() - t_log, 1.0e-6)
            with log_path.open("a", newline="") as stream:
                csv.DictWriter(stream, fieldnames=columns).writerow(row)

            log_window = {name: [] for name in log_window}
            t_log = time.time()

        should_stop = args.stop_after_iteration == completed
        named = completed % args.ckpt_every == 0 or completed == args.iterations
        if completed % args.last_every == 0 or named or should_stop:
            save_checkpoint(completed, named)

        if should_stop:
            print(f"Requested stop point reached at iteration {completed}", flush=True)
            return


if __name__ == "__main__":
    main()
