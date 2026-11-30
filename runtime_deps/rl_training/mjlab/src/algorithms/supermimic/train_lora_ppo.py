"""Real-MuJoCo PPO fine-tuning of a frozen X1 SuperMimic actor through LoRA."""

from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict, replace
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


PINNED_BASE_SHA256 = "9ab8f0975e699658ba4aada5b3ffa94ef4333275c1225baea274bc826b0e824b"
SOURCE_ITERATION = 120_000
CONTRACT_VERSION_V1 = "x1-supermimic-lora-real-mujoco-ppo-v1"
CONTRACT_VERSION_V2 = "x1-supermimic-lora-real-mujoco-ppo-baseguard-v2"
CONTRACT_VERSION_V3 = "x1-supermimic-lora-real-mujoco-ppo-baseguard-refanchor-v3"


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[5]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base_checkpoint",
        default=str(
            root
            / "rl_training/mjlab/logs/supermimic/"
            "x1_supermimic_v2_instanttrack_contact_fromzero_120k_seed42/ckpt_120000.pt"
        ),
    )
    parser.add_argument("--base_sha256", default=PINNED_BASE_SHA256)
    parser.add_argument("--log_dir", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--iterations", type=int, default=5_000)
    parser.add_argument("--num_envs", type=int, default=4_096)
    parser.add_argument("--validation_envs", type=int, default=256)
    parser.add_argument("--rollout_steps", type=int, default=24)
    parser.add_argument("--hist", type=int, default=10)
    parser.add_argument("--goal_frames", type=int, default=10)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=8.)
    parser.add_argument("--actor_lr", type=float, default=1e-4)
    parser.add_argument("--critic_lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=.99)
    parser.add_argument("--lam", type=float, default=.95)
    parser.add_argument("--clip_ratio", type=float, default=.2)
    parser.add_argument("--entropy_coef", type=float, default=.001)
    parser.add_argument("--ppo_epochs", type=int, default=5)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--desired_kl", type=float, default=.01)
    parser.add_argument("--frozen_actor_anchor_coef", type=float, default=0.)
    parser.add_argument("--max_frozen_raw_delta_rms", type=float, default=0.)
    parser.add_argument(
        "--stance_anchor_mode",
        choices=("actual_contact", "reference_phase"),
        default="actual_contact",
    )
    parser.add_argument("--reference_anchor_ramp_start_iteration", type=int, default=0)
    parser.add_argument("--reference_anchor_ramp_updates", type=int, default=0)
    parser.add_argument("--critic_warmup", type=int, default=25)
    parser.add_argument("--contact_ramp_updates", type=int, default=200)
    parser.add_argument("--initial_action_std", type=float, default=.10)
    parser.add_argument("--min_action_std", type=float, default=.03)
    parser.add_argument("--max_action_std", type=float, default=.20)
    parser.add_argument("--ckpt_every", type=int, default=100)
    parser.add_argument("--last_every", type=int, default=10)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--max_episode_steps", type=int, default=500)
    parser.add_argument("--stop_after_iteration", type=int)
    args = parser.parse_args()

    positive = (
        "iterations", "num_envs", "rollout_steps", "hist", "goal_frames", "rank",
        "alpha", "actor_lr", "critic_lr", "ppo_epochs", "minibatches",
        "contact_ramp_updates", "initial_action_std", "min_action_std",
        "max_action_std", "ckpt_every", "last_every", "log_every", "max_episode_steps",
    )
    for name in positive:
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")

    if not 0 < args.validation_envs < args.num_envs:
        parser.error("--validation_envs must be within (0, num_envs)")
    if args.critic_warmup < 0:
        parser.error("--critic_warmup must be nonnegative")
    if args.reference_anchor_ramp_start_iteration < 0 or args.reference_anchor_ramp_updates < 0:
        parser.error("Reference anchor ramp values must be nonnegative")
    if args.stance_anchor_mode == "reference_phase" and args.reference_anchor_ramp_updates <= 0:
        parser.error("Reference-phase anchor requires --reference_anchor_ramp_updates")
    if args.stance_anchor_mode == "actual_contact" and args.reference_anchor_ramp_updates:
        parser.error("Reference anchor ramp requires --stance_anchor_mode reference_phase")
    if not args.min_action_std <= args.initial_action_std <= args.max_action_std:
        parser.error("initial action std must lie within the configured bounds")
    if args.num_envs - args.validation_envs < args.minibatches:
        parser.error("training worlds must be at least the minibatch count")
    if args.stop_after_iteration is not None and not 0 < args.stop_after_iteration <= args.iterations:
        parser.error("--stop_after_iteration must lie within (0, iterations]")
    anchor_values = (args.frozen_actor_anchor_coef, args.max_frozen_raw_delta_rms)
    if any(not math.isfinite(value) or value < 0 for value in anchor_values):
        parser.error("frozen-actor guard values must be finite and nonnegative")
    if (args.frozen_actor_anchor_coef > 0) != (args.max_frozen_raw_delta_rms > 0):
        parser.error("frozen-actor soft anchor and hard RMS boundary must be enabled together")

    return args


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu() for name, tensor in module.state_dict().items()}


def cpu_tensor_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu() for name, tensor in state.items()}


def atomic_torch_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def write_json(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def mean(values: list[float]) -> float:
    return float(sum(values) / max(len(values), 1))


def optimizer_to(optimizer: torch.optim.Optimizer, device: str) -> None:
    for state in optimizer.state.values():
        for name, value in state.items():
            if isinstance(value, torch.Tensor):
                state[name] = value.to(device)


def main() -> None:
    args = parse_args()
    base_guard_enabled = args.frozen_actor_anchor_coef > 0
    reference_anchor_enabled = args.stance_anchor_mode == "reference_phase"
    contract_version = (
        CONTRACT_VERSION_V3
        if reference_anchor_enabled
        else CONTRACT_VERSION_V2 if base_guard_enabled else CONTRACT_VERSION_V1
    )
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("X1 MuJoCo PPO fine-tuning requires a CUDA GPU")

    base_path = Path(args.base_checkpoint).resolve()
    resume_path = Path(args.resume).resolve() if args.resume else None
    resume = torch.load(resume_path, map_location="cpu", weights_only=False) if resume_path else None
    if base_path.is_file():
        actual_sha = file_sha256(base_path)
        if actual_sha != args.base_sha256:
            raise ValueError(f"Pinned base checkpoint digest mismatch: {actual_sha}")
        base = torch.load(base_path, map_location="cpu", weights_only=False)
    elif resume is not None and "base_pi" in resume:
        actual_sha = resume.get("base_checkpoint_sha256")
        if actual_sha != args.base_sha256:
            raise ValueError("Embedded base actor does not match the pinned checkpoint")
        base = resume["source_contract"]
        base["pi"] = resume["base_pi"]
    else:
        raise FileNotFoundError(base_path)

    required_base = (
        "pi", "iteration", "args", "robot", "randomization", "motion_files",
        "motion_groups", "reward_config", "action_contract", "sampler_state",
    )
    missing = [key for key in required_base if key not in base]
    if missing:
        raise ValueError("Base checkpoint is incomplete: " + ", ".join(missing))
    if int(base["iteration"]) != SOURCE_ITERATION:
        raise ValueError("LoRA contract requires the frozen iteration-120000 actor")
    if base.get("contact_config") or base.get("contact_head"):
        raise ValueError("LoRA source must not contain a contact predictor")
    if args.hist != int(base["args"]["hist"]) or args.goal_frames != int(base["args"]["goal_frames"]):
        raise ValueError("LoRA observation history and goal horizon must match the base actor")

    os.environ["BFM_X1_XML"] = str(Path(base["args"]["robot_xml"]).resolve())
    os.environ["BFM_X1_PD_PROFILE"] = base["robot"]["profile"]

    from src.algorithms.supermimic import networks
    from src.algorithms.supermimic.lora import (
        adapter_parameters,
        adapter_state_dict,
        frozen_base_state_dict,
        frozen_policy_forward,
        inject_decoder_lora,
        load_adapter_state_dict,
        merged_policy,
        state_dict_digest,
    )
    from src.algorithms.supermimic.model_free import (
        contact_reward_scale,
        frozen_actor_anchor_loss,
        gaussian_entropy,
        gaussian_log_prob,
        generalized_advantage_estimate,
    )
    from src.algorithms.supermimic.networks import Critic, Policy
    from src.tasks.supermimic.action_contract import AsymmetricTargetContract
    from src.tasks.supermimic.env import TrackingSim
    from src.tasks.supermimic.kinematics import Kinematics
    from src.tasks.supermimic.mdp import CRITIC_EXTRA, INV_DIM, MDP, OBS_DIM, RewardCfg, normalize_xi, unflatten_state
    from src.tasks.supermimic.motion import GOAL_FRAME_DIM, MotionLib
    from src.tasks.supermimic.randomization import RandomizationCfg, advance_context
    from src.tasks.supermimic.robot import default_joint_pos_list, robot_signature

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
    device = args.device

    signature = robot_signature()
    if signature != base["robot"]:
        raise ValueError("Current X1 XML/PD contract differs from the pinned actor")
    action_contract = AsymmetricTargetContract(base["action_contract"]["path"], device)
    if action_contract.metadata() != base["action_contract"]:
        raise ValueError("Current action-bound file differs from the pinned actor")

    kin = Kinematics(device)
    motion = MotionLib(
        base["motion_files"],
        kin,
        device,
        root_z_offset=float(base["args"].get("motion_z_offset", 0.)),
        groups=base["motion_groups"],
        infer_foot_contacts=True,
    )
    source_reward = RewardCfg.from_dict(base["reward_config"])
    full_reward = replace(
        source_reward,
        foot_slip_mode="actual_contact",
        w_foot_slip=-.8,
        w_foot_spin=0.,
        foot_slip_linear_tail=0.,
        foot_slip_deadzone=.02,
        foot_slip_speed_scale=.20,
        foot_slip_normalize_by_contact_count=True,
        w_stance_anchor_drift=-.5,
        stance_anchor_mode=args.stance_anchor_mode,
        stance_anchor_deadzone=.02,
        stance_anchor_distance_scale=.05,
        stance_anchor_max_normalized_drift=3.,
        w_reference_contact_phase=.75,
    )
    mdp = MDP(
        kin,
        motion,
        torch.tensor(default_joint_pos_list(), device=device),
        full_reward,
        action_contract,
    )
    randomization = RandomizationCfg(**base["randomization"])
    env = TrackingSim(
        args.num_envs,
        motion,
        mdp,
        device=device,
        gamma=args.gamma,
        max_episode_steps=args.max_episode_steps,
        randomization=randomization,
        real_instanttrack_reward=True,
    )
    env.load_sampler_state(base["sampler_state"])

    goal_dim = GOAL_FRAME_DIM * args.goal_frames
    critic_dim = INV_DIM + CRITIC_EXTRA + goal_dim
    policy = Policy(OBS_DIM, goal_dim, hist=args.hist).to(device)
    policy.load_state_dict(base["pi"])
    base_digest = state_dict_digest(base["pi"])
    adapters = inject_decoder_lora(policy, rank=args.rank, alpha=args.alpha)
    if state_dict_digest(frozen_base_state_dict(policy)) != base_digest:
        raise RuntimeError("LoRA injection changed the frozen base actor")
    trainable_policy = adapter_parameters(policy)
    expected_trainable = {id(parameter) for parameter in trainable_policy}
    actual_trainable = {id(parameter) for parameter in policy.parameters() if parameter.requires_grad}
    if actual_trainable != expected_trainable:
        raise RuntimeError("Only LoRA adapter parameters may be trainable")

    log_std = nn.Parameter(torch.full((30,), math.log(args.initial_action_std), device=device))
    critic = Critic(critic_dim).to(device)
    actor_optimizer = torch.optim.Adam(
        [
            {"params": trainable_policy, "lr": args.actor_lr},
            {"params": [log_std], "lr": args.actor_lr},
        ],
        betas=(.9, .95),
    )
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)

    start_iteration = 0
    wall_offset = 0.
    sim_steps = 0
    actor_update_count = 0
    if resume is not None:
        migrating_reference_anchor = bool(
            reference_anchor_enabled
            and resume.get("contract_version") == CONTRACT_VERSION_V2
            and int(resume.get("iteration", -1)) == args.reference_anchor_ramp_start_iteration
        )
        if resume.get("contract_version") != contract_version and not migrating_reference_anchor:
            raise ValueError("Resume checkpoint has a different LoRA training contract")
        if resume.get("base_checkpoint_sha256") != args.base_sha256:
            raise ValueError("Resume checkpoint points to a different frozen actor")
        if int(resume["args"]["iterations"]) != args.iterations:
            raise ValueError("Resume must preserve the absolute target iteration")
        for name in (
            "num_envs", "validation_envs", "rollout_steps", "hist", "goal_frames",
            "rank", "alpha", "critic_warmup", "contact_ramp_updates",
            "last_every", "ckpt_every",
        ):
            if resume["args"][name] != getattr(args, name):
                raise ValueError(f"Resume must preserve --{name}")
        if base_guard_enabled:
            for name in ("frozen_actor_anchor_coef", "max_frozen_raw_delta_rms"):
                if resume["args"].get(name) != getattr(args, name):
                    raise ValueError(f"Resume must preserve --{name}")
        if resume.get("contract_version") == CONTRACT_VERSION_V3:
            for name in (
                "stance_anchor_mode", "reference_anchor_ramp_start_iteration",
                "reference_anchor_ramp_updates",
            ):
                if resume["args"].get(name) != getattr(args, name):
                    raise ValueError(f"Resume must preserve --{name}")

        load_adapter_state_dict(policy, resume["lora"])
        critic.load_state_dict(resume["critic"])
        log_std.data.copy_(resume["log_std"].to(device))
        actor_optimizer.load_state_dict(resume["opt_actor"])
        critic_optimizer.load_state_dict(resume["opt_critic"])
        optimizer_to(actor_optimizer, device)
        optimizer_to(critic_optimizer, device)
        if reference_anchor_enabled:
            for group in actor_optimizer.param_groups:
                group["lr"] = args.actor_lr

        start_iteration = int(resume["iteration"])
        wall_offset = float(resume["wall_time"])
        sim_steps = int(resume["sim_steps"])
        actor_update_count = int(resume["actor_update_count"])
        env.load_sampler_state(resume["sampler_state"])
        torch.set_rng_state(resume["rng_cpu"])
        torch.cuda.set_rng_state_all(resume["rng_cuda"])
        np.random.set_state(resume["rng_numpy"])
        random.setstate(resume["rng_python"])

    if start_iteration >= args.iterations:
        print(f"Target already reached at LoRA iteration {start_iteration}", flush=True)
        return

    log_dir = Path(args.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    if resume is None and (log_dir / "last.pt").exists():
        raise ValueError("Run directory already has last.pt; use --resume")

    training_envs = args.num_envs - args.validation_envs
    contract = {
        "version": contract_version,
        "source_checkpoint": str(base_path),
        "source_sha256": args.base_sha256,
        "source_iteration": SOURCE_ITERATION,
        "actor": {
            "base_frozen": True,
            "architecture": "existing SuperMimic MLP",
            "adapter": "LoRA on all five decoder Linear layers",
            "rank": args.rank,
            "alpha": args.alpha,
            "dropout": 0.,
            "trainable_parameters": sum(parameter.numel() for parameter in trainable_policy) + log_std.numel(),
            "frozen_actor_guard": {
                "enabled": base_guard_enabled,
                "soft_anchor_coefficient": args.frozen_actor_anchor_coef,
                "max_raw_action_delta_rms": args.max_frozen_raw_delta_rms,
                "hard_boundary_action": "rollback actor parameters and Adam state",
            },
        },
        "rollout": {
            "engine": "real MuJoCo/MJWarp only",
            "world_model": False,
            "contact_predictor": False,
            "num_envs": args.num_envs,
            "ppo_envs": training_envs,
            "deterministic_validation_envs": args.validation_envs,
            "steps": args.rollout_steps,
        },
        "reward": asdict(full_reward),
        "reward_curriculum": {
            "critic_only_iterations": args.critic_warmup,
            "contact_ramp_actor_iterations": args.contact_ramp_updates,
            "reference_anchor_ramp_start_iteration": args.reference_anchor_ramp_start_iteration,
            "reference_anchor_ramp_updates": args.reference_anchor_ramp_updates,
            "instanttrack_weight_constant": source_reward.w_instanttrack_contact,
        },
        "reference_contact": motion.contact_contract,
        "ppo": {
            "gamma": args.gamma,
            "lambda": args.lam,
            "clip_ratio": args.clip_ratio,
            "epochs": args.ppo_epochs,
            "minibatches": args.minibatches,
            "desired_kl": args.desired_kl,
            "entropy_coef": args.entropy_coef,
            "actor_lr": args.actor_lr,
            "critic_lr": args.critic_lr,
        },
    }
    if resume is None:
        source_contract = {
            key: base[key]
            for key in (
                "iteration", "args", "robot", "randomization", "motion_files", "motion_groups",
                "reference_contact_contract", "reward_config", "action_contract", "collection",
                "sampler_state",
            )
            if key in base
        }
    else:
        source_contract = resume["source_contract"]

    if not (log_dir / "args.json").exists():
        write_json(log_dir / "args.json", vars(args))
        write_json(log_dir / "training_contract.json", contract)
        write_json(log_dir / "reward_config.json", asdict(full_reward))
        write_json(log_dir / "randomization.json", base["randomization"])
        write_json(log_dir / "reference_contact_contract.json", motion.contact_contract)
        write_json(log_dir / "motions.json", motion.files)

    columns = (
        "iteration", "wall_h", "sim_steps", "contact_scale", "anchor_scale", "actor_updates",
        "pi_loss", "v_loss", "entropy", "kl", "clip_fraction", "pi_gradnorm",
        "sim_rew", "track_rew", "instanttrack_rew", "slip_rms_m_s",
        "foot_slip_penalty", "stance_anchor_normalized_cost", "stance_anchor_penalty",
        "reference_contact_phase_match", "ep_len", "ep_ret_norm", "term_frac",
        "it_per_s", "lr", "raw_std", "action_saturation_fraction",
        "qdes_hard_clamp_fraction", "lora_raw_delta_rms", "val_sim_rew",
        "val_slip_rms_m_s", "val_track_rew", "val_stance_anchor_normalized_cost",
        "val_reference_contact_phase_match", "val_term_frac",
    )
    if base_guard_enabled:
        columns += (
            "frozen_actor_anchor_loss", "effective_actor_lr", "kl_retries",
            "base_guard_rejections",
            "base_guard_iteration_rollbacks",
        )
    log_path = log_dir / "train_log.csv"
    if not log_path.exists():
        with log_path.open("w", newline="") as stream:
            csv.writer(stream).writerow(columns)

    obs_history = torch.zeros(args.num_envs, args.hist, OBS_DIM, device=device)
    t_start = time.time() - wall_offset
    t_window = time.time()
    log_window: dict[str, list[float]] = {name: [] for name in columns if name not in ("iteration", "sim_steps")}
    actor_parameters = trainable_policy + [log_std]

    def critic_input(state, frame, context, goal):
        return torch.cat((mdp.critic_features(state, frame, normalize_xi(context)), goal), -1)

    def reward_at_scale(scale: float, anchor_scale: float) -> RewardCfg:
        return replace(
            full_reward,
            w_foot_slip=full_reward.w_foot_slip * scale,
            w_stance_anchor_drift=full_reward.w_stance_anchor_drift * anchor_scale,
            w_reference_contact_phase=full_reward.w_reference_contact_phase * scale,
        )

    def anchor_reward_scale(iteration_index: int, contact_scale: float) -> float:
        if not reference_anchor_enabled:
            return contact_scale

        progress = iteration_index - args.reference_anchor_ramp_start_iteration + 1
        return min(max(progress / args.reference_anchor_ramp_updates, 0.), 1.)

    def save_checkpoint(iteration: int, save_named: bool) -> None:
        standard_policy = merged_policy(policy)
        merged_state = cpu_state_dict(standard_policy)
        del standard_policy
        payload = {
            "contract_version": contract_version,
            "iteration": iteration,
            "source_iteration": SOURCE_ITERATION,
            "wall_time": time.time() - t_start,
            "sim_steps": sim_steps,
            "actor_update_count": actor_update_count,
            "args": vars(args),
            "pi": merged_state,
            "base_pi": cpu_tensor_dict(base["pi"]),
            "lora": cpu_tensor_dict(adapter_state_dict(policy)),
            "critic": cpu_state_dict(critic),
            "log_std": log_std.detach().cpu(),
            "opt_actor": actor_optimizer.state_dict(),
            "opt_critic": critic_optimizer.state_dict(),
            "frozen_base_digest": base_digest,
            "base_checkpoint": str(base_path),
            "base_checkpoint_sha256": args.base_sha256,
            "source_contract": source_contract,
            "training_contract": contract,
            "robot": signature,
            "randomization": base["randomization"],
            "motion_files": motion.files,
            "motion_groups": motion.groups,
            "reference_contact_contract": motion.contact_contract,
            "reward_config": asdict(full_reward),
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
        atomic_torch_save(payload, log_dir / "last.pt")
        if save_named:
            small_keys = (
                "contract_version", "iteration", "source_iteration", "wall_time", "sim_steps",
                "args", "pi", "log_std", "frozen_base_digest", "base_checkpoint",
                "base_checkpoint_sha256", "training_contract", "robot", "randomization",
                "motion_files", "motion_groups", "reference_contact_contract", "reward_config",
                "action_contract", "sampler_state", "world_model", "contact_predictor", "saved_at",
            )
            atomic_torch_save(
                {key: payload[key] for key in small_keys},
                log_dir / f"ckpt_{iteration:06d}.pt",
            )

    print(
        f"X1 LoRA PPO: source=120000 sha={args.base_sha256[:12]} rank={args.rank} "
        f"trainable={contract['actor']['trainable_parameters']:,}; "
        f"envs={training_envs}+{args.validation_envs}; target={args.iterations}",
        flush=True,
    )
    print(
        "Rollout=real MuJoCo; world_model=off; contact_predictor=off; "
        f"motions={len(motion.files)}; reference_contact={motion.contact_contract['source']}",
        flush=True,
    )

    for iteration_index in range(start_iteration, args.iterations):
        iteration_begin = time.time()
        env.set_curriculum_iteration(SOURCE_ITERATION + iteration_index)
        scale = contact_reward_scale(iteration_index, args.critic_warmup, args.contact_ramp_updates)
        anchor_scale = anchor_reward_scale(iteration_index, scale)
        mdp.cfg = reward_at_scale(scale, anchor_scale)
        rollout: dict[str, list[torch.Tensor]] = {
            key: []
            for key in (
                "obs", "goal", "critic", "raw_action", "old_log_prob", "reward", "value",
                "next_value", "terminated", "done",
            )
        }
        metrics: dict[str, list[torch.Tensor]] = {
            key: []
            for key in (
                "reward", "track", "instanttrack", "slip_sum", "support", "slip_penalty",
                "anchor", "anchor_penalty", "phase", "saturation", "hard_clamp",
                "term", "done", "ep_len", "ep_ret",
            )
        }
        validation_metrics = {
            key: []
            for key in (
                "reward", "track", "slip_sum", "support", "anchor", "phase", "term", "done",
            )
        }

        with torch.no_grad():
            for _step in range(args.rollout_steps):
                state = env.state()
                observation = mdp.add_noise(env.observation(state))
                fresh = env.ep_step == 0
                shifted = torch.cat((obs_history[:, 1:], observation.unsqueeze(1)), 1)
                obs_history = torch.where(
                    fresh[:, None, None], observation[:, None, :].expand_as(obs_history), shifted
                )
                goal = motion.goal(env.f, args.goal_frames)
                policy_mean = policy(obs_history, goal)
                raw_action = policy_mean + torch.exp(log_std) * torch.randn_like(policy_mean)
                raw_action[training_envs:] = policy_mean[training_envs:]
                old_log_prob = gaussian_log_prob(raw_action, policy_mean, log_std)
                action = mdp.policy_action(raw_action)
                value_input = critic_input(state, env.f, env.xi, goal)
                critic.norm.update(value_input[:training_envs])
                value = critic(value_input)
                output = env.step(action)

                next_state = unflatten_state(output["s1"])
                next_frame = output["f"] + 1
                next_context = advance_context(output["xi"], randomization)
                next_goal = motion.goal(next_frame, args.goal_frames)
                next_value = critic(critic_input(next_state, next_frame, next_context, next_goal))

                # PPO log-prob ratios require the exact behavior-policy inputs.
                # Quantizing actor inputs here creates a false KL before any update.
                rollout["obs"].append(obs_history[:training_envs].clone())
                rollout["goal"].append(goal[:training_envs].clone())
                rollout["critic"].append(value_input[:training_envs].to(torch.bfloat16))
                rollout["raw_action"].append(raw_action[:training_envs])
                rollout["old_log_prob"].append(old_log_prob[:training_envs])
                rollout["reward"].append(output["r"][:training_envs])
                rollout["value"].append(value[:training_envs])
                rollout["next_value"].append(next_value[:training_envs])
                rollout["terminated"].append(output["term"][:training_envs])
                rollout["done"].append(output["done"][:training_envs])

                terms = output["terms"]
                train = slice(0, training_envs)
                val = slice(training_envs, args.num_envs)
                metrics["reward"].append(output["r"][train].mean())
                metrics["track"].append(terms["track"][train].mean())
                metrics["instanttrack"].append(terms["instanttrack_contact_reward"][train].mean())
                metrics["slip_sum"].append(2. * terms["foot_slip_sq"][train].sum())
                metrics["support"].append(terms["foot_support_count"][train].sum())
                metrics["slip_penalty"].append(terms["foot_slip_penalty"][train].mean())
                metrics["anchor"].append(terms["stance_anchor_cost"][train].mean())
                metrics["anchor_penalty"].append(terms["stance_anchor_penalty"][train].mean())
                metrics["phase"].append(terms["reference_contact_phase_match"][train].mean())
                metrics["saturation"].append(output["action_saturated"][train].float().mean())
                metrics["hard_clamp"].append(output["qdes_hard_clamp"][train].float().mean())
                metrics["term"].append(output["term"][train].float().sum())
                metrics["done"].append(output["done"][train].float().sum())
                if "ep_len" in output:
                    metrics["ep_len"].append(output["ep_len"].mean())
                    metrics["ep_ret"].append(output["ep_ret_norm"].mean())

                validation_metrics["reward"].append(output["r"][val].mean())
                validation_metrics["track"].append(terms["track"][val].mean())
                validation_metrics["slip_sum"].append(2. * terms["foot_slip_sq"][val].sum())
                validation_metrics["support"].append(terms["foot_support_count"][val].sum())
                validation_metrics["anchor"].append(terms["stance_anchor_cost"][val].mean())
                validation_metrics["phase"].append(
                    terms["reference_contact_phase_match"][val].mean()
                )
                validation_metrics["term"].append(output["term"][val].float().sum())
                validation_metrics["done"].append(output["done"][val].float().sum())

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
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-6)
        flat = {key: value.flatten(0, 1) for key, value in stacked.items()}
        flat["advantages"] = advantages.flatten()
        flat["returns"] = returns.flatten()
        sample_count = flat["returns"].shape[0]
        minibatch_size = sample_count // args.minibatches
        actor_enabled = iteration_index >= args.critic_warmup
        behavior_policy = copy.deepcopy(policy).eval() if actor_enabled else None
        behavior_log_std = log_std.detach().clone()
        ppo_stats = {
            key: []
            for key in (
                "pi_loss", "v_loss", "entropy", "kl", "clip", "grad", "base_anchor",
                "accepted_lr",
            )
        }
        iteration_actor_updates = 0
        kl_retries = 0
        base_guard_rejections = 0
        base_guard_iteration_rollbacks = 0
        iteration_actor_count_before = actor_update_count
        iteration_actor_snapshot = (
            [parameter.detach().clone() for parameter in actor_parameters]
            if actor_enabled and base_guard_enabled
            else None
        )
        iteration_optimizer_snapshot = (
            copy.deepcopy(actor_optimizer.state_dict())
            if actor_enabled and base_guard_enabled
            else None
        )

        for _epoch in range(args.ppo_epochs):
            permutation = torch.randperm(sample_count, device=device)
            epoch_kl = []
            for minibatch_index in range(args.minibatches):
                begin = minibatch_index * minibatch_size
                end = sample_count if minibatch_index + 1 == args.minibatches else begin + minibatch_size
                indices = permutation[begin:end]

                value_prediction = critic(flat["critic"][indices].float())
                value_loss = .5 * (value_prediction - flat["returns"][indices]).square().mean()
                critic_optimizer.zero_grad(set_to_none=True)
                value_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1., error_if_nonfinite=True)
                critic_optimizer.step()
                ppo_stats["v_loss"].append(float(value_loss.detach()))

                if actor_enabled:
                    parameter_snapshot = [parameter.detach().clone() for parameter in actor_parameters]
                    optimizer_snapshot = copy.deepcopy(actor_optimizer.state_dict())
                    trial_lr = args.actor_lr
                    accepted = False
                    for _attempt in range(16):
                        with torch.no_grad():
                            for parameter, snapshot in zip(actor_parameters, parameter_snapshot):
                                parameter.copy_(snapshot)

                        actor_optimizer.load_state_dict(optimizer_snapshot)
                        optimizer_to(actor_optimizer, device)
                        for group in actor_optimizer.param_groups:
                            group["lr"] = trial_lr

                        with torch.no_grad():
                            behavior_mean = behavior_policy(
                                flat["obs"][indices].float(), flat["goal"][indices].float()
                            )
                            behavior_log_prob = gaussian_log_prob(
                                flat["raw_action"][indices], behavior_mean, behavior_log_std
                            )
                            frozen_mean = (
                                frozen_policy_forward(
                                    policy,
                                    flat["obs"][indices].float(),
                                    flat["goal"][indices].float(),
                                )
                                if base_guard_enabled
                                else None
                            )

                        new_mean = policy(
                            flat["obs"][indices].float(), flat["goal"][indices].float()
                        )
                        new_log_prob = gaussian_log_prob(
                            flat["raw_action"][indices], new_mean, log_std
                        )
                        log_ratio = new_log_prob - behavior_log_prob
                        ratio = torch.exp(log_ratio)
                        advantage = flat["advantages"][indices]
                        unclipped = ratio * advantage
                        clipped = ratio.clamp(
                            1. - args.clip_ratio, 1. + args.clip_ratio
                        ) * advantage
                        entropy = gaussian_entropy(log_std).mean()
                        base_anchor_loss = (
                            frozen_actor_anchor_loss(
                                new_mean,
                                frozen_mean,
                                args.max_frozen_raw_delta_rms,
                            )
                            if base_guard_enabled
                            else new_mean.new_zeros(())
                        )
                        policy_loss = (
                            -torch.minimum(unclipped, clipped).mean()
                            - args.entropy_coef * entropy
                            + args.frozen_actor_anchor_coef * base_anchor_loss
                        )
                        actor_optimizer.zero_grad(set_to_none=True)
                        policy_loss.backward()
                        grad_norm = nn.utils.clip_grad_norm_(
                            actor_parameters, 1., error_if_nonfinite=True
                        )
                        actor_optimizer.step()
                        with torch.no_grad():
                            log_std.clamp_(
                                math.log(args.min_action_std), math.log(args.max_action_std)
                            )
                            post_mean = policy(
                                flat["obs"][indices].float(), flat["goal"][indices].float()
                            )
                            approximate_kl = (
                                log_std - behavior_log_std
                                + (
                                    torch.exp(2. * behavior_log_std)
                                    + (behavior_mean - post_mean).square()
                                ) / (2. * torch.exp(2. * log_std))
                                - .5
                            ).sum(-1).mean()
                            post_base_delta_rms = (
                                (post_mean - frozen_mean).square().mean().sqrt()
                                if base_guard_enabled
                                else post_mean.new_zeros(())
                            )

                        local_kl_ok = float(approximate_kl) <= 3. * args.desired_kl
                        base_guard_ok = (
                            not base_guard_enabled
                            or float(post_base_delta_rms) <= args.max_frozen_raw_delta_rms
                        )
                        if local_kl_ok and base_guard_ok:
                            accepted = True
                            break

                        if not base_guard_ok:
                            base_guard_rejections += 1
                        if not local_kl_ok:
                            kl_retries += 1

                        trial_lr = max(trial_lr * .5, 1e-8)

                    if not accepted:
                        with torch.no_grad():
                            for parameter, snapshot in zip(actor_parameters, parameter_snapshot):
                                parameter.copy_(snapshot)

                        actor_optimizer.load_state_dict(optimizer_snapshot)
                        optimizer_to(actor_optimizer, device)
                        for group in actor_optimizer.param_groups:
                            group["lr"] = args.actor_lr

                        epoch_kl.append(float(approximate_kl))
                        ppo_stats["kl"].append(float(approximate_kl))
                        break

                    accepted_lr = trial_lr
                    for group in actor_optimizer.param_groups:
                        group["lr"] = args.actor_lr

                    clip_fraction = ((ratio - 1.).abs() > args.clip_ratio).float().mean()
                    ppo_stats["pi_loss"].append(float(policy_loss.detach()))
                    ppo_stats["entropy"].append(float(entropy.detach()))
                    ppo_stats["kl"].append(float(approximate_kl.detach()))
                    ppo_stats["clip"].append(float(clip_fraction.detach()))
                    ppo_stats["grad"].append(float(grad_norm.detach()))
                    ppo_stats["base_anchor"].append(float(base_anchor_loss.detach()))
                    ppo_stats["accepted_lr"].append(float(accepted_lr))
                    epoch_kl.append(float(approximate_kl.detach()))
                    iteration_actor_updates += 1
                    actor_update_count += 1

            if actor_enabled and mean(epoch_kl) > 1.5 * args.desired_kl:
                break

        del behavior_policy

        sim_steps += args.num_envs * args.rollout_steps
        with torch.no_grad():
            probe_count = min(4096 if base_guard_enabled else 256, sample_count)
            probe_indices = torch.linspace(
                0, sample_count - 1, probe_count, device=device
            ).long()
            adapted = policy(
                flat["obs"][probe_indices].float(),
                flat["goal"][probe_indices].float(),
            )
            frozen = frozen_policy_forward(
                policy,
                flat["obs"][probe_indices].float(),
                flat["goal"][probe_indices].float(),
            )
            delta_rms = (adapted - frozen).square().mean().sqrt().item()
            if base_guard_enabled and delta_rms > args.max_frozen_raw_delta_rms:
                for parameter, snapshot in zip(
                    actor_parameters, iteration_actor_snapshot, strict=True
                ):
                    parameter.copy_(snapshot)

                actor_optimizer.load_state_dict(iteration_optimizer_snapshot)
                optimizer_to(actor_optimizer, device)
                actor_update_count = iteration_actor_count_before
                iteration_actor_updates = 0
                base_guard_iteration_rollbacks = 1
                adapted = policy(
                    flat["obs"][probe_indices].float(),
                    flat["goal"][probe_indices].float(),
                )
                delta_rms = (adapted - frozen).square().mean().sqrt().item()

        slip_rms = math.sqrt(
            float(torch.stack(metrics["slip_sum"]).sum() / torch.stack(metrics["support"]).sum().clamp_min(1.))
        )
        validation_slip_rms = math.sqrt(
            float(
                torch.stack(validation_metrics["slip_sum"]).sum()
                / torch.stack(validation_metrics["support"]).sum().clamp_min(1.)
            )
        )
        term_fraction = float(
            torch.stack(metrics["term"]).sum() / torch.stack(metrics["done"]).sum().clamp_min(1.)
        )
        validation_term_fraction = float(
            torch.stack(validation_metrics["term"]).sum()
            / torch.stack(validation_metrics["done"]).sum().clamp_min(1.)
        )
        iteration_seconds = time.time() - iteration_begin
        values = {
            "wall_h": (time.time() - t_start) / 3600.,
            "contact_scale": scale,
            "anchor_scale": anchor_scale,
            "actor_updates": float(iteration_actor_updates),
            "pi_loss": mean(ppo_stats["pi_loss"]),
            "v_loss": mean(ppo_stats["v_loss"]),
            "entropy": mean(ppo_stats["entropy"]),
            "kl": mean(ppo_stats["kl"]),
            "clip_fraction": mean(ppo_stats["clip"]),
            "pi_gradnorm": mean(ppo_stats["grad"]),
            "sim_rew": float(torch.stack(metrics["reward"]).mean()),
            "track_rew": float(torch.stack(metrics["track"]).mean()),
            "instanttrack_rew": float(torch.stack(metrics["instanttrack"]).mean()),
            "slip_rms_m_s": slip_rms,
            "foot_slip_penalty": float(torch.stack(metrics["slip_penalty"]).mean()),
            "stance_anchor_normalized_cost": float(torch.stack(metrics["anchor"]).mean()),
            "stance_anchor_penalty": float(torch.stack(metrics["anchor_penalty"]).mean()),
            "reference_contact_phase_match": float(torch.stack(metrics["phase"]).mean()),
            "ep_len": float(torch.stack(metrics["ep_len"]).mean()) if metrics["ep_len"] else 0.,
            "ep_ret_norm": float(torch.stack(metrics["ep_ret"]).mean()) if metrics["ep_ret"] else 0.,
            "term_frac": term_fraction,
            "it_per_s": 1. / max(iteration_seconds, 1e-6),
            "lr": float(actor_optimizer.param_groups[0]["lr"]),
            "raw_std": float(torch.exp(log_std).mean().detach()),
            "action_saturation_fraction": float(torch.stack(metrics["saturation"]).mean()),
            "qdes_hard_clamp_fraction": float(torch.stack(metrics["hard_clamp"]).mean()),
            "lora_raw_delta_rms": delta_rms,
            "val_sim_rew": float(torch.stack(validation_metrics["reward"]).mean()),
            "val_slip_rms_m_s": validation_slip_rms,
            "val_track_rew": float(torch.stack(validation_metrics["track"]).mean()),
            "val_stance_anchor_normalized_cost": float(
                torch.stack(validation_metrics["anchor"]).mean()
            ),
            "val_reference_contact_phase_match": float(
                torch.stack(validation_metrics["phase"]).mean()
            ),
            "val_term_frac": validation_term_fraction,
        }
        if base_guard_enabled:
            values.update(
                frozen_actor_anchor_loss=mean(ppo_stats["base_anchor"]),
                effective_actor_lr=mean(ppo_stats["accepted_lr"]),
                kl_retries=float(kl_retries),
                base_guard_rejections=float(base_guard_rejections),
                base_guard_iteration_rollbacks=float(base_guard_iteration_rollbacks),
            )

        for key, value in values.items():
            log_window[key].append(value)

        completed_iteration = iteration_index + 1
        print(
            f"it {completed_iteration}/{args.iterations} | {values['wall_h']:.3f} h | "
            f"real_r {values['sim_rew']:.4f} slip {slip_rms:.3f} m/s "
            f"anchor {values['stance_anchor_normalized_cost']:.3f} phase {values['reference_contact_phase_match']:.3f} | "
            f"pi {values['pi_loss']:.4f} v {values['v_loss']:.4f} kl {values['kl']:.4g} "
            f"LoRA_delta {delta_rms:.4f}"
            f"{' kl_retries '+str(kl_retries)+' guard_rejects '+str(base_guard_rejections) if base_guard_enabled else ''} | "
            f"{values['it_per_s']:.3f} it/s",
            flush=True,
        )

        if completed_iteration % args.log_every == 0 or completed_iteration == args.iterations:
            row = {
                "iteration": completed_iteration,
                "sim_steps": sim_steps,
                **{key: mean(value) for key, value in log_window.items()},
            }
            row["wall_h"] = values["wall_h"]
            row["it_per_s"] = args.log_every / max(time.time() - t_window, 1e-6)
            with log_path.open("a", newline="") as stream:
                csv.DictWriter(stream, fieldnames=columns).writerow(row)
            log_window = {name: [] for name in log_window}
            t_window = time.time()

        should_stop = args.stop_after_iteration == completed_iteration
        save_named = (
            completed_iteration % args.ckpt_every == 0
            or completed_iteration == args.iterations
        )
        if (
            completed_iteration % args.last_every == 0
            or save_named
            or should_stop
        ):
            save_checkpoint(completed_iteration, save_named=save_named)

        if should_stop:
            print(f"Requested stop point reached at LoRA iteration {completed_iteration}", flush=True)
            return


if __name__ == "__main__":
    main()
