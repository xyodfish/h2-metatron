"""Evaluate the aligned H2 world model on the exact Metatron rollout distribution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch

from .asset_audit import resolve_asset_root
from .mjlab_runtime import H2MetatronMJLabRuntime
from .model import MetatronStudent
from .world_model import H2WorldModel


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT = REPOSITORY_ROOT / "config" / "contract.json"


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> float:
    selected = value[mask]
    return float(selected.mean()) if selected.numel() else float("nan")


def _summarize(
    runtime: H2MetatronMJLabRuntime,
    world_model: H2WorldModel,
    prediction: tuple[torch.Tensor, ...],
    target: tuple[torch.Tensor, ...],
    mask: torch.Tensor,
    transition: dict[str, torch.Tensor],
    next_transition: dict[str, torch.Tensor],
) -> dict[str, float]:
    error = world_model.state_error(prediction, target)
    predicted_bodies = runtime.kinematics.forward(*prediction[:6])[0][
        :, : int(runtime.recipe["tracked_body_count"])
    ]
    target_bodies = runtime.kinematics.forward(*target[:6])[0][
        :, : int(runtime.recipe["tracked_body_count"])
    ]
    body_error = (predicted_bodies - target_bodies).norm(dim=-1).mean(dim=-1)
    frame = transition["f"] + 1
    predicted_observation = runtime.mdp.obs(
        prediction,
        transition["a"],
        transition["xi"],
        frame,
        runtime.env.dr.imu_mount_rotation,
    )
    target_observation = runtime.mdp.obs(
        target,
        transition["a"],
        transition["xi"],
        frame,
        runtime.env.dr.imu_mount_rotation,
    )
    observation_error = predicted_observation - target_observation
    next_target_observation = runtime.mdp.obs(
        target,
        next_transition["a_prev"],
        next_transition["xi"],
        next_transition["f"],
        runtime.env.dr.imu_mount_rotation,
    )
    next_predicted_observation = runtime.mdp.obs(
        prediction,
        next_transition["a_prev"],
        next_transition["xi"],
        next_transition["f"],
        runtime.env.dr.imu_mount_rotation,
    )
    sampled_noise = (
        next_transition["teacher_history"][:, -1] - next_target_observation
    )
    predicted_history = next_transition["teacher_history"].clone()
    predicted_history[:, -1] = next_predicted_observation + sampled_noise
    predicted_teacher_action = runtime.teacher(
        predicted_history,
        next_transition["teacher_goal"],
    )
    teacher_action_error = (
        predicted_teacher_action - next_transition["teacher_raw_action"]
    ).square().mean(dim=-1).sqrt()
    return {
        "active_transitions": int(mask.sum()),
        "root_position_m": _masked_mean(error[:, :3].norm(dim=-1), mask),
        "root_rotation_rad": _masked_mean(error[:, 3:6].norm(dim=-1), mask),
        "joint_position_rms_rad": _masked_mean(
            error[:, 12:43].square().mean(dim=-1).sqrt(), mask
        ),
        "joint_velocity_rms_rad_s": _masked_mean(
            error[:, 43:74].square().mean(dim=-1).sqrt(), mask
        ),
        "tracked_body_position_m": _masked_mean(body_error, mask),
        "teacher_observation_rms": _masked_mean(
            observation_error.square().mean(dim=-1).sqrt(), mask
        ),
        "teacher_raw_action_rms": _masked_mean(teacher_action_error, mask),
    }


@torch.no_grad()
def run(args: argparse.Namespace) -> dict[str, Any]:
    asset_root = resolve_asset_root(args.asset_root)
    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    candidate = contract["world_model_candidate"]
    checkpoint_path = (
        args.world_model_checkpoint
        if args.world_model_checkpoint is not None
        else asset_root / candidate["path"]
    )
    checkpoint_sha256 = (
        args.world_model_sha256
        if args.world_model_sha256 is not None
        else candidate["sha256"]
    )
    torch.manual_seed(args.seed)
    model = MetatronStudent().to(args.device)
    runtime = H2MetatronMJLabRuntime(
        model,
        num_envs=args.num_envs,
        device=args.device,
        seed=args.seed,
        asset_root=asset_root,
        contract_path=args.contract,
    )
    world_model = H2WorldModel(
        runtime,
        checkpoint_path,
        checkpoint_sha256,
    )
    transitions: list[dict[str, torch.Tensor]] = []
    simulation_seconds: list[float] = []
    for _ in range(args.real_steps):
        _, metrics, transition = runtime.collect_step_with_transition(
            profile_timing=True
        )
        transitions.append(transition)
        simulation_seconds.append(metrics["simulation_seconds"])

    from src.tasks.supermimic.mdp import unflatten_state

    horizons: dict[str, dict[str, float]] = {}
    for horizon in args.horizons:
        summaries: list[dict[str, float]] = []
        for start in range(args.real_steps - horizon):
            state = unflatten_state(transitions[start]["s"])
            active = torch.ones(args.num_envs, dtype=torch.bool, device=runtime.device)
            for offset in range(horizon):
                transition = transitions[start + offset]
                state = world_model.step(
                    state,
                    transition["qdes"],
                    transition["xi"],
                )
                if offset + 1 < horizon:
                    active &= ~transition["done"].bool()

            target_transition = transitions[start + horizon - 1]
            target = unflatten_state(target_transition["s1"])
            active &= ~target_transition["done"].bool()
            summaries.append(
                _summarize(
                    runtime,
                    world_model,
                    state,
                    target,
                    active,
                    target_transition,
                    transitions[start + horizon],
                )
            )

        total = sum(item["active_transitions"] for item in summaries)
        horizons[str(horizon)] = {
            name: (
                total
                if name == "active_transitions"
                else sum(item[name] * item["active_transitions"] for item in summaries)
                / max(total, 1)
            )
            for name in summaries[0]
        }

    benchmark_state = unflatten_state(transitions[0]["s"])
    benchmark_action = transitions[0]["qdes"]
    for _ in range(10):
        world_model.step(
            benchmark_state,
            benchmark_action,
            transitions[0]["xi"],
        )

    torch.cuda.synchronize(runtime.device)
    started = time.perf_counter()
    for _ in range(args.benchmark_steps):
        world_model.step(
            benchmark_state,
            benchmark_action,
            transitions[0]["xi"],
        )

    torch.cuda.synchronize(runtime.device)
    world_model_step_seconds = (
        time.perf_counter() - started
    ) / args.benchmark_steps
    real_simulation_step_seconds = sum(simulation_seconds) / len(simulation_seconds)
    # H2 engineering tolerances for anchored imagination (not policy accuracy).
    limits = {"tracked_body_position_m": 0.02, "joint_position_rms_rad": 0.035,
              "teacher_raw_action_rms": 0.15}
    passed = all(str(h) in horizons and horizons[str(h)]["active_transitions"] > 0
                 and all(horizons[str(h)][key] <= limit for key, limit in limits.items())
                 for h in (1, 2, 4))
    report = {
        "schema": "xee.h2-metatron.p4-world-model-gate.v1",
        "scope": "existing aligned WM on exact Metatron real-rollout distribution",
        "num_envs": args.num_envs,
        "real_steps": args.real_steps,
        "world_model_checkpoint": str(world_model.checkpoint_path),
        "world_model_sha256": world_model.checkpoint_sha256,
        "source_validation_metrics": world_model.validation_metrics,
        "metatron_distribution_metrics": horizons,
        "timing": {
            "real_simulation_step_seconds": real_simulation_step_seconds,
            "world_model_step_seconds": world_model_step_seconds,
            "dynamics_speedup": real_simulation_step_seconds
            / world_model_step_seconds,
        },
        "seed": args.seed,
        "limits": limits,
        "decision": "qualified_wm4" if passed else "not_qualified_wm4",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--real-steps", type=int, default=12)
    parser.add_argument("--horizons", type=int, nargs="+", default=(1, 2, 4, 7))
    parser.add_argument("--benchmark-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--asset-root", type=Path, default=None)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--world-model-checkpoint", type=Path, default=None)
    parser.add_argument("--world-model-sha256", default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "artifacts/p4/world_model_gate.json",
    )
    args = parser.parse_args()
    if args.num_envs <= 0 or args.real_steps <= 0 or args.benchmark_steps <= 0:
        raise ValueError("environment and step counts must be positive")

    if not args.horizons or min(args.horizons) <= 0:
        raise ValueError("horizons must be positive")

    if max(args.horizons) > args.real_steps:
        raise ValueError("largest horizon cannot exceed real_steps")

    print(json.dumps(run(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
