"""Fit an H2 world model on exact Metatron transitions and randomization context."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch

from .asset_audit import resolve_asset_root, sha256
from .mjlab_runtime import H2MetatronMJLabRuntime
from .model import MetatronStudent
from .world_model import H2WorldModel


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT = REPOSITORY_ROOT / "config" / "contract.json"
WINDOW = 8


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _atomic_json(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


class TransitionBuffer:
    def __init__(self, steps: int, envs: int, state_dim: int, xi_dim: int, device: torch.device) -> None:
        self.steps = steps
        self.envs = envs
        self.state = torch.zeros(steps, envs, state_dim, device=device)
        self.next_state = torch.zeros_like(self.state)
        self.q_des = torch.zeros(steps, envs, 31, device=device)
        self.xi = torch.zeros(steps, envs, xi_dim, device=device)
        self.done = torch.zeros(steps, envs, dtype=torch.bool, device=device)
        self.pointer = 0
        self.size = 0

    def add(self, transition: dict[str, torch.Tensor]) -> None:
        self.state[self.pointer].copy_(transition["s"])
        self.next_state[self.pointer].copy_(transition["s1"])
        self.q_des[self.pointer].copy_(transition["qdes"])
        self.xi[self.pointer].copy_(transition["xi"])
        self.done[self.pointer].copy_(transition["done"].bool())
        self.pointer = (self.pointer + 1) % self.steps
        self.size = min(self.size + 1, self.steps)

    def sample(self, batch: int) -> dict[str, torch.Tensor]:
        maximum_age = self.size - WINDOW + 1
        if maximum_age <= 0:
            raise ValueError("replay does not contain a complete world-model window")

        device = self.state.device
        age = torch.randint(maximum_age, (batch,), device=device)
        env = torch.randint(self.envs, (batch,), device=device)
        ages = age[:, None] + torch.arange(WINDOW, device=device)
        rows = (self.pointer - self.size + ages) % self.steps
        envs = env[:, None].expand_as(rows)
        done = self.done[rows, envs]
        mask = torch.cumprod(
            torch.cat(
                (
                    torch.ones(batch, 1, device=device),
                    (~done[:, :-1]).float(),
                ),
                dim=1,
            ),
            dim=1,
        )
        return {
            "state": self.state[rows, envs],
            "next_state": self.next_state[rows, envs],
            "q_des": self.q_des[rows, envs],
            "xi": self.xi[rows, envs],
            "mask": mask,
        }


def _reset_normalizers(model: torch.nn.Module) -> None:
    for normalizer in (model.in_norm, model.out_norm):
        normalizer.mean.zero_()
        normalizer.var.fill_(1.0)
        normalizer.count.zero_()


def _rollout(model: H2WorldModel, sample: dict[str, torch.Tensor]) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    from src.tasks.supermimic.mdp import unflatten_state
    from src.tasks.supermimic.randomization import normalize_xi

    state = unflatten_state(sample["state"][:, 0])
    predictions: list[tuple[torch.Tensor, ...]] = []
    for step in range(WINDOW):
        state = model.model.step(
            state,
            sample["q_des"][:, step],
            normalize_xi(sample["xi"][:, step]),
        )
        predictions.append(state)

    stacked = tuple(
        torch.stack([prediction[index] for prediction in predictions], dim=1)
        for index in range(len(state))
    )
    return stacked, unflatten_state(sample["next_state"])


def _loss(model: H2WorldModel, prediction: tuple[torch.Tensor, ...], target: tuple[torch.Tensor, ...], mask: torch.Tensor) -> torch.Tensor:
    error = model.state_error(prediction, target)
    floor = error.new_tensor(
        [3.0e-3] * 3
        + [5.0e-3] * 3
        + [2.0e-2] * 3
        + [5.0e-2] * 3
        + [3.0e-3] * 31
        + [5.0e-2] * 31
    )
    scale = torch.maximum(model.model.out_norm.std(), floor)
    per_step = (error / scale).square().mean(dim=-1)
    return (per_step * mask).sum() / mask.sum().clamp_min(1.0)


@torch.no_grad()
def _metrics(model: H2WorldModel, sample: dict[str, torch.Tensor]) -> dict[str, float]:
    prediction, target = _rollout(model, sample)
    error = model.state_error(prediction, target)
    mask = sample["mask"].bool()
    last = mask.sum(dim=1).long().clamp(min=1) - 1
    selected = error[torch.arange(error.shape[0], device=error.device), last]
    one = error[:, 0]

    def values(prefix: str, value: torch.Tensor) -> dict[str, float]:
        return {
            f"{prefix}_root_position_m": float(value[:, :3].norm(dim=-1).mean()),
            f"{prefix}_root_rotation_rad": float(value[:, 3:6].norm(dim=-1).mean()),
            f"{prefix}_joint_position_rms_rad": float(
                value[:, 12:43].square().mean(dim=-1).sqrt().mean()
            ),
            f"{prefix}_joint_velocity_rms_rad_s": float(
                value[:, 43:74].square().mean(dim=-1).sqrt().mean()
            ),
        }

    result = {"normalized_window_loss": float(_loss(model, prediction, target, sample["mask"]))}
    result.update(values("one_step", one))
    result.update(values("last_valid_step", selected))
    result["active_validation_transitions"] = int(mask.sum())
    return result


def run(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    asset_root = resolve_asset_root(args.asset_root)
    fixed_contract = json.loads(args.contract.read_text(encoding="utf-8"))
    candidate = fixed_contract["world_model_candidate"]
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    student = MetatronStudent().to(args.device)
    runtime = H2MetatronMJLabRuntime(
        student,
        num_envs=args.num_envs,
        device=args.device,
        seed=args.seed,
        asset_root=asset_root,
        contract_path=args.contract,
    )
    world_model = H2WorldModel(
        runtime,
        asset_root / candidate["path"],
        candidate["sha256"],
    )
    from src.algorithms.supermimic import networks
    from src.tasks.supermimic.mdp import INV_DIM, STATE_DIM
    from src.tasks.supermimic.randomization import normalize_xi

    networks.AMP_DTYPE = torch.bfloat16
    world_model.model.requires_grad_(True)
    _reset_normalizers(world_model.model)
    context_start = int(INV_DIM + 31)
    world_model.model.net[0].weight.data[:, context_start:].zero_()
    optimizer = torch.optim.Adam(world_model.model.parameters(), lr=args.learning_rate)
    buffer = TransitionBuffer(
        args.buffer_steps,
        args.num_envs,
        int(STATE_DIM),
        int(runtime.env.xi.shape[-1]),
        runtime.device,
    )
    contract = {
        "schema": "xee.h2-metatron.world-model-contract.v1",
        "source_checkpoint": str(world_model.checkpoint_path),
        "source_checkpoint_sha256": world_model.checkpoint_sha256,
        "metatron_contract_sha256": sha256(args.contract),
        "state": "p3_R9_v3_w3_q31_qd31",
        "action": "exact executed physical q_des31 radians",
        "context": "normalize_xi(exact Metatron domain randomization context)",
        "window": WINDOW,
        "normalizer_warmup_steps": args.normalizer_warmup_steps,
        "context_columns_zero_initialized": True,
        "num_envs": args.num_envs,
        "seed": args.seed,
    }
    _atomic_json(contract, run_dir / "run_contract.json")
    status: dict[str, Any] = {}
    for iteration in range(1, args.iterations + 1):
        started = time.perf_counter()
        _, _, transition = runtime.collect_step_with_transition()
        buffer.add(transition)
        if iteration <= args.normalizer_warmup_steps:
            from src.tasks.supermimic.mdp import unflatten_state

            state = unflatten_state(transition["s"])
            next_state = unflatten_state(transition["s1"])
            context = normalize_xi(transition["xi"])
            world_model.model.in_norm.update(
                world_model.model.inputs(state, transition["qdes"], context)
            )
            world_model.model.out_norm.update(world_model.model.targets(state, next_state))

        training_loss = float("nan")
        if iteration > args.normalizer_warmup_steps and buffer.size >= WINDOW:
            losses = []
            world_model.model.train()
            for _ in range(args.batches_per_iteration):
                sample = buffer.sample(args.batch_size)
                prediction, target = _rollout(world_model, sample)
                loss = _loss(world_model, prediction, target, sample["mask"])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(world_model.model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach()))

            training_loss = sum(losses) / len(losses)

        validation: dict[str, float] = {}
        if iteration > args.normalizer_warmup_steps and iteration % args.validation_interval == 0:
            world_model.model.eval()
            validation = _metrics(world_model, buffer.sample(args.validation_batch))

        status = {
            "schema": "xee.h2-metatron.world-model-status.v1",
            "state": "training",
            "iteration": iteration,
            "target_iterations": args.iterations,
            "training_loss": training_loss,
            "validation": validation,
            "seconds_this_iteration": time.perf_counter() - started,
        }
        _atomic_json(status, run_dir / "status.json")
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(status, ensure_ascii=False) + "\n")

        if iteration % args.save_interval == 0 or iteration == args.iterations:
            _atomic_save(
                {
                    "schema": "xee.h2-metatron.world-model.v1",
                    "iteration": iteration,
                    "world_model_state_dict": world_model.model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "metrics": validation,
                    "contract": contract,
                },
                run_dir / f"world_model_{iteration:06d}.pt",
            )

        if validation or iteration % 25 == 0:
            print(json.dumps(status, ensure_ascii=False), flush=True)

    status["state"] = "complete"
    _atomic_json(status, run_dir / "status.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--buffer-steps", type=int, default=128)
    parser.add_argument("--normalizer-warmup-steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--validation-batch", type=int, default=1024)
    parser.add_argument("--batches-per-iteration", type=int, default=10)
    parser.add_argument("--validation-interval", type=int, default=50)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=2.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--asset-root", type=Path, default=None)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    args = parser.parse_args()
    if min(
        args.iterations,
        args.num_envs,
        args.buffer_steps,
        args.normalizer_warmup_steps,
        args.batch_size,
        args.validation_batch,
        args.batches_per_iteration,
        args.validation_interval,
        args.save_interval,
    ) <= 0:
        raise ValueError("all counts must be positive")

    run(args)


if __name__ == "__main__":
    main()
