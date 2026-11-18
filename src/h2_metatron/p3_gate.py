"""Run the quarantined P3 real-MJLab rollout and optimizer gate."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import torch

from .checkpoint import load_training_checkpoint, save_training_checkpoint
from .mjlab_runtime import H2MetatronMJLabRuntime
from .model import MetatronStudent
from .trainer import supervised_update
from .training_batch import concatenate_batches


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=2)
    parser.add_argument("--minibatch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=REPOSITORY_ROOT / "artifacts" / "p3_smoke"
    )
    args = parser.parse_args()
    if args.rollout_steps <= 0:
        raise ValueError("rollout_steps must be positive")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_device(args.device)
    cuda_device = torch.cuda.current_device()
    torch.cuda.reset_peak_memory_stats(cuda_device)
    started = time.perf_counter()
    model = MetatronStudent().to(args.device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=2.0e-5,
        betas=(0.9, 0.999),
    )
    runtime = H2MetatronMJLabRuntime(
        model,
        num_envs=args.num_envs,
        device=args.device,
        seed=args.seed,
        asset_root=args.asset_root,
    )
    teacher_replay = runtime.verify_teacher_replay_alignment()
    initialized = time.perf_counter()
    rollout = []
    rollout_metrics = []
    for _ in range(args.rollout_steps):
        batch, metrics = runtime.collect_step()
        rollout.append(batch)
        rollout_metrics.append(metrics)

    collected = time.perf_counter()
    training_batch = concatenate_batches(rollout)
    update = supervised_update(
        model,
        optimizer,
        training_batch,
        epoch=0,
        mini_epochs=2,
        minibatch_size=args.minibatch_size,
        gradient_clip=50.0,
    )
    updated = time.perf_counter()
    model.eval()
    with torch.no_grad():
        reference = model(
            training_batch.prior,
            training_batch.episode_noise,
            training_batch.posterior,
        ).privileged_action
        prior_only = model(
            training_batch.prior,
            training_batch.episode_noise,
        )

    if reference is None or prior_only.privileged_action is not None:
        raise RuntimeError("prior/posterior isolation gate failed")

    output_dir = args.output_dir.resolve()
    checkpoint_path = output_dir / "model_000001.smoke.pt"
    training_contract = {
        "schema": "xee.h2-metatron.p3-smoke.v1",
        "teacher_sha256": runtime.contract["teacher"]["sha256"],
        "motion_sha256": runtime.contract["motion_data"]["sha256"],
        "action_sha256": runtime.contract["action_contract"]["sha256"],
        "action_dim": 31,
        "smoke_only": True,
    }
    save_training_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        completed_updates=1,
        contract=training_contract,
        runtime_state={
            "metatron_generator_state": runtime.generator.get_state(),
            "rollout_boundary": False,
            "note": "quarantined P3 gate; not selectable by formal training",
        },
    )
    with torch.no_grad():
        next(model.parameters()).add_(0.25)

    completed, restored_runtime = load_training_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        expected_contract=training_contract,
    )
    model.eval()
    with torch.no_grad():
        restored = model(
            training_batch.prior,
            training_batch.episode_noise,
            training_batch.posterior,
        ).privileged_action

    if completed != 1 or restored is None:
        raise RuntimeError("checkpoint resume did not restore the completed update")

    resume_max_abs = float((restored - reference).abs().max())
    if resume_max_abs != 0.0:
        raise RuntimeError(
            f"checkpoint output changed after resume: max abs {resume_max_abs}"
        )

    report = {
        "schema": "xee.h2-metatron.p3-gate-report.v1",
        "passed": True,
        "scope": "real MJLab rollout + production Student optimizer update",
        "smoke_artifact": True,
        "num_envs": args.num_envs,
        "rollout_steps": args.rollout_steps,
        "samples": args.num_envs * args.rollout_steps,
        "teacher_checkpoint": str(runtime.checkpoint_path),
        "teacher_sha256": runtime.contract["teacher"]["sha256"],
        "teacher_replay_alignment": teacher_replay,
        "rollout": rollout_metrics,
        "update": asdict(update),
        "checkpoint": str(checkpoint_path),
        "resume_output_max_abs": resume_max_abs,
        "runtime_state_restored": sorted(restored_runtime),
        "prior_only_has_privileged_output": prior_only.privileged_action is not None,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(cuda_device),
        "timing_seconds": {
            "initialize": initialized - started,
            "rollout": collected - initialized,
            "update": updated - collected,
            "total": time.perf_counter() - started,
        },
    }
    _atomic_json(report, output_dir / "report.json")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
