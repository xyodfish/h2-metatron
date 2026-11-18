"""Profile one H2 Metatron capacity point without publishing trainable weights."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import torch

from .imagined_rollout import MetatronImaginedRollout
from .mjlab_runtime import H2MetatronMJLabRuntime
from .model import MetatronStudent
from .trainer import supervised_update
from .training_batch import concatenate_batches, index_batch
from .world_model import H2WorldModel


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
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--minibatch-size", type=int, default=1024)
    parser.add_argument("--mini-epochs", type=int, default=2)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument(
        "--fused-adam", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead"),
        default="default",
    )
    parser.add_argument("--warmup-updates", type=int, default=0)
    parser.add_argument("--world-model-checkpoint", type=Path, default=None)
    parser.add_argument("--world-model-sha256", default=None)
    parser.add_argument("--imagined-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=REPOSITORY_ROOT / "artifacts" / "p4"
    )
    args = parser.parse_args()
    if args.num_envs <= 0 or args.rollout_steps <= 0 or args.warmup_updates < 0:
        raise ValueError("environment count and rollout steps must be positive")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_device(args.device)
    cuda_device = torch.cuda.current_device()
    torch.cuda.reset_peak_memory_stats(cuda_device)
    process_started = time.perf_counter()
    model = MetatronStudent().to(args.device)
    if args.compile:
        model = torch.compile(model, mode=args.compile_mode)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=2.0e-5,
        betas=(0.9, 0.999),
        fused=args.fused_adam,
    )
    runtime = H2MetatronMJLabRuntime(
        model,
        num_envs=args.num_envs,
        device=args.device,
        seed=args.seed,
        asset_root=args.asset_root,
    )
    imagined = None
    if args.world_model_checkpoint is not None:
        if args.world_model_sha256 is None:
            raise ValueError("world-model hash is required with its checkpoint")

        imagined = MetatronImaginedRollout(
            runtime,
            H2WorldModel(
                runtime,
                args.world_model_checkpoint,
                args.world_model_sha256,
            ),
            max_steps=args.imagined_steps,
        )
    elif args.imagined_steps != 0:
        raise ValueError("imagined steps require a world-model checkpoint")

    torch.cuda.synchronize(cuda_device)
    initialized = time.perf_counter()
    initialization_peak = torch.cuda.max_memory_allocated(cuda_device)
    _, component_rollout = runtime.collect_step(profile_timing=True)
    torch.cuda.reset_peak_memory_stats(cuda_device)
    rollout = []
    rollout_metrics = []
    samples = args.num_envs * args.rollout_steps
    real_samples = 0
    imagined_samples = 0
    torch.cuda.synchronize(cuda_device)
    rollout_started = time.perf_counter()
    while real_samples + imagined_samples < samples:
        batch, metrics = runtime.collect_step()
        rollout.append(batch)
        rollout_metrics.append(metrics)
        real_samples += batch.expert_raw_action.shape[0]
        if imagined is not None and real_samples + imagined_samples < samples:
            imagined_batches, _ = imagined.collect()
            rollout.extend(imagined_batches)
            imagined_samples += sum(
                value.expert_raw_action.shape[0] for value in imagined_batches
            )

    torch.cuda.synchronize(cuda_device)
    rollout_seconds = time.perf_counter() - rollout_started
    rollout_peak = torch.cuda.max_memory_allocated(cuda_device)
    training_batch = concatenate_batches(rollout)
    collected_samples = training_batch.expert_raw_action.shape[0]
    if collected_samples > samples:
        training_batch = index_batch(
            training_batch,
            torch.arange(samples, device=training_batch.expert_raw_action.device),
        )

    autocast_dtype = torch.bfloat16 if args.precision == "bf16" else None
    warmup_update_seconds = []
    for _ in range(args.warmup_updates):
        warmup_started = time.perf_counter()
        supervised_update(
            model,
            optimizer,
            training_batch,
            epoch=0,
            mini_epochs=args.mini_epochs,
            minibatch_size=args.minibatch_size,
            gradient_clip=50.0,
            autocast_dtype=autocast_dtype,
        )
        torch.cuda.synchronize(cuda_device)
        warmup_update_seconds.append(time.perf_counter() - warmup_started)

    torch.cuda.reset_peak_memory_stats(cuda_device)
    update_started = time.perf_counter()
    update = supervised_update(
        model,
        optimizer,
        training_batch,
        epoch=0,
        mini_epochs=args.mini_epochs,
        minibatch_size=args.minibatch_size,
        gradient_clip=50.0,
        profile_timing=True,
        autocast_dtype=autocast_dtype,
    )
    torch.cuda.synchronize(cuda_device)
    update_seconds = time.perf_counter() - update_started
    update_peak = torch.cuda.max_memory_allocated(cuda_device)
    report = {
        "schema": "xee.h2-metatron.p4-capacity-profile.v1",
        "passed": True,
        "smoke_artifact": True,
        "num_envs": args.num_envs,
        "rollout_steps": args.rollout_steps,
        "samples": samples,
        "real_samples_collected": real_samples,
        "imagined_samples_collected": imagined_samples,
        "imagined_steps_per_anchor": args.imagined_steps,
        "world_model_checkpoint": (
            str(args.world_model_checkpoint.resolve())
            if args.world_model_checkpoint is not None
            else None
        ),
        "world_model_sha256": args.world_model_sha256,
        "minibatch_size": args.minibatch_size,
        "mini_epochs": args.mini_epochs,
        "precision": args.precision,
        "fused_adam": args.fused_adam,
        "compiled": args.compile,
        "compile_mode": args.compile_mode,
        "warmup_update_seconds": warmup_update_seconds,
        "rollout_metrics": rollout_metrics,
        "component_rollout_seconds": {
            key: component_rollout[key]
            for key in (
                "teacher_seconds",
                "student_input_and_forward_seconds",
                "simulation_seconds",
            )
        },
        "update": asdict(update),
        "timing_seconds": {
            "initialize": initialized - process_started,
            "rollout": rollout_seconds,
            "update": update_seconds,
            "total": time.perf_counter() - process_started,
        },
        "throughput": {
            "rollout_samples_per_second": samples / rollout_seconds,
            "optimizer_samples_per_second": (
                samples * args.mini_epochs / update_seconds
            ),
            "end_to_end_samples_per_second": (
                samples / (rollout_seconds + update_seconds)
            ),
        },
        "memory_bytes": {
            "initialization_peak_allocated": initialization_peak,
            "rollout_peak_allocated": rollout_peak,
            "update_peak_allocated": update_peak,
            "final_allocated": torch.cuda.memory_allocated(cuda_device),
            "final_reserved": torch.cuda.memory_reserved(cuda_device),
        },
    }
    output = args.output_dir.resolve() / (
        f"profile_env{args.num_envs:04d}_steps{args.rollout_steps:02d}_"
        f"mb{args.minibatch_size:04d}_{args.precision}_"
        f"fused{int(args.fused_adam)}_compile{int(args.compile)}_"
        f"imagine{args.imagined_steps}.json"
    )
    _atomic_json(report, output)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
