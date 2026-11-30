"""Resumable formal H2 Metatron P5 training entry point."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any

import torch

from .checkpoint import load_training_checkpoint, save_training_checkpoint
from .imagined_rollout import MetatronImaginedRollout
from .mjlab_runtime import H2MetatronMJLabRuntime
from .model import MetatronStudent
from .trainer import supervised_update
from .training_batch import concatenate_batches, index_batch
from .world_model import H2WorldModel


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT = REPOSITORY_ROOT / "config" / "contract.json"
DEFAULT_WM = (
    REPOSITORY_ROOT
    / "artifacts/p4/metatron_world_model_v1/world_model_001900.pt"
)
CHECKPOINT_PATTERN = re.compile(r"model_(\d{6})\.pt$")


def validate_checkpoint(checkpoint: Path) -> Path:
    report = checkpoint.with_suffix(".full_five.json")
    if not report.exists():
        subprocess.run([sys.executable, "-m", "h2_metatron.evaluate", str(checkpoint),
                        "--output", str(report)], check=True)
    return report


def _atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _append_jsonl(payload: dict[str, Any], path: Path) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _mean(rows: list[dict[str, float]], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows)


def _latest_checkpoint(run_dir: Path) -> Path | None:
    candidates: list[tuple[int, Path]] = []
    for path in run_dir.glob("model_*.pt"):
        match = CHECKPOINT_PATTERN.fullmatch(path.name)
        if match is not None:
            candidates.append((int(match.group(1)), path))

    return max(candidates, default=(0, None), key=lambda item: item[0])[1]


def _training_contract(args: argparse.Namespace, base: dict[str, Any]) -> dict[str, Any]:
    wm = base["world_model_acceleration"]
    return {
        **({"goal_frame": "initial_pelvis_support_fk_v1", "teacher_xy_feedback_gain": 3.0, "held_hand_recipe": "bilateral_wrist_dls_v1", "straight_recovery_envs": args.straight_recovery_envs, "held_hand_envs": max(1,args.num_envs//16)} if args.initial_pelvis else {}),
        "schema": "xee.h2-metatron.p5-run.v2",
        "lineage": "h2_metatron_p5",
        "label": (f"H2 Metatron P5 | 初始骨盆 | {args.num_envs} MJLab" if args.initial_pelvis else f"H2 Metatron P5 v2 | {args.num_envs} env + WM{args.imagined_steps}"),
        "disposition": "formal_candidate",
        "note": ("SuperMimic 80k + XY feedback, sensor odometry, real MJLab." if args.initial_pelvis else "Metatron prior/posterior student; SuperMimic 80k Teacher; real-anchored WM4."),
        "target_updates": args.target_updates,
        "target_transitions": args.target_updates * args.num_envs * args.rollout_steps,
        "num_envs": args.num_envs,
        "rollout_steps": args.rollout_steps,
        "minibatch_size": args.minibatch_size,
        "mini_epochs": args.mini_epochs,
        "learning_rate": args.learning_rate,
        "gradient_clip": args.gradient_clip,
        "precision": "bf16",
        "compile": True,
        "compile_mode": args.compile_mode,
        "fused_adam": True,
        "imagined_steps": args.imagined_steps,
        "real_anchor_steps": 1,
        "seed": args.seed,
        "teacher_sha256": base["teacher"]["sha256"],
        "motion_sha256": base["motion_data"]["sha256"],
        "motion_families_sha256": base["motion_data"]["families_sha256"],
        "action_sha256": base["action_contract"]["sha256"],
        "world_model_sha256": wm["sha256"] if args.imagined_steps else None,
        "world_model_checkpoint": str(args.world_model.resolve()) if args.imagined_steps else None,
        "checkpoint_interval": args.save_interval,
        "resume_semantics": "update_boundary_environment_rebuilt",
        "physical_world_serialized": False,
        "interactive_visualization_supported": False,
        "playback_visualization_supported": False,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="h2_metatron_p5_v2_seed42")
    parser.add_argument("--target-updates", type=int, default=12820)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--minibatch-size", type=int, default=1024)
    parser.add_argument("--mini-epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2.0e-5)
    parser.add_argument("--gradient-clip", type=float, default=50.0)
    parser.add_argument("--imagined-steps", type=int, default=4)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead"),
        default="default",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument("--world-model", type=Path, default=DEFAULT_WM)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--runs-root", type=Path, default=REPOSITORY_ROOT / "runs")
    parser.add_argument("--straight-recovery-envs", type=int, default=0)
    parser.add_argument("--initial-pelvis", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    positive = (
        args.target_updates,
        args.num_envs,
        args.rollout_steps,
        args.minibatch_size,
        args.mini_epochs,
        args.save_interval,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("P5 counts must be positive")

    if not 0 <= args.imagined_steps <= 4:
        raise ValueError("P5 imagination is limited to 0-4 steps")

    if args.smoke and not args.run_name.startswith("smoke"):
        raise ValueError("smoke runs must use a quarantined smoke* run name")

    return args


def main() -> None:
    args = _parse_args()
    if args.initial_pelvis and args.imagined_steps:
        raise ValueError("Initial-pelvis training requires real MJLab samples")
    base_contract = json.loads(args.contract.read_text(encoding="utf-8"))
    if not args.smoke and base_contract.get("long_training_allowed") is not True:
        raise RuntimeError("P5 long training gate is closed in config/contract.json")

    wm_contract = base_contract["world_model_acceleration"]
    if args.imagined_steps and not args.smoke:
        gate = json.loads((REPOSITORY_ROOT / wm_contract["independent_gate"]).read_text())
        if gate["decision"] != "qualified_wm4" or gate["world_model_sha256"] != wm_contract["sha256"]:
            raise ValueError("WM4 verification failed for the selected checkpoint")
    if args.imagined_steps > int(wm_contract["maximum_imagined_steps"]):
        raise ValueError("requested imagination exceeds the qualified WM contract")

    run_contract = _training_contract(args, base_contract)
    run_dir = (args.runs_root / args.run_name).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_stream = (run_dir / ".training.lock").open("w")
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"P5 run is already active: {run_dir}") from error

    contract_path = run_dir / "run_contract.json"
    if contract_path.exists():
        persisted = json.loads(contract_path.read_text(encoding="utf-8"))
        if persisted != run_contract:
            raise ValueError("existing P5 run contract differs from requested configuration")

        if not args.resume:
            raise FileExistsError("existing P5 run requires --resume")
    else:
        if args.resume:
            raise FileNotFoundError("cannot resume P5 without a run contract")

        _atomic_json(run_contract, contract_path)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_device(args.device)
    raw_model = MetatronStudent().to(args.device)
    optimizer = torch.optim.Adam(
        raw_model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        fused=True,
    )
    model = torch.compile(raw_model, mode=args.compile_mode)
    runtime = H2MetatronMJLabRuntime(
        model,
        num_envs=args.num_envs,
        device=args.device,
        seed=args.seed,
        asset_root=args.asset_root,
        contract_path=args.contract,
        initial_pelvis=args.initial_pelvis,
    )
    imagined = None
    if args.imagined_steps:
        world_model = H2WorldModel(runtime, args.world_model, wm_contract["sha256"])
        imagined = MetatronImaginedRollout(runtime, world_model, max_steps=args.imagined_steps)
    completed = 0
    latest = _latest_checkpoint(run_dir)
    if args.resume:
        if latest is None:
            raise FileNotFoundError("P5 resume found no numbered checkpoint")

        completed, runtime_state = load_training_checkpoint(
            latest,
            raw_model,
            optimizer,
            expected_contract=run_contract,
        )
        runtime.load_training_state(runtime_state)
    else:
        initial = run_dir / "model_000000.pt"
        save_training_checkpoint(
            initial,
            raw_model,
            optimizer,
            completed_updates=0,
            contract=run_contract,
            runtime_state=runtime.training_state(),
        )
        latest = initial

    amendment = run_dir / "sampling_plan.json"
    if args.straight_recovery_envs or amendment.exists():
        from .general_validation import PANEL
        from .straight_recovery import split_clips
        train_clips, held_clips = split_clips(runtime.motion)
        for name, suffix in PANEL.items():
            if name != "straight":
                clip, = [i for i, path in enumerate(runtime.motion.names) if path.endswith(suffix)]
                held_clips.append(clip)
        held_clips = sorted(set(held_clips))
        if set(held_clips).intersection(train_clips):
            raise ValueError("recovery clip in reserved validation split")
        prior_plan = json.loads(amendment.read_text()) if amendment.exists() else {}
        plan = dict(start_update=prior_plan.get("start_update", completed),
                    recovery_envs=args.straight_recovery_envs,
                    general_envs=args.num_envs - args.straight_recovery_envs,
                    train_clips=[runtime.motion.names[i] for i in train_clips],
                    reserved_clips=[runtime.motion.names[i] for i in held_clips],
                    evaluation_interval=1000, correction_band_m=[.08, .25])
        if prior_plan and prior_plan != plan:
            raise ValueError("active general P5 sampling plan differs from persisted plan")
        runtime.enable_straight_recovery(args.straight_recovery_envs, train_clips, held_clips)
        _atomic_json(plan, amendment)

    if completed > args.target_updates:
        raise ValueError("checkpoint is beyond the configured terminal update")

    stop_requested = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    metrics_path = run_dir / "metrics.jsonl"
    status_path = run_dir / "status.json"
    samples_per_update = args.num_envs * args.rollout_steps
    started = time.time()
    _atomic_json(
        {
            "schema": "xee.h2-metatron.p5-status.v1",
            "state": "training",
            "iteration": completed,
            "target_iterations": args.target_updates,
            "transitions": completed * samples_per_update,
            "latest_checkpoint": str(latest),
            "pid": os.getpid(),
            "resume_environment_rebuilt": bool(args.resume),
        },
        status_path,
    )
    last_checkpoint = latest
    initial_completed = completed
    validation_report = None
    try:
        if not args.smoke:
            if args.straight_recovery_envs:
                reports = sorted(run_dir.glob("evaluation_general_*.json"))
                validation_report = reports[-1] if reports else None
            else:
                validation_report = validate_checkpoint(last_checkpoint)
        while completed < args.target_updates and not stop_requested:
            update_started = time.perf_counter()
            batches = []
            real_metrics: list[dict[str, float]] = []
            targeted = 0
            corrective = 0
            real_samples = 0
            imagined_samples = 0
            while real_samples + imagined_samples < samples_per_update:
                batch, step_metrics = runtime.collect_step()
                remaining = samples_per_update - real_samples - imagined_samples
                if remaining < batch.expert_raw_action.shape[0]:
                    batch = index_batch(batch, torch.arange(remaining, device=args.device))
                batches.append(batch)
                deviations = step_metrics.pop("straight_deviations", [])[:batch.expert_raw_action.shape[0]]
                targeted += len(deviations)
                corrective += sum(deviations)
                real_metrics.append(step_metrics)
                real_samples += batch.expert_raw_action.shape[0]
                if imagined is not None and real_samples + imagined_samples < samples_per_update:
                    imagined_batches, _ = imagined.collect()
                    batches.extend(imagined_batches)
                    imagined_samples += sum(
                        value.expert_raw_action.shape[0]
                        for value in imagined_batches
                    )

            training_batch = concatenate_batches(batches)
            if training_batch.expert_raw_action.shape[0] > samples_per_update:
                training_batch = index_batch(
                    training_batch,
                    torch.arange(samples_per_update, device=args.device),
                )

            recovery_counts = dict(straight_real_samples=targeted, corrective_samples=corrective,
                                   general_samples=samples_per_update-targeted)
            if args.initial_pelvis:
                holds = sum(row["held_hand_samples"] for row in real_metrics)
                recovery_counts.update(held_hand_samples=holds, general_samples=samples_per_update-targeted-holds)
            update = supervised_update(
                model,
                optimizer,
                training_batch,
                epoch=completed,
                mini_epochs=args.mini_epochs,
                minibatch_size=args.minibatch_size,
                gradient_clip=args.gradient_clip,
                autocast_dtype=torch.bfloat16,
            )
            torch.cuda.synchronize(args.device)
            completed += 1
            duration = time.perf_counter() - update_started
            transitions = completed * samples_per_update
            imagined_samples_used = samples_per_update - real_samples
            metric = {
                "iteration": completed,
                "target_iterations": args.target_updates,
                "transitions": transitions,
                "real_transitions_this_iteration": real_samples,
                "imagined_transitions_this_iteration": imagined_samples_used,
                "imagined_transitions_collected": imagined_samples,
                "seconds": duration,
                "transitions_per_second": samples_per_update / duration,
                "reward_mean": _mean(real_metrics, "reward_mean"),
                "termination_count": sum(row["termination_count"] for row in real_metrics),
                "done_count": sum(row["done_count"] for row in real_metrics),
                "mean_5point_error_cm": _mean(real_metrics, "mean_5point_error_cm"),
                "pelvis_error_cm": _mean(real_metrics, "pelvis_error_cm"),
                "left_hand_error_cm": _mean(real_metrics, "left_hand_error_cm"),
                "right_hand_error_cm": _mean(real_metrics, "right_hand_error_cm"),
                "left_foot_error_cm": _mean(real_metrics, "left_foot_error_cm"),
                "right_foot_error_cm": _mean(real_metrics, "right_foot_error_cm"),
                "nonfoot_ground_termination_count": sum(
                    row["nonfoot_ground_termination_count"] for row in real_metrics
                ),
                "action_delta_rms": _mean(real_metrics, "action_delta_rms"),
                "prior_posterior_action_rms": _mean(
                    real_metrics, "prior_posterior_action_rms"
                ),
                **({k: _mean(real_metrics, k) for k in ("five_point_estimation_error_cm", "estimated_five_point_tracking_error_cm")} if args.initial_pelvis else {}),
                **recovery_counts,
                **asdict(update),
            }
            _append_jsonl(metric, metrics_path)
            should_save = (
                completed % args.save_interval == 0
                or completed == args.target_updates
                or stop_requested
            )
            if should_save:
                last_checkpoint = run_dir / f"model_{completed:06d}.pt"
                save_training_checkpoint(
                    last_checkpoint,
                    raw_model,
                    optimizer,
                    completed_updates=completed,
                    contract=run_contract,
                    runtime_state=runtime.training_state(),
                )
                if not args.smoke and not stop_requested and (completed % 1000 == 0 or completed == args.target_updates):
                    if args.straight_recovery_envs:
                        validation_report = run_dir / f"evaluation_general_{completed:06d}.json"
                        subprocess.run([sys.executable, "-m", "h2_metatron.general_validation",
                                        str(last_checkpoint), "--output", str(validation_report)], check=True)
                    else:
                        validation_report = validate_checkpoint(last_checkpoint)

            elapsed = time.time() - started
            remaining = args.target_updates - completed
            process_updates = completed - initial_completed
            status = {
                "schema": "xee.h2-metatron.p5-status.v1",
                "state": "training" if completed < args.target_updates else "complete",
                **metric,
                "latest_checkpoint": str(last_checkpoint),
                "elapsed_seconds_this_process": elapsed,
                "estimated_remaining_seconds": (
                    remaining * elapsed / max(process_updates, 1)
                ),
                "pid": os.getpid(),
                "validation_state": "evaluated" if validation_report else "not_evaluated",
                "latest_validation": str(validation_report) if validation_report else None,
            }
            _atomic_json(status, status_path)

        if stop_requested and last_checkpoint != run_dir / f"model_{completed:06d}.pt":
            last_checkpoint = run_dir / f"model_{completed:06d}.pt"
            save_training_checkpoint(
                last_checkpoint,
                raw_model,
                optimizer,
                completed_updates=completed,
                contract=run_contract,
                runtime_state=runtime.training_state(),
            )

        final_state = "complete" if completed == args.target_updates else "stopped_preserved"
        final_status = json.loads(status_path.read_text(encoding="utf-8"))
        final_status.update(state=final_state, latest_checkpoint=str(last_checkpoint))
        _atomic_json(final_status, status_path)
    except BaseException as error:
        failed = {
            "schema": "xee.h2-metatron.p5-status.v1",
            "state": "failed_preserved",
            "iteration": completed,
            "target_iterations": args.target_updates,
            "transitions": completed * samples_per_update,
            "latest_checkpoint": str(last_checkpoint),
            "pid": os.getpid(),
            "error": f"{type(error).__name__}: {error}",
        }
        _atomic_json(failed, status_path)
        raise


if __name__ == "__main__":
    main()
