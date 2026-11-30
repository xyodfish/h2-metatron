"""Fixed full-five checkpoint comparison in nominal MJLab at 50 Hz."""

import argparse
import json
import os
from pathlib import Path

import torch

from .mjlab_runtime import H2MetatronMJLabRuntime
from .model import MetatronStudent


CASES = {
    "stand": "TCDHands/ExperimentDatabase/TPoseFingers_stageii.npz",
    "straight": "WEIZMANN/66/Slow_StraightShort(1)_stageii.npz",
    "turn": "KIT/9/WalkInCounterClockwiseCircle03_stageii.npz",
}


@torch.inference_mode()
def evaluate(checkpoint, steps=150, trace_dir=None):
    model = MetatronStudent().cuda().eval()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(saved["model"])
    runtime = H2MetatronMJLabRuntime(model, num_envs=1, evaluation_actor="teacher",
                                    initial_pelvis=saved["contract"].get("goal_frame") == "initial_pelvis_support_fk_v1")
    from src.tasks.supermimic.mdp import unflatten_state
    from src.tasks.supermimic.rotations import mat_to_quat

    rows = []
    for name, suffix in CASES.items():
        clip, = [i for i, path in enumerate(runtime.motion.names) if path.endswith(suffix)]
        horizon = min(steps, int(runtime.motion.clip_len[clip]) - 1)
        for actor in ("teacher", "posterior", "prior"):
            runtime.evaluation_actor = actor
            torch.manual_seed(43)
            runtime.generator.manual_seed(43)
            runtime.env.reset(torch.tensor([0], device="cuda"), runtime.motion.clip_start[clip:clip+1])
            errors = []
            trace = []
            failed = False
            for step in range(horizon):
                _, _, transition = runtime.collect_step_with_transition()
                state = unflatten_state(transition["s1"])
                actual = runtime.kinematics.forward(*state[:6])[0]
                reference = runtime.motion.body_p[transition["f"] + 1]
                errors.append((actual - reference)[:, runtime.conditionable_indices].norm(dim=-1))
                if trace_dir is not None:
                    frame = transition["f"] + 1
                    ref = runtime.motion.ref_state(frame)
                    count = runtime.metatron_motion.body_p.shape[1]
                    trace.append({
                        "frame": int(frame.item()), "t": (step + 1) / 50,
                        "robot": torch.cat((state[0], mat_to_quat(state[1]), state[4]), -1)[0].tolist(),
                        "reference": torch.cat((ref[0], mat_to_quat(ref[1]), ref[4]), -1)[0].tolist(),
                        "actual_xyz": actual[0, :count].tolist(),
                        "reference_xyz": reference[0, :count].tolist(),
                    })
                failed = bool(transition["term"].item())
                if transition["done"].item():
                    break

            per_body = torch.stack(errors).mean((0, 1)).mul(100).tolist()
            reasons = [key for key in ("tracking_failure", "plant_failure", "nonfoot_ground")
                       if transition[key].item()]
            rows.append(dict(case=name, clip=suffix, actor=actor, steps=step+1,
                             horizon=horizon, completed=(step+1 == horizon and not failed),
                             failure_reasons=reasons,
                             first_failure_s=(step+1)*0.02 if failed else None,
                             error_cm=dict(zip(("pelvis","left_wrist","right_wrist","left_ankle","right_ankle"), per_body))))
            if trace_dir is not None:
                trace_dir.mkdir(parents=True, exist_ok=True)
                payload = dict(result=rows[-1], checkpoint=str(checkpoint.resolve()),
                               bodies=runtime.tracked_bodies[:count], five=runtime.conditionable_indices.tolist(),
                               frames=trace)
                (trace_dir / f"{name}_{actor}.json").write_text(json.dumps(payload))

    completion = {actor: sum(r["completed"] for r in rows if r["actor"] == actor) / len(CASES)
                  for actor in ("teacher", "posterior", "prior")}
    return dict(checkpoint=str(checkpoint.resolve()), iteration=saved["completed_updates"],
                completion_rate=completion, cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path)
    args = parser.parse_args()
    report = evaluate(args.checkpoint, trace_dir=args.trace_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.output)
