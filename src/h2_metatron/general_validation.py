"""Fixed MJLab comparisons for general P5 and its five-point walking supplement."""
import argparse
import json
from pathlib import Path

import torch

from .evaluate import CASES
from .held_hand import STANCE
from .mjlab_runtime import H2MetatronMJLabRuntime
from .model import MetatronStudent

PANEL = {
    **CASES,
    "stand_recovery": "KIT/421/push_recovery_stand_back06_stageii.npz",
    "turn_left": "ACCAD/Female1Walking_c3d/B10_-_walk_turn_left_(45)_stageii.npz",
    "sidewalk": "Transitions/mazen_c3d/walksideways_walk_stageii.npz",
    **{f"straight_{subject}_{take}": f"WEIZMANN/{subject}/Slow_StraightShort({take})_stageii.npz"
       for subject, takes in [(69, (1, 2, 3)), (70, (1, 3, 4))] for take in takes},
}


@torch.inference_mode()
def evaluate(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    model = MetatronStudent().cuda().eval()
    model.load_state_dict(saved["model"])
    initial_pelvis = saved["contract"].get("goal_frame") == "initial_pelvis_support_fk_v1"
    panel = dict(PANEL)
    sources = tuple(PANEL.values())
    if initial_pelvis:
        sources += (STANCE,)
        for side in ("left", "right"):
            for angle in (-.18, .18):
                name = f"metatron_hold/{side}_{angle:+.2f}"
                panel[name] = name
    count = len(panel)
    rt = H2MetatronMJLabRuntime(model, num_envs=count, evaluation_actor="teacher",
                                evaluation_clips=sources,
                                initial_pelvis=initial_pelvis)
    from src.tasks.supermimic.mdp import unflatten_state

    ids = torch.arange(count, device=rt.device)
    clips = torch.tensor([next(i for i, name in enumerate(rt.motion.names) if name.endswith(s))
                          for s in panel.values()], device=rt.device)
    rows = []
    full = [0, 1, 2, 3, 4]
    for actor, visible in [("teacher", full), ("posterior", full), ("prior", full),
                           ("prior", [0]), ("prior", [3, 4]), ("prior", [0, 1, 2]),
                           ("prior", [1, 2, 3, 4])]:
        rt.evaluation_actor = actor
        rt.evaluation_body_indices = visible
        torch.manual_seed(43)
        rt.generator.manual_seed(43)
        rt.env.reset(ids, rt.motion.clip_start[clips])
        active = torch.ones_like(ids, dtype=torch.bool)
        lengths = torch.zeros_like(ids)
        errors = torch.zeros(count, 5, device=rt.device)
        contact = torch.zeros_like(active)
        completed = torch.zeros_like(active)
        previous = None
        delta = torch.zeros_like(ids, dtype=torch.float32)
        for step in range(150):
            _, _, tr = rt.collect_step_with_transition()
            state = unflatten_state(tr["s1"])
            positions = rt.kinematics.forward(*state[:6])[0][:, rt.conditionable_indices]
            reference = rt.motion.body_p[tr["f"] + 1][:, rt.conditionable_indices]
            errors += (positions - reference).norm(dim=-1) * active[:, None]
            contact |= active & tr["nonfoot_ground"].bool()
            if previous is not None:
                delta += (tr["qdes"] - previous).square().mean(-1) * active
            previous = tr["qdes"]
            lengths += active
            if step == 149:
                completed = active & ~tr["term"]
            active &= ~tr["done"]
            if not active.any():
                break
            ended = tr["done"].nonzero().flatten()
            if len(ended):
                rt.env.reset(ended, rt.motion.clip_start[clips[ended]])
        for i, name in enumerate(panel):
            err = (errors[i] * 100 / lengths[i]).tolist()
            rows.append(dict(case=name, actor=actor, visible=visible, seconds=float(lengths[i])/50,
                             completed=bool(completed[i]), error_cm=err,
                             visible_error_cm=sum(err[j] for j in visible)/len(visible),
                             nonfoot_termination=bool(contact[i]),
                             target_delta_rms_rad=float((delta[i]/(lengths[i]-1).clamp_min(1)).sqrt())))
    return dict(iteration=saved["completed_updates"], clips=panel, cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(args.checkpoint)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(args.output)
