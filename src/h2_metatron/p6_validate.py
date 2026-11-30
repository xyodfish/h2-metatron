"""Evaluate exported policies in the real H2 MJLab plant, with paired seeds and masks."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .asset_audit import resolve_asset_root
from .goal_contract import rebase_target_frames
from .mjlab_runtime import H2MetatronMJLabRuntime

CLIPS = {
    "train": {
        "stand_hands": "field_mocap/stand_drink002_chr01_gmr_online_qp/s0_c0",
        "stand_body": "Transitions/mazen_c3d/punchkarate_stand_stageii.npz",
        "straight": "WEIZMANN/66/Slow_StraightShort(1)_stageii.npz",
        "turn": "ACCAD/Female1Walking_c3d/B10_-_walk_turn_left_(45)_stageii.npz",
        "side": "ACCAD/Female1Walking_c3d/B22_-_side_step_left_stageii.npz",
        "change_speed": "KIT/424/walking_run06_stageii.npz",
    },
    "heldout": {
        "stand_hands": "BMLrub/rub044/0013_knocking1_stageii.npz",
        "stand_body": "ACCAD/Female1Gestures_c3d/D3_-_Conversation_Gestures_stageii.npz",
        "straight": "BMLrub/rub037/0005_normal_walk1_stageii.npz",
        "turn": "KIT/12/WalkInClockwiseCircle01_stageii.npz",
        "backwards": "KIT/12/WalkingStraightBackwards05_stageii.npz",
        "fast": "BMLrub/rub044/0001_treadmill_fast_stageii.npz",
    },
}
HORIZON = 150


class Playback(nn.Module):
    """The benchmark owns motion references and scoring. The exported policy receives visible commands."""

    def forward(self, prior, noise, posterior):
        rt = self.runtime
        timed = rebase_target_frames(
            rt.env.f,
            rt.motion.clip_end[rt.motion.clip_id[rt.env.f]],
            rt.global_plan,
            0.02,
            rt.env.ep_step,
        )
        ids = rt.conditionable_indices
        pos, rot, _, _ = rt.kinematics.forward(*rt.env.state()[:6])
        visible = rt.global_plan.body_masks[..., 0] & timed.frame_masks[..., None]
        goal = rt.motion.body_p[timed.frames][:, :, ids]
        goal_rot = rt.motion.body_R[timed.frames][:, :, ids]
        calibration = rt.env.xi[:, rt.calibration_index]
        raw, self.qdes = self.policy(
            prior.current.concatenated,
            prior.history,
            pos[:, ids],
            rot[:, ids],
            pos[:, :14, 2].amin(-1, keepdim=True),
            goal.masked_fill(~visible[..., None], 0),
            torch.where(
                visible[..., None, None], goal_rot, torch.eye(3, device=rot.device)
            ),
            torch.zeros_like(timed.time_offsets[..., None]),
            visible,
            timed.time_offsets,
            calibration,
        )
        if self.freeze_head:
            raw = raw.clone()
            raw[:, self.head] = 0.0  # calibrated neutral in the trained action contract
        return SimpleNamespace(
            action=raw, privileged_action=raw, privileged_solution_features=noise
        )


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def run(output, split, randomized):
    from itertools import product

    clips = CLIPS[split]
    derived = resolve_asset_root(None) / "experiments/h2_supermimic_v1/derived"

    def pack(kind):
        return derived / f"h2_supermimic_{kind}_contact_repair_v1.npz"

    with np.load(pack("train")) as data:
        train_names = set(map(str, data["clip_names"]))
    with np.load(pack(split)) as data:
        for suffix in clips.values():
            (index,) = [
                i for i, n in enumerate(data["clip_names"]) if str(n).endswith(suffix)
            ]
            if data["lengths"][index] <= HORIZON or (
                split == "heldout" and str(data["clip_names"][index]) in train_names
            ):
                raise ValueError(f"invalid split or short clip: {suffix}")
    policy = Playback()
    device = "cuda"
    names = list(clips)
    pairs = list(product(names, range(1, 32)))
    rt = H2MetatronMJLabRuntime(
        policy,
        num_envs=len(pairs),
        evaluation_actor="prior",
        evaluation_clips=tuple(clips.values()),
        randomized_eval=randomized,
        evaluation_motion=(
            pack(split),
            derived / "h2_supermimic_heldout_contact_repair_alignment_v1.json",
        )
        if split == "heldout"
        else None,
    )
    from src.tasks.supermimic.mdp import unflatten_state
    from src.tasks.supermimic.rotations import mat_to_quat

    policy.runtime = rt
    policy.head = [
        i
        for i, n in enumerate(rt.action_contract.metadata()["joint_names"])
        if n.startswith("head_")
    ]
    assert len(policy.head) == 2
    ids = torch.arange(rt.num_envs, device=device)
    clip_ids = {
        k: next(i for i, n in enumerate(rt.motion.names) if n.endswith(s))
        for k, s in clips.items()
    }
    starts = rt.motion.clip_start[[clip_ids[c] for c, m in pairs]]
    masks = torch.tensor(
        [[(m >> i) & 1 for i in range(5)] for _, m in pairs],
        device=device,
        dtype=torch.bool,
    )
    rt.evaluation_masks = masks
    for actor, epoch, frozen in [
        ("teacher", 11000, False),
        ("prior", 11000, False),
        ("prior", 12820, False),
        ("prior", 11000, True),
        ("prior", 12820, True),
    ]:
        domain = "randomized" if randomized else "nominal"
        tag = "teacher" if actor == "teacher" else f"{epoch}_{29 if frozen else 31}"
        dest = output / f"{split}_{domain}_{tag}.json"
        if dest.exists():
            continue
        policy.policy = torch.jit.load(
            str(output / f"prior_{epoch:06d}.ts"), map_location=device
        ).eval()
        policy.freeze_head = frozen
        rt.evaluation_actor = actor
        torch.manual_seed(43)
        rt.generator.manual_seed(43)
        rt.env.reset(ids, starts)
        active = torch.ones_like(ids, dtype=torch.bool)
        lengths = torch.zeros_like(ids)
        errors = torch.zeros(len(ids), 5, device=device)
        smooth = torch.zeros(len(ids), device=device)
        reasons = {
            k: torch.zeros_like(active)
            for k in ("tracking_failure", "plant_failure", "nonfoot_ground")
        }
        traces = {
            i: []
            for i, (case, mask) in enumerate(pairs)
            if mask == 31 and not randomized and not frozen
        }
        parity = 0.0
        for step in range(HORIZON):
            _, _, tr = rt.collect_step_with_transition()
            if actor == "prior" and not frozen:
                parity = max(parity, float((policy.qdes - tr["qdes"]).abs().max()))
                if parity > 2e-5:
                    raise ValueError(f"deployed q_des mismatch: {parity}")
            frame = tr["f"] + 1
            state = unflatten_state(tr["s1"])
            actual = rt.kinematics.forward(*state[:6])[0][:, :14]
            ref = rt.motion.body_p[frame, :14]
            errors += (actual - ref).norm(dim=-1)[:, rt.conditionable_indices] * active[
                :, None
            ]
            if step:
                smooth += (tr["qdes"] - previous).square().mean(-1) * active
            previous = tr["qdes"]
            for k in reasons:
                reasons[k] |= active & tr[k].bool()
            if traces:
                target_state = rt.motion.ref_state(frame)
                robot = torch.cat((state[0], mat_to_quat(state[1]), state[4]), -1)
                ghost = torch.cat(
                    (target_state[0], mat_to_quat(target_state[1]), target_state[4]), -1
                )
                for i, trace in traces.items():
                    if active[i]:
                        trace.append(
                            dict(
                                t=(step + 1) / 50,
                                robot=robot[i].tolist(),
                                reference=ghost[i].tolist(),
                                actual_xyz=actual[i].tolist(),
                                reference_xyz=ref[i].tolist(),
                            )
                        )
            lengths += active
            complete = (
                active & ~tr["term"]
                if step == HORIZON - 1
                else torch.zeros_like(active)
            )
            active &= ~tr["done"]
            if not active.any():
                break
            ended = tr["done"].nonzero().flatten()
            if len(ended):
                with torch.random.fork_rng(devices=[0]):
                    rt.env.reset(ended, starts[ended])
        rows = []
        for i, (case, mask) in enumerate(pairs):
            error = 100 * errors[i] / lengths[i]
            row = dict(
                case=case,
                clip=clips[case],
                mask=mask,
                seconds=int(lengths[i]) / 50,
                completed=bool(complete[i]),
                error_cm=error.tolist(),
                visible_error_cm=float(error[masks[i]].mean()),
                target_delta_rms_rad=float(
                    (smooth[i] / (lengths[i] - 1).clamp_min(1)).sqrt()
                ),
                failure=[k for k in reasons if reasons[k][i]],
            )
            rows.append(row)
            if i in traces:
                trace_path = output / "traces" / f"{split}_{case}_{tag}.json"
                trace_path.parent.mkdir(exist_ok=True)
                save(
                    trace_path,
                    dict(
                        frames=traces[i],
                        five=rt.conditionable_indices.tolist(),
                        result=dict(
                            first_failure_s=None if row["completed"] else row["seconds"]
                        ),
                    ),
                )
        save(
            dest,
            dict(
                actor=tag,
                split=split,
                domain=domain,
                seed=43,
                rows=rows,
                qdes_max_abs=parity if actor == "prior" and not frozen else None,
            ),
        )
        print(dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("split", choices=CLIPS)
    p.add_argument("--randomized", action="store_true")
    args = p.parse_args()
    run(args.output, args.split, args.randomized)
