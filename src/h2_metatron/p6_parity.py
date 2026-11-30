"""Compare native and serialized priors on identical physically observed inputs."""
import argparse
import json
from pathlib import Path

import torch

from .goal_contract import rebase_target_frames
from .mjlab_runtime import H2MetatronMJLabRuntime
from .model import MetatronStudent
from .p6_validate import CLIPS, save


@torch.inference_mode()
def check(directory, epoch):
    run = Path(__file__).resolve().parents[2] / "runs/h2_metatron_p5_v2_seed42"
    model = MetatronStudent().cuda().eval()
    checkpoint = torch.load(
        run / f"model_{epoch:06d}.pt", map_location="cpu", mmap=True, weights_only=False
    )
    model.load_state_dict(checkpoint["model"])
    policy = torch.jit.load(
        str(directory / f"prior_{epoch:06d}.ts"), map_location="cuda"
    ).eval()
    masks = (
        torch.arange(1, 32, device="cuda")[:, None]
        & (1 << torch.arange(5, device="cuda"))[None]
    ) != 0
    rt = H2MetatronMJLabRuntime(
        model,
        num_envs=31,
        evaluation_actor="prior",
        evaluation_clips=(CLIPS["train"]["straight"],),
    )
    rt.evaluation_masks = masks
    ids = torch.arange(31, device="cuda")
    rt.env.reset(ids, rt.motion.clip_start[0].expand_as(ids))
    errors = []

    def compare(module, args, out):
        prior = args[0]
        frame = rebase_target_frames(
            rt.env.f,
            rt.motion.clip_end[rt.motion.clip_id[rt.env.f]],
            rt.global_plan,
            0.02,
            rt.env.ep_step,
        )
        pos, rot, _, _ = rt.kinematics.forward(*rt.env.state()[:6])
        refs = rt.motion.body_p[frame.frames, :14]
        body = rt.conditionable_indices
        valid = rt.global_plan.body_masks[..., 0] & frame.frame_masks[..., None]
        cal = rt.env.xi[:, rt.calibration_index]
        raw, qdes = policy(
            prior.current.concatenated,
            prior.history,
            pos[:, body],
            rot[:, body],
            pos[:, :14, 2].amin(-1, keepdim=True),
            refs[:, :, body],
            rt.motion.body_R[frame.frames][:, :, body],
            refs[..., 2].amin(-1, keepdim=True),
            valid,
            frame.time_offsets,
            cal,
        )
        target = rt.action_contract.target(rt.mdp.policy_action(out.action), cal)
        errors.append(
            [float((raw - out.action).abs().max()), float((qdes - target).abs().max())]
        )

    hook = model.register_forward_hook(compare)
    for _ in range(10):
        rt.collect_step()
    hook.remove()
    maxima = torch.tensor(errors).amax(0).tolist()
    if max(maxima) > 1e-4:
        raise ValueError(f"native vs exported difference {maxima}")
    return dict(
        epoch=epoch,
        states=310,
        mask_count=31,
        max_raw_error=maxima[0],
        max_target_error_rad=maxima[1],
        grounding="identical native reference grounding for parity only; deployment evaluation uses supplied floor",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    save(
        args.directory / "export_parity.json",
        [check(args.directory, epoch) for epoch in (11000, 12820)],
    )
