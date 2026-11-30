"""Standalone deterministic P6 policy for global Cartesian command streams."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from .asset_audit import DEFAULT_CONTRACT, resolve_asset_root
from .goal_contract import TargetPlan, build_global_goal_features
from .initial_pelvis import encode_initial_pelvis_goals
from .input_builder import PriorInputs
from .model import MetatronStudent
from .sensor_contract import CurrentSensorInputs
from .style_contract import StyleFeatures


class GlobalCartesianPolicy(nn.Module):
    def __init__(self, student, bounds, initial_pelvis=False):
        super().__init__()
        self.initial_pelvis = initial_pelvis
        self.student = student
        joints = bounds["joints"]
        for name in ("default", "target_lo", "target_hi", "physical_lo", "physical_hi"):
            self.register_buffer(
                name, torch.tensor([j[name] for j in joints], dtype=torch.float32)
            )
        self.temperature = float(bounds["temperature"])
        self.register_buffer("identity", torch.eye(3))
        self.register_buffer("five", torch.arange(5))

    def forward(
        self,
        current,
        history,
        robot_xyz,
        robot_rotation,
        robot_ground,
        target_xyz,
        target_rotation,
        target_ground,
        visible,
        times,
        calibration,
    ):
        # Both grounding heights are supplied in the same world coordinate system as the poses.
        # The command source supplies target_ground independently of any hidden reference limbs.
        batch = current.shape[0]
        flags = visible.bool()
        masks = flags if self.initial_pelvis else flags[..., None].expand(-1, -1, -1, 2)
        position, orientation = masks.unbind(-1)
        eye = self.identity
        target_xyz = torch.where(
            position[..., None], target_xyz, torch.zeros_like(target_xyz)
        )
        target_rotation = torch.where(orientation[..., None, None], target_rotation, eye)
        slots = (position | orientation).any(-1)
        plan = TargetPlan(
            times,
            masks,
            slots,
            slots[:, 0].long(),
            position[:, :, :1].expand(-1, -1, 2),
            torch.stack((orientation[:, :, 0], torch.zeros_like(slots)), -1),
        )
        if self.initial_pelvis:
            poses, masks = encode_initial_pelvis_goals(robot_xyz, robot_rotation, target_xyz, target_rotation, plan)
        else:
            poses, masks = build_global_goal_features(
                robot_xyz,
                robot_rotation,
                target_xyz,
                target_rotation,
                self.five,
                plan,
                current_ground=robot_ground,
                target_ground=target_ground,
            )
        zeros = current.new_zeros
        blank = torch.zeros_like(slots)
        inputs = PriorInputs(
            CurrentSensorInputs(current[:, :45], current[:, 45:113], current[:, 113:]),
            history,
            poses,
            masks,
            times,
            slots,
            zeros((batch, 5, 45)),
            zeros((batch, 5, 10)),
            zeros((batch, 5)),
            blank,
            StyleFeatures(
                zeros((batch, 5, 45)),
                zeros((batch, 5, 30)),
                zeros((batch, 5, 11)),
                blank,
            ),
            zeros((batch, 2)),
            blank[:, :1],
        )
        mu, logvar = self.student._prior_distribution(inputs)
        z = self.student.sample_spherical_latent(mu, logvar, torch.zeros_like(mu))
        raw, _ = self.student._decode(current, z)
        action = torch.tanh(raw / self.temperature)
        delta = (
            torch.where(
                action >= 0,
                self.target_hi - self.default,
                self.default - self.target_lo,
            )
            * action
        )
        qdes = torch.maximum(
            torch.minimum(self.default + calibration + delta, self.physical_hi),
            self.physical_lo,
        )
        return raw, qdes


def examples(n, initial_pelvis=False):
    z = torch.zeros
    return (
        z(n, 144),
        z(n, 5, 145),
        z(n, 5, 3),
        torch.eye(3).expand(n, 5, 3, 3),
        z(n, 1),
        z(n, 5, 5, 3),
        torch.eye(3).expand(n, 5, 5, 3, 3),
        z(n, 5, 1),
        torch.ones((n, 5, 5, 2) if initial_pelvis else (n, 5, 5), dtype=torch.bool),
        torch.arange(1, 6).expand(n, -1) * 0.02,
        z(n, 31),
    )


def export(checkpoint, output):
    torch.set_num_threads(4)
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    student = MetatronStudent().eval()
    student.load_state_dict(state["model"])
    for name in (
        "posterior_normalizer",
        "posterior_encoder",
        "encoder_mu_head",
        "encoder_logvar_head",
    ):
        delattr(student, name)
    bounds = json.loads(
        (
            resolve_asset_root(None)
            / json.loads(DEFAULT_CONTRACT.read_text())["action_contract"]["path"]
        ).read_text()
    )
    initial_pelvis = state["contract"].get("goal_frame") == "initial_pelvis_support_fk_v1"
    policy = GlobalCartesianPolicy(student, bounds, initial_pelvis).eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        traced = torch.jit.freeze(
            torch.jit.trace(policy, examples(2, initial_pelvis), check_trace=False)
        )
        tmp = output.with_suffix(".tmp")
        traced.save(str(tmp))
        loaded = torch.jit.load(str(tmp))
        for n in (1, 7):
            args = list(examples(n, initial_pelvis))
            args[0].normal_()
            args[1].normal_()
            args[5].normal_()
            args[6] = args[6].clone()
            args[8].random_(2)
            before = loaded(*args)
            for x, y in zip(before, policy(*args)):
                torch.testing.assert_close(x, y, atol=2e-5, rtol=2e-5)
            args[5][~(args[8][..., 0] if initial_pelvis else args[8])] = 100.0
            args[6][~(args[8][..., 1] if initial_pelvis else args[8])] = -10.0
            for x, y in zip(before, loaded(*args)):
                torch.testing.assert_close(x, y)
        if torch.cuda.is_available():
            gpu = torch.jit.load(str(tmp), map_location="cuda")
            gpu_args = tuple(value.cuda() for value in examples(3, initial_pelvis))
            for x, y in zip(gpu(*gpu_args), policy.cuda()(*gpu_args)):
                torch.testing.assert_close(x, y, atol=2e-5, rtol=2e-5)
        tmp.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    export(args.checkpoint, args.output)
