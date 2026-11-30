"""Fixed initial-pelvis positions, policy goals and synchronized tracking metrics."""
from dataclasses import dataclass

import torch
from torch import Tensor

from .goal_contract import TargetPlan, build_global_goal_features
from .sensor_contract import heading_matrix


@dataclass(frozen=True)
class InitialPelvisFrame:
    """One session, Z up. Inputs to capture are gravity-aligned, with metres as units."""

    origin: Tensor
    axes: Tensor

    @classmethod
    def capture(cls, pelvis_position: Tensor, pelvis_rotation: Tensor):
        if pelvis_position.shape != (3,) or pelvis_rotation.shape != (3, 3):
            raise ValueError("expected one pelvis position and rotation")
        if pelvis_rotation[:2, 0].norm() < 1e-4:
            raise ValueError("initial forward axis needs a defined horizontal heading")
        return cls(pelvis_position.clone(), heading_matrix(pelvis_rotation).clone())

    def positions(self, points: Tensor) -> Tensor:
        return (points - self.origin) @ self.axes

    def rotations(self, rotations: Tensor) -> Tensor:
        return self.axes.T @ rotations


def encode_initial_pelvis_goals(
    estimated_xyz, estimated_rot, target_xyz, target_rot, plan: TargetPlan
):
    """All poses already in P0, five bodies in contract order. Keep the common Z origin."""
    indices = torch.arange(5, device=estimated_xyz.device)
    return build_global_goal_features(
        estimated_xyz,
        estimated_rot,
        target_xyz,
        target_rot,
        indices,
        plan,
        current_ground=torch.zeros_like(estimated_xyz[:, 0, :1]),
        target_ground=torch.zeros_like(target_xyz[:, :, 0, :1]),
    )


def position_metrics(actual: Tensor, target: Tensor, visible: Tensor) -> dict:
    """One episode, synchronized frames [T,5,3]; mask [T,5] for position only."""
    if actual.ndim != 3 or actual.shape[1:] != (5, 3) or target.shape != actual.shape:
        raise ValueError("expected matching [T,5,3] positions")
    if visible.shape != actual.shape[:2] or visible.dtype != torch.bool:
        raise ValueError("expected a [T,5] boolean position mask")
    distance = (target - actual).norm(dim=-1) * 100
    active = distance[visible]
    if not torch.isfinite(active).all():
        raise ValueError("nonfinite active position")
    return {
        "active_point_frames": active.numel(),
        "mean_cm": active.mean().item() if active.numel() else None,
        "p95_cm": active.quantile(0.95).item() if active.numel() else None,
        "by_point_mean_cm": [
            distance[:, i][visible[:, i]].mean().item() if visible[:, i].any() else None
            for i in range(5)
        ],
    }


class SupportOdometry:
    """50 Hz pelvis displacement from persistent foot support, encoders and IMU."""
    def __init__(self, count, device):
        self.xyz = torch.zeros(count, 3, device=device)
        self.velocity = torch.zeros_like(self.xyz)
        self.yaw = torch.zeros(count, device=device)
        self.previous_feet = torch.zeros(count, 2, 3, device=device)
        self.previous_support = torch.zeros(count, 2, dtype=torch.bool, device=device)

    def update(self, kin, snapshot, feet, support, fresh, dt=0.02):
        tilt = snapshot["root_rotation"]
        gyro = snapshot["gyro"]
        # For Rz(yaw) Ry(pitch) Rx(roll), vertical angular velocity
        # also contains roll rate. The second and third gyro axes isolate yaw rate.
        cos_pitch = tilt[:, 0, 0].clamp_min(0.15)
        yaw_rate = (tilt[:, 2, 1:] * gyro[:, 1:]).sum(-1) / cos_pitch.square()
        self.yaw = torch.where(fresh, 0.0, self.yaw + dt * yaw_rate)
        c, s = self.yaw.cos(), self.yaw.sin()
        zero, one = torch.zeros_like(c), torch.ones_like(c)
        yaw_matrix = torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(-1, 3, 3)
        rotation = yaw_matrix @ tilt
        zero3 = torch.zeros_like(self.xyz)
        positions, rotations, _, _ = kin.forward(zero3, rotation, zero3, zero3,
                                                snapshot["joint_position"], snapshot["joint_velocity"])
        feet_xyz = positions[:, feet]
        continuous = (self.previous_support & support & ~fresh[:, None]).float()
        count = continuous.sum(-1, keepdim=True)
        delta = (continuous[..., None] * (self.previous_feet - feet_xyz)).sum(1) / count.clamp_min(1)
        delta = torch.where(count > 0, delta, dt * self.velocity)
        self.xyz = torch.where(fresh[:, None], 0.0, self.xyz + delta)
        self.velocity = torch.where(fresh[:, None], 0.0, delta / dt)
        self.previous_feet = feet_xyz
        self.previous_support = support
        return self.xyz[:, None] + positions, rotations
