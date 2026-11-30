"""Versioned mapping between policy outputs and physical X1 joint targets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .robot_contract import EMBODIMENT, JOINT_NAMES, source_model


def _h2_mapped_action_scale(name: str) -> float:
    if any(token in name for token in ("hip_", "knee")):
        return .45
    if "ankle_roll" in name:
        return .11875
    if "ankle_pitch" in name:
        return .4125
    if name.startswith("waist_"):
        return .20
    if name.startswith("neck_"):
        return .25
    if any(token in name for token in ("shoulder_", "elbow", "wrist_roll")):
        return .3375
    if "wrist_yaw" in name:
        return .3125

    raise ValueError(f"No H2 action-scale mapping for X1 joint: {name}")


class H2ReferenceResidualTargetContract:
    """H2 MDP action semantics mapped onto X1's joints and actuator scales."""

    version = "x1-h2-reference-residual-v1"

    def __init__(self, device: str | torch.device):
        model = source_model()
        self.scale = torch.tensor(
            [_h2_mapped_action_scale(name) for name in JOINT_NAMES], device=device
        )
        limits = torch.as_tensor(
            np.stack([model.joint(name).range.copy() for name in JOINT_NAMES]),
            device=device,
            dtype=self.scale.dtype,
        )
        self.physical_lo = limits[:, 0]
        self.physical_hi = limits[:, 1]

    def target(
        self, action: torch.Tensor, reference: torch.Tensor
    ) -> torch.Tensor:
        return reference + self.scale * action

    def target_with_overflow(
        self, action: torch.Tensor, reference: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        target = self.target(action, reference)
        overflow = torch.maximum(
            target - self.physical_hi,
            self.physical_lo - target,
        ).clamp_min(0.)
        return target, overflow

    def metadata(self) -> dict:
        return {
            "version": self.version,
            "formula": "q_des = q_ref + scale * action",
            "distribution": "unsquashed_unclipped_gaussian",
            "scale_source": "H2 281.5k semantic joint groups mapped 31D to X1 30D",
            "joint_names": list(JOINT_NAMES),
            "scale": self.scale.detach().cpu().tolist(),
            "physical_lo": self.physical_lo.detach().cpu().tolist(),
            "physical_hi": self.physical_hi.detach().cpu().tolist(),
        }


class AsymmetricTargetContract:
    def __init__(self, path: str | Path, device: str | torch.device):
        self.version = f"{EMBODIMENT}-asymmetric-bounded-target-v2"
        self.path = Path(path).resolve()
        payload = self.path.read_bytes()
        config = json.loads(payload)
        joints = config.get("joints", [])
        names = tuple(item.get("joint") for item in joints)
        if names != JOINT_NAMES:
            raise ValueError("V2 action bounds joint order does not match the robot model")

        self.sha256 = hashlib.sha256(payload).hexdigest()
        self.temperature = float(config.get("temperature", 0.0))
        if self.temperature <= 0:
            raise ValueError("V2 action temperature must be positive")

        tensor = lambda key: torch.tensor([float(item[key]) for item in joints], device=device)
        self.default = tensor("default")
        self.lo = tensor("target_lo")
        self.hi = tensor("target_hi")
        self.physical_lo = tensor("physical_lo")
        self.physical_hi = tensor("physical_hi")
        self.negative_span = self.default - self.lo
        self.positive_span = self.hi - self.default
        if not torch.all(self.negative_span >= 0) or not torch.all(self.positive_span >= 0):
            raise ValueError("V2 action bounds must contain every default position")

    def squash(self, raw_action: torch.Tensor) -> torch.Tensor:
        return torch.tanh(raw_action / self.temperature)

    def delta(self, action: torch.Tensor) -> torch.Tensor:
        return torch.where(action >= 0, action * self.positive_span, action * self.negative_span)

    def target(self, action: torch.Tensor, calibration: torch.Tensor) -> torch.Tensor:
        return self.target_with_clamp(action, calibration)[1]

    def target_with_clamp(self, action: torch.Tensor, calibration: torch.Tensor):
        sent = self.default + calibration + self.delta(action)
        safe = torch.maximum(torch.minimum(sent, self.physical_hi), self.physical_lo)
        return sent, safe

    def metadata(self) -> dict:
        return {
            "version": self.version,
            "path": str(self.path),
            "sha256": self.sha256,
            "temperature": self.temperature,
            "joint_names": list(JOINT_NAMES),
            "target_lo": self.lo.detach().cpu().tolist(),
            "target_hi": self.hi.detach().cpu().tolist(),
            "physical_lo": self.physical_lo.detach().cpu().tolist(),
            "physical_hi": self.physical_hi.detach().cpu().tolist(),
        }
