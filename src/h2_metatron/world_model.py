"""Strict adapter for the existing H2 action-aligned world model candidate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from .asset_audit import sha256


CHECKPOINT_SCHEMA = "h2_anybody_stage2_aligned_world_model_v1"
CONTRACT_SCHEMA = "h2_anybody_stage2_world_model_contract_v1"
STATE_CONTRACT = "p3_R9_v3_w3_q31_qd31"
ACTION_CONTRACT = (
    "executed physical q_des31 radians after SONIC29 clamp/scale/default mapping"
)


class H2WorldModel(nn.Module):
    """Inference adapter whose input is the physical 31-joint target in radians."""

    def __init__(self, runtime: Any, checkpoint_path: Path, expected_sha256: str) -> None:
        super().__init__()
        checkpoint_path = checkpoint_path.expanduser().resolve()
        if sha256(checkpoint_path) != expected_sha256:
            raise ValueError("world-model checkpoint hash differs from the fixed contract")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=runtime.device,
            weights_only=False,
        )
        from src.algorithms.supermimic.networks import WorldModel
        from src.tasks.supermimic.randomization import CONTEXT_FEATURE_DIM
        from src.tasks.supermimic.robot_contract import JOINT_NAMES

        schema = checkpoint.get("schema")
        contract = checkpoint.get("contract", {})
        if schema == CHECKPOINT_SCHEMA:
            expected = {
                "schema": CONTRACT_SCHEMA,
                "state": STATE_CONTRACT,
                "action": ACTION_CONTRACT,
                "joint_order": list(JOINT_NAMES),
                "window": 8,
            }
            self.context_mode = "zero_legacy"
        elif schema == "xee.h2-metatron.world-model.v1":
            expected = {
                "state": STATE_CONTRACT,
                "action": "exact executed physical q_des31 radians",
                "context": "normalize_xi(exact Metatron domain randomization context)",
                "window": 8,
            }
            self.context_mode = "normalized_xi"
        else:
            raise ValueError(f"unexpected world-model schema: {schema!r}")

        for name, value in expected.items():
            if contract.get(name) != value:
                raise ValueError(
                    f"world-model contract mismatch for {name}: "
                    f"{contract.get(name)!r} != {value!r}"
                )

        self.checkpoint_path = checkpoint_path
        self.checkpoint_sha256 = expected_sha256
        self.iteration = int(checkpoint["iteration"])
        self.validation_metrics = dict(checkpoint.get("metrics", {}))
        self.context_dim = int(CONTEXT_FEATURE_DIM - 1)
        self.model = WorldModel().to(runtime.device)
        self.model.load_state_dict(checkpoint["world_model_state_dict"], strict=True)
        self.model.eval()
        self.model.requires_grad_(False)

    def step(
        self,
        state: tuple[Tensor, ...],
        q_des: Tensor,
        xi: Tensor | None = None,
    ) -> tuple[Tensor, ...]:
        if q_des.ndim != 2 or q_des.shape[-1] != 31:
            raise ValueError(f"expected [batch, 31] q_des, got {tuple(q_des.shape)}")

        if self.context_mode == "normalized_xi":
            if xi is None:
                raise ValueError("Metatron world model requires the exact xi context")

            from src.tasks.supermimic.randomization import normalize_xi

            context = normalize_xi(xi)
        else:
            context = torch.zeros(
                q_des.shape[0],
                self.context_dim,
                dtype=q_des.dtype,
                device=q_des.device,
            )

        return self.model.step(state, q_des, context)

    def state_error(
        self,
        prediction: tuple[Tensor, ...],
        target: tuple[Tensor, ...],
    ) -> Tensor:
        return self.model.state_error(prediction, target)
