from __future__ import annotations

import torch

from h2_metatron.goal_contract import NUM_FUTURE_SLOTS, sample_target_plan
from h2_metatron.input_builder import (
    PRIVILEGED_FUTURE_OFFSETS,
    SensorHistory,
    SimulationState,
    build_motion_inputs,
)
from h2_metatron.style_contract import sample_style_plan

from test_sensor_contract import FakeKinematics, INDICES


class FakeMotion:
    def __init__(self) -> None:
        frames, bodies = 12, 6
        self.body_p = torch.zeros(frames, bodies, 3)
        self.body_p[..., 0] = torch.arange(frames)[:, None] * 0.01
        self.body_R = torch.eye(3).expand(frames, bodies, -1, -1).clone()
        self.body_v = torch.zeros_like(self.body_p)
        self.body_v[..., 0] = 0.5
        self.body_w = torch.zeros_like(self.body_p)
        self.root_p = self.body_p[:, 0]
        self.root_R = self.body_R[:, 0]
        self.clip_id = torch.zeros(frames, dtype=torch.long)
        self.clip_end = torch.tensor((frames - 1,))


def test_unified_builder_clamps_motion_and_separates_prior_from_posterior() -> None:
    batch, previous, bodies = 2, 8, 6
    frames = torch.tensor((2, 11))
    joint_position = torch.zeros(batch, 31)
    joint_velocity = torch.zeros_like(joint_position)
    root_rotation = torch.eye(3).expand(batch, -1, -1).clone()
    body_position = torch.zeros(batch, bodies, 3)
    body_rotation = torch.eye(3).expand(batch, bodies, -1, -1).clone()
    simulation = SimulationState(
        body_position=body_position,
        body_rotation=body_rotation,
        body_linear_velocity=torch.zeros_like(body_position),
        body_angular_velocity=torch.zeros_like(body_position),
        joint_position=joint_position,
        joint_velocity=joint_velocity,
        root_rotation=root_rotation,
        root_local_angular_velocity=torch.zeros(batch, 3),
        last_action=torch.zeros_like(joint_position),
        ground_height=torch.zeros(batch),
    )
    history = SensorHistory(
        joint_position=joint_position[:, None].expand(-1, previous, -1).clone(),
        joint_velocity=joint_velocity[:, None].expand(-1, previous, -1).clone(),
        root_rotation=root_rotation[:, None].expand(-1, previous, -1, -1).clone(),
        root_local_angular_velocity=torch.zeros(batch, previous, 3),
        incoming_action=torch.zeros(batch, previous, 31),
    )
    global_plan = sample_target_plan(
        batch,
        "cpu",
        torch.Generator().manual_seed(1),
        profile_probabilities=(1, 0, 0),
        stream_probability=1.0,
    )
    local_plan = sample_target_plan(
        batch,
        "cpu",
        torch.Generator().manual_seed(2),
        profile_probabilities=(1, 0, 0),
        stream_probability=1.0,
    )
    style_plan = sample_style_plan(
        batch,
        "cpu",
        torch.Generator().manual_seed(3),
        visible_frame_count_probabilities=(0, 0, 0, 0, 0, 1),
    )
    built = build_motion_inputs(
        FakeMotion(),
        FakeKinematics(),
        frames,
        simulation,
        history,
        INDICES,
        global_plan,
        local_plan,
        style_plan,
        torch.ones(batch, 1, dtype=torch.bool),
    )
    assert built.prior.current.concatenated.shape == (batch, 144)
    assert built.prior.global_target_poses.shape == (batch, NUM_FUTURE_SLOTS, 60)
    assert built.prior.local_target_poses.shape == (batch, NUM_FUTURE_SLOTS, 45)
    assert built.posterior.mimic_target_poses.shape == (
        batch,
        len(PRIVILEGED_FUTURE_OFFSETS) * bodies * 24,
    )
    assert not built.prior.global_target_frame_masks[1].any()
    assert not built.prior.local_target_frame_masks[1].any()


def test_prior_dataclass_does_not_publish_privileged_fields() -> None:
    from h2_metatron.input_builder import PriorInputs

    names = tuple(PriorInputs.__dataclass_fields__)
    assert "posterior" not in names
    assert not any("privileged" in name or "full_reference" in name for name in names)
