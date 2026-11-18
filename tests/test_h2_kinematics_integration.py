from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys

import numpy as np
import torch

from h2_metatron.goal_contract import sample_target_plan
from h2_metatron.input_builder import SensorHistory, SimulationState, build_motion_inputs
from h2_metatron.sensor_contract import (
    CURRENT_STATE_DIM,
    HISTORY_TOKEN_DIM,
    build_current_sensor_inputs,
    build_history_tokens,
)
from h2_metatron.style_contract import sample_style_plan


def test_real_h2_kinematics_satisfies_sensor_contract() -> None:
    asset_root = Path(
        os.environ.get(
            "XEE_TELEOP_RL_ROOT",
            Path(__file__).resolve().parents[2] / "xee-teleop-rl",
        )
    ).resolve()
    mjlab_root = asset_root / "rl_training" / "mjlab"
    if not mjlab_root.is_dir():
        raise FileNotFoundError(
            "real H2 integration requires XEE_TELEOP_RL_ROOT or sibling xee-teleop-rl"
        )

    os.environ["XEE_SUPERMIMIC_EMBODIMENT"] = "h2"
    sys.path.insert(0, str(mjlab_root))
    try:
        kinematics_module = importlib.import_module("src.tasks.supermimic.kinematics")
        robot_module = importlib.import_module("src.tasks.supermimic.robot_contract")
        kinematics = kinematics_module.Kinematics("cpu")
        conditionable_names = (
            "pelvis",
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
            "left_ankle_pitch_link",
            "right_ankle_pitch_link",
        )
        conditionable_indices = torch.tensor(
            [robot_module.TRACKED_BODIES.index(name) for name in conditionable_names]
        )
    finally:
        sys.path.pop(0)

    batch = 2
    joint_position = torch.zeros(batch, 31)
    joint_velocity = torch.zeros_like(joint_position)
    root_rotation = torch.eye(3).expand(batch, -1, -1).clone()
    root_angular_velocity = torch.zeros(batch, 3)
    last_action = torch.zeros_like(joint_position)
    current = build_current_sensor_inputs(
        kinematics,
        joint_position,
        joint_velocity,
        root_rotation,
        root_angular_velocity,
        last_action,
        conditionable_indices,
    )
    assert current.concatenated.shape == (batch, CURRENT_STATE_DIM)
    assert torch.isfinite(current.concatenated).all()

    previous = 8
    history = build_history_tokens(
        kinematics,
        joint_position[:, None].expand(-1, previous, -1).clone(),
        joint_velocity[:, None].expand(-1, previous, -1).clone(),
        root_rotation[:, None].expand(-1, previous, -1, -1).clone(),
        root_angular_velocity[:, None].expand(-1, previous, -1).clone(),
        last_action[:, None].expand(-1, previous, -1).clone(),
        conditionable_indices,
        dt=0.02,
    )
    assert history.shape == (batch, 5, HISTORY_TOKEN_DIM)
    assert torch.isfinite(history).all()


def test_real_h2_motionlib_satisfies_unified_input_builder(tmp_path: Path) -> None:
    asset_root = Path(
        os.environ.get(
            "XEE_TELEOP_RL_ROOT",
            Path(__file__).resolve().parents[2] / "xee-teleop-rl",
        )
    ).resolve()
    mjlab_root = asset_root / "rl_training" / "mjlab"
    if not mjlab_root.is_dir():
        raise FileNotFoundError(
            "real H2 integration requires XEE_TELEOP_RL_ROOT or sibling xee-teleop-rl"
        )

    os.environ["XEE_SUPERMIMIC_EMBODIMENT"] = "h2"
    sys.path.insert(0, str(mjlab_root))
    try:
        kinematics_module = importlib.import_module("src.tasks.supermimic.kinematics")
        motion_module = importlib.import_module("src.tasks.supermimic.motion")
        robot_module = importlib.import_module("src.tasks.supermimic.robot_contract")
        kinematics = kinematics_module.Kinematics("cpu")
        conditionable_names = (
            "pelvis",
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
            "left_ankle_pitch_link",
            "right_ankle_pitch_link",
        )
        conditionable_indices = torch.tensor(
            [robot_module.TRACKED_BODIES.index(name) for name in conditionable_names]
        )
        frame_count = 40
        root_position = np.zeros((1, frame_count, 3), dtype=np.float32)
        root_position[..., 2] = 1.0
        root_position[0, :, 0] = np.arange(frame_count, dtype=np.float32) * 0.01
        root_quaternion = np.zeros((1, frame_count, 4), dtype=np.float32)
        root_quaternion[..., 0] = 1.0
        packed = tmp_path / "h2_motionlib_contract_clip.npz"
        np.savez_compressed(
            packed,
            joint_names=np.asarray(robot_module.JOINT_NAMES),
            fps=np.asarray(50.0, dtype=np.float32),
            lengths=np.asarray((frame_count,), dtype=np.int64),
            clip_names=np.asarray(("contract_clip",)),
            q=np.zeros((1, frame_count, 31), dtype=np.float32),
            root_pos=root_position,
            root_quat=root_quaternion,
        )
        motion = motion_module.MotionLib([str(packed)], kinematics, "cpu")
    finally:
        sys.path.pop(0)

    batch, previous = 2, 8
    frames = torch.tensor((0, frame_count - 1))
    body_position = motion.body_p[frames]
    body_rotation = motion.body_R[frames]
    joint_position = motion.q[frames]
    joint_velocity = motion.qd[frames]
    root_rotation = motion.root_R[frames]
    simulation = SimulationState(
        body_position=body_position,
        body_rotation=body_rotation,
        body_linear_velocity=motion.body_v[frames],
        body_angular_velocity=motion.body_w[frames],
        joint_position=joint_position,
        joint_velocity=joint_velocity,
        root_rotation=root_rotation,
        root_local_angular_velocity=motion.root_w_local[frames],
        last_action=torch.zeros(batch, 31),
        ground_height=torch.zeros(batch),
    )
    history = SensorHistory(
        joint_position=joint_position[:, None].expand(-1, previous, -1).clone(),
        joint_velocity=joint_velocity[:, None].expand(-1, previous, -1).clone(),
        root_rotation=root_rotation[:, None].expand(-1, previous, -1, -1).clone(),
        root_local_angular_velocity=motion.root_w_local[frames, None]
        .expand(-1, previous, -1)
        .clone(),
        incoming_action=torch.zeros(batch, previous, 31),
    )
    global_plan = sample_target_plan(
        batch,
        "cpu",
        torch.Generator().manual_seed(11),
        profile_probabilities=(1, 0, 0),
        stream_probability=1.0,
    )
    local_plan = sample_target_plan(
        batch,
        "cpu",
        torch.Generator().manual_seed(12),
        profile_probabilities=(1, 0, 0),
        stream_probability=1.0,
    )
    style_plan = sample_style_plan(
        batch,
        "cpu",
        torch.Generator().manual_seed(13),
        visible_frame_count_probabilities=(0, 0, 0, 0, 0, 1),
    )
    inputs = build_motion_inputs(
        motion,
        kinematics,
        frames,
        simulation,
        history,
        conditionable_indices,
        global_plan,
        local_plan,
        style_plan,
        torch.ones(batch, 1, dtype=torch.bool),
    )
    assert inputs.prior.current.concatenated.shape == (batch, CURRENT_STATE_DIM)
    assert inputs.prior.history.shape == (batch, 5, HISTORY_TOKEN_DIM)
    assert torch.isfinite(inputs.posterior.concatenated).all()
    assert not inputs.prior.global_target_frame_masks[1].any()
