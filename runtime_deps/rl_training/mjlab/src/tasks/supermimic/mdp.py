"""Analytic MDP heads shared by the simulator and the world model (paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: pelvis position, rotation matrix, world linear/angular
velocity of the pelvis link frame, joint positions and velocities.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os

import mujoco
import numpy as np
import torch

from .kinematics import Kinematics
from .motion import CONTROL_DT, MotionLib
from .rotations import mat_to_6d, quat_to_mat, mat_to_quat, rot_angle_sq, yaw_mat, so3_exp, so3_log

from .robot_contract import (
    FOOT_BODY_NAMES, JOINT_NAMES, NUM_J, TRACKED_BODIES, action_scale,
    source_model,
)
from .randomization import XI_DIM, CONTEXT_FEATURE_DIM, normalize_xi, gravity_plane, context_features, CALIBRATION

GAP_DIM = 2 * NUM_J if os.environ.get("XEE_SUPERMIMIC_RUNTIME_X1") == "1" else 0
STATE_DIM = 13 + 2 * NUM_J + GAP_DIM
OBS_DIM = 3 * NUM_J + 12

# Table A.1 sensor noise (uniform half-widths), plus the reference-relative orientation
OBS_NOISE = torch.cat(
    (
        torch.full((NUM_J,), 0.01),
        torch.full((NUM_J,), 0.5),
        torch.full((3,), 0.2),
        torch.full((3,), 0.05),
        torch.zeros(NUM_J),
        torch.full((6,), 0.05),
    )
)
# normalization of the obs before the policy (qd and angular velocity are large)
OBS_SCALE = torch.cat(
    (torch.ones(NUM_J), torch.full((NUM_J,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(NUM_J), torch.ones(6))
)
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT
ACTION_LIMIT = 20.0


def clip_actions(action: torch.Tensor) -> torch.Tensor:
    """Shared command domain for collection, imagination, evaluation and feedback."""
    return action.clamp(-ACTION_LIMIT, ACTION_LIMIT)


def exploration_actions(action: torch.Tensor, noise_std: float, deterministic_mask: torch.Tensor) -> torch.Tensor:
    """Keep selected worlds free of action noise; bound the actual executed command.

    Draw the same full noise tensor even for a zero/all-world mask, preserving the
    original collector's RNG consumption. Observation and physics noise are separate.
    """
    noise = noise_std * torch.randn_like(action)
    noise = noise.masked_fill(deterministic_mask[:, None], 0.)
    return clip_actions(action + noise)


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_target_error: float = 0.0
    w_initial_action: float | None = None  # initial weight; reference depends on control_cost_space
    control_cost_space: str = "action"  # legacy checkpoint semantics; joint_target uses radian deltas
    w_neck_reference: float = 0.0
    w_head_orientation: float = 0.0
    w_ankle_target_error: float = 0.0
    w_ankle_target_excess: float = 0.0
    ankle_target_step_threshold: float = math.radians(3.)
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    foot_orientation_weight: float = 1.0
    foot_position_weight: float = 1.0
    w_foot_slip: float = 0.0
    foot_slip_mode: str = 'reference'
    w_foot_spin: float = 0.0
    foot_slip_linear_tail: float = 0.0
    foot_slip_deadzone: float = 0.0
    foot_slip_speed_scale: float = 0.1
    foot_slip_normalize_by_contact_count: bool = False
    w_stance_anchor_drift: float = 0.0
    stance_anchor_mode: str = 'match_slip'
    stance_anchor_deadzone: float = 0.02
    stance_anchor_distance_scale: float = 0.05
    stance_anchor_max_normalized_drift: float = 3.0
    w_reference_contact_phase: float = 0.0
    w_instanttrack_contact: float = 0.0
    instanttrack_contact_height: float = 0.038
    instanttrack_contact_temperature: float = 0.005
    instanttrack_slip_speed_scale: float = 0.3

    def __post_init__(self):
        for name in ('w_target_error', 'w_neck_reference', 'w_head_orientation', 'w_ankle_target_error', 'w_ankle_target_excess'):
            value = getattr(self, name)
            if not math.isfinite(value) or value > 0:
                raise ValueError(f'{name} must be finite and nonpositive')
        if not math.isfinite(self.ankle_target_step_threshold) or self.ankle_target_step_threshold <= 0:
            raise ValueError('ankle_target_step_threshold must be finite and positive')
        if (self.w_ankle_target_error or self.w_ankle_target_excess) and self.control_cost_space != 'joint_target':
            raise ValueError('Ankle target penalties require joint_target control cost')
        if self.control_cost_space not in ("action", "joint_target"):
            raise ValueError("control_cost_space must be action or joint_target")
        if self.control_cost_space == "joint_target" and self.w_initial_action is None:
            raise ValueError("joint_target cost requires an explicit initial weight")
        if self.w_initial_action is not None and (not math.isfinite(self.w_initial_action) or self.w_initial_action >= 0):
            raise ValueError("w_initial_action must be finite and negative, or None")
        if not math.isfinite(self.foot_position_weight) or self.foot_position_weight <= 0:
            raise ValueError('foot_position_weight must be finite and positive')
        if not math.isfinite(self.foot_orientation_weight) or self.foot_orientation_weight <= 0:
            raise ValueError('foot_orientation_weight must be finite and positive')
        if not math.isfinite(self.w_foot_slip) or self.w_foot_slip > 0:
            raise ValueError('w_foot_slip must be finite and nonpositive')
        if self.foot_slip_mode not in (
                'reference', 'reference_phase', 'contact', 'support_reference', 'actual_contact'):
            raise ValueError('Unknown foot_slip_mode')
        if not math.isfinite(self.w_foot_spin) or self.w_foot_spin > 0:
            raise ValueError('w_foot_spin must be finite and nonpositive')
        if self.w_foot_spin and self.foot_slip_mode not in (
                'reference_phase', 'contact', 'support_reference', 'actual_contact'):
            raise ValueError('Foot spin requires contact mode')
        if not math.isfinite(self.foot_slip_linear_tail) or self.foot_slip_linear_tail < 0:
            raise ValueError('foot_slip_linear_tail must be finite and nonnegative')
        if self.foot_slip_linear_tail and (self.foot_slip_mode != 'contact' or self.w_foot_slip == 0):
            raise ValueError('Linear slip tail requires an active contact slip penalty')
        if not math.isfinite(self.foot_slip_deadzone) or self.foot_slip_deadzone < 0:
            raise ValueError('foot_slip_deadzone must be finite and nonnegative')
        if not math.isfinite(self.foot_slip_speed_scale) or self.foot_slip_speed_scale <= 0:
            raise ValueError('foot_slip_speed_scale must be finite and positive')
        if not math.isfinite(self.w_stance_anchor_drift) or self.w_stance_anchor_drift > 0:
            raise ValueError('w_stance_anchor_drift must be finite and nonpositive')
        if self.stance_anchor_mode not in ('match_slip', 'actual_contact', 'reference_phase'):
            raise ValueError('Unknown stance anchor mode')
        if (not math.isfinite(self.stance_anchor_deadzone) or self.stance_anchor_deadzone < 0
                or not math.isfinite(self.stance_anchor_distance_scale) or self.stance_anchor_distance_scale <= 0
                or not math.isfinite(self.stance_anchor_max_normalized_drift)
                or self.stance_anchor_max_normalized_drift <= 0):
            raise ValueError('Invalid stance anchor scaling')
        if not math.isfinite(self.w_reference_contact_phase) or self.w_reference_contact_phase < 0:
            raise ValueError('w_reference_contact_phase must be finite and nonnegative')
        if not math.isfinite(self.w_instanttrack_contact) or self.w_instanttrack_contact < 0:
            raise ValueError('w_instanttrack_contact must be finite and nonnegative')
        if not math.isfinite(self.instanttrack_contact_height) or self.instanttrack_contact_height <= 0:
            raise ValueError('instanttrack_contact_height must be finite and positive')
        if (not math.isfinite(self.instanttrack_contact_temperature)
                or self.instanttrack_contact_temperature <= 0):
            raise ValueError('instanttrack_contact_temperature must be finite and positive')
        if (not math.isfinite(self.instanttrack_slip_speed_scale)
                or self.instanttrack_slip_speed_scale <= 0):
            raise ValueError('instanttrack_slip_speed_scale must be finite and positive')
        if self.w_stance_anchor_drift and self.foot_slip_mode not in ('reference_phase', 'actual_contact'):
            raise ValueError('Stance anchor requires reference-phase or actual-contact mode')
        if self.w_reference_contact_phase and self.foot_slip_mode != 'actual_contact':
            raise ValueError('Reference contact phase match requires actual-contact mode')

    @classmethod
    def from_dict(cls, values):
        """Read zero-valued obsolete metadata in existing support checkpoints.

        The removed objectives cannot be constructed or executed. Nonzero
        obsolete values are rejected rather than silently changing a policy's
        saved reward definition. New checkpoints contain no obsolete fields.
        """
        values = dict(values)
        for key in ('w_foot_height', 'w_foot_position', 'w_swing_velocity'):
            if values.pop(key, 0.) != 0.:
                raise ValueError(f'Checkpoint uses removed foot objective: {key}')
        return cls(**values)


def collision_hull_points(device):
    """Actual compiled collision hull vertices in each foot body's frame.

    MuJoCo's graph stores nvert, nedge, vertex adjacency addresses, then
    nvert global vertex indices (also used by MuJoCo-Warp support mapping).
    NaN padding is masked when computing heights and contact centroids.
    """
    model = source_model()
    feet = []
    for side in ('left', 'right'):
        g = model.geom(f'{side}_foot_merged_collision').id
        mesh = model.geom_dataid[g]
        if mesh < 0 or model.mesh_graphadr[mesh] < 0:
            raise ValueError('Contact reward requires compiled foot collision hulls')
        adr = model.mesh_graphadr[mesh]
        n = model.mesh_graph[adr]
        ids = model.mesh_graph[adr+2+n:adr+2+2*n]
        verts = model.mesh_vert[model.mesh_vertadr[mesh] + ids]
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[g])
        feet.append(verts @ rot.reshape(3, 3).T + model.geom_pos[g])
    points = np.full((2, max(map(len, feet)), 3), np.nan, dtype=np.float32)
    for i, verts in enumerate(feet):
        points[i, :len(verts)] = verts
    return torch.tensor(points, device=device)


def contact_slip_terms(p, R, v, w, points, stance, slip_weight=.5, spin_weight=.25, linear_tail=0.):
    """Geometry-based contact *surrogate*, shared by simulator and imagination.

    Detached contact selection avoids a reward gradient that lifts the feet.
    Proximity has compact 2 mm support: airborne swing is not penalized.
    Reference support remains active even if a required support foot is raised.
    Normal-axis spin is separate: rotating about a stationary contact centroid
    must not evade the regularizer. The legacy costs are bounded; an optional
    linear tail above 0.2 m/s keeps a direct corrective gradient for fast slip.
    """
    valid = torch.isfinite(points[..., 0])
    vertices = torch.nan_to_num(points)
    with torch.no_grad():
        heights = (R[..., 2:3, :] @ vertices.transpose(-1, -2)).squeeze(-2) + p[..., 2:3]
        heights = heights.masked_fill(~valid, float('inf'))
        lowest = heights.min(-1).values
        gate = torch.maximum(stance.to(p.dtype), ((.002 - lowest) / .002).clamp(0., 1.))
        near = ((heights <= lowest.unsqueeze(-1) + .0005) & valid).to(p.dtype)
        local_point = (near.unsqueeze(-2) @ vertices).squeeze(-2) / near.sum(-1, keepdim=True).clamp(min=1)
    offset = (R @ local_point.unsqueeze(-1)).squeeze(-1)
    velocity = v + torch.cross(w, offset, dim=-1)
    speed_sq = velocity[..., :2].square().sum(-1)
    spin_sq = w[..., 2].square()
    speed_cost = -torch.expm1(-speed_sq / .1**2)
    if linear_tail:
        # Epsilon keeps the norm derivative finite at rest. The threshold is
        # well above sqrt(epsilon), so rest/low-speed costs remain unchanged.
        speed_cost = speed_cost + linear_tail * torch.relu(torch.sqrt(speed_sq + 1e-12) - .2)
    cost = gate * (slip_weight * speed_cost
                   + spin_weight * (-torch.expm1(-spin_sq / .3**2)))
    return (gate * speed_sq).mean(-1), (gate * spin_sq).mean(-1), gate.sum(-1), cost.mean(-1)


def sole_features(p, R, v, w, points):
    """Minimum sole height and contact-centroid velocity, with bounded autograd memory.

    Vertex selection is discrete; height itself retains its exact min subgradient.
    In particular, swing clearance can supply a vertical corrective gradient.
    """
    valid = torch.isfinite(points[..., 0])
    vertices = torch.nan_to_num(points)
    with torch.no_grad():
        heights = ((R[..., 2:3, :] @ vertices.transpose(-1, -2)).squeeze(-2)
                   + p[..., 2:3]).masked_fill(~valid, float('inf'))
        lowest, index = heights.min(-1)
        expanded = vertices.expand(*p.shape[:-1], vertices.shape[-2], 3)
        bottom = expanded.gather(-2, index[..., None, None].expand(*index.shape, 1, 3)).squeeze(-2)
        near = ((heights <= lowest.unsqueeze(-1) + .0005) & valid).to(p.dtype)
        point = (near.unsqueeze(-2) @ vertices).squeeze(-2) / near.sum(-1, keepdim=True).clamp(min=1)
    height = p[..., 2] + (R[..., 2, :] * bottom).sum(-1)
    offset = (R @ point.unsqueeze(-1)).squeeze(-1)
    velocity = v + torch.cross(w, offset, dim=-1)
    return height, velocity, point


def support_reference_slip_terms(p, R, v, w, points, stance, ref_R, ref_v, ref_w,
                                 slip_weight=1., spin_weight=.25):
    """Support-only velocity residual at corresponding sole material points.

    The actual low contact centroid is transformed into the reference foot's
    pose to obtain that SAME material point's intended velocity. Thus ankle
    motion during heel/toe rolling is not mistaken for sliding. No swing,
    height, placement, or swing-velocity objective is added. Retain the original
    contact mode's speed/spin scales (.1 m/s and .3 rad/s).
    """
    _, velocity, point = sole_features(p, R, v, w, points)
    reference_velocity = ref_v + torch.cross(ref_w, (ref_R @ point.unsqueeze(-1)).squeeze(-1), dim=-1)
    error_sq = (velocity[..., :2] - reference_velocity[..., :2]).square().sum(-1)
    spin_error_sq = (w[..., 2] - ref_w[..., 2]).square()
    support = stance.to(p.dtype)
    cost = support * (slip_weight * (-torch.expm1(-error_sq / .1**2))
                      + spin_weight * (-torch.expm1(-spin_error_sq / .3**2)))
    return ((support * velocity[..., :2].square().sum(-1)).mean(-1),
            (support * w[..., 2].square()).mean(-1), support.sum(-1), cost.mean(-1))


def sole_contact_points(device):
    """Four sole corners in each ankle-roll body's local frame."""
    model = source_model()
    points = []
    for side in ('left', 'right'):
        geom = model.geom(f'{side}_foot_merged_collision').id
        mesh = model.geom_dataid[geom]
        if mesh < 0:
            raise ValueError('Foot slip reward requires the X1 sole collision meshes')
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[geom])
        verts = model.mesh_vert[start:start+count] @ rot.reshape(3, 3).T + model.geom_pos[geom]
        z = verts[:, 2].min()
        bottom = verts[verts[:, 2] <= z + 1e-4]
        lo, hi = bottom[:, :2].min(0), bottom[:, :2].max(0)
        points.append([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
    return torch.tensor(points, device=device, dtype=torch.float32)


def support_slip_sq(p, R, v, w, points, stance):
    """Stance-mask-weighted sole-point horizontal speed squared, averaged over feet.

    Softly weight the lowest corners (5mm scale), so normal heel/toe rolling
    is not confused with sliding of the ankle-frame origin. The reference
    support mask is fixed; lifting a foot cannot disable its stance penalty.
    All positions/velocities are in the ground-plane coordinate frame.
    """
    offsets = (R.unsqueeze(-3) @ points.unsqueeze(-1)).squeeze(-1)
    point_v = v.unsqueeze(-2) + torch.cross(w.unsqueeze(-2).expand_as(offsets), offsets, dim=-1)
    heights = p[..., 2:3] + offsets[..., 2]
    weights = torch.softmax(-heights / .005, dim=-1)
    speed_sq = (weights * point_v[..., :2].square().sum(-1)).sum(-1)
    return (speed_sq * stance.to(speed_sq.dtype)).mean(-1)


def reference_phase_slip_terms(site_velocity, foot_angular_velocity, stance, slip_weight,
                               spin_weight=0., *, deadzone=.02, speed_scale=.2,
                               normalize_by_contact_count=True):
    """Reference-stance foot-site cost without simulated or predicted contacts."""
    support = stance.to(site_velocity.dtype)
    speed_sq = site_velocity[..., :2].square().sum(-1)
    speed = torch.sqrt(speed_sq + 1e-12)
    slip = (torch.relu(speed - deadzone) / speed_scale).square()
    spin_sq = foot_angular_velocity[..., 2].square()
    cost = slip_weight * slip + spin_weight * (-torch.expm1(-spin_sq / .3**2))
    weighted = support * cost
    denominator = support.sum(-1).clamp(min=1.) if normalize_by_contact_count else support.new_full(
        support.shape[:-1], support.shape[-1]
    )
    return (
        (support * speed_sq).sum(-1) / denominator,
        (support * spin_sq).sum(-1) / denominator,
        support.sum(-1),
        weighted.sum(-1) / denominator,
    )


def instanttrack_contact_terms(site_position, site_velocity, reference_position, *,
                               contact_height=.038, contact_temperature=.005,
                               slip_speed_scale=.3):
    """InstantTrack's differentiable contact match and stance stillness terms.

    The original G1 implementation evaluates ankle-roll origins. X1 uses its
    named sole sites so the same ground-relative height threshold retains its
    physical meaning despite the different ankle-link geometry.
    """
    if site_position.shape[-2:] != (2, 3) or site_velocity.shape != site_position.shape:
        raise ValueError('InstantTrack contact reward requires [...,2 feet,3] site states')
    if reference_position.shape != site_position.shape:
        raise ValueError('InstantTrack reference foot-site shape mismatch')

    simulated_contact = torch.sigmoid(
        (contact_height - site_position[..., 2]) / contact_temperature
    )
    reference_contact = (reference_position[..., 2] < contact_height).to(site_position.dtype)
    contact_match = 1. - (simulated_contact - reference_contact).square()
    horizontal_speed_sq = site_velocity[..., :2].square().sum(-1)
    stance_stillness = reference_contact * torch.exp(
        -horizontal_speed_sq / slip_speed_scale**2
    )
    return contact_match.mean(-1), stance_stillness.mean(-1), simulated_contact, reference_contact


def reference_stance_anchor_drift(site_xy, stance, anchor_xy, was_in_stance, *, deadzone=.02,
                                  distance_scale=.05, max_normalized_drift=3.):
    """Advance touchdown anchors using only the fixed reference contact phase."""
    if site_xy.shape[-2:] != (2, 2) or anchor_xy.shape != site_xy.shape:
        raise ValueError('Reference stance anchors require [...,2 feet,2 XY] tensors')
    if was_in_stance.shape != site_xy.shape[:-1] or stance.shape != was_in_stance.shape:
        raise ValueError('Reference stance anchor phase shape mismatch')
    if deadzone < 0 or distance_scale <= 0 or max_normalized_drift <= 0:
        raise ValueError('Invalid reference stance anchor scaling')

    in_stance = stance.detach().to(torch.bool)
    first_stance = in_stance & ~was_in_stance
    updated_anchor = torch.where(first_stance.unsqueeze(-1), site_xy, anchor_xy)
    drift = torch.linalg.vector_norm(site_xy - updated_anchor, dim=-1)
    normalized = torch.clamp(
        torch.relu(drift - deadzone) / distance_scale,
        max=max_normalized_drift,
    )
    active = in_stance.to(site_xy.dtype)
    cost = (normalized.square() * active).sum(-1) / active.sum(-1).clamp(min=1.)
    return cost, drift, updated_anchor, in_stance


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S[:6]
    return torch.cat((p, mat_to_quat(R), v, w, q, qd) + tuple(S[6:]), -1)


def unflatten_state(x: torch.Tensor):
    state = (x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13:13 + NUM_J], x[..., 13 + NUM_J:13 + 2 * NUM_J])
    return state + tuple(x[..., 13 + 2 * NUM_J:].split(NUM_J, -1)) if GAP_DIM else state


def interpolate_feedback_state(previous, current, delay_s):
    """Fractional sensor latency between 20 ms samples; not execution latency.

    Linear interpolation for vectors and geodesic interpolation for orientation.
    This explicitly approximates sub-control-step feedback, shared by simulator
    observations and differentiable imagination without changing true dynamics.
    """
    weight = (delay_s / CONTROL_DT).unsqueeze(-1)
    R = current[1] @ so3_exp(weight * so3_log(current[1].transpose(-1,-2) @ previous[1]))
    return tuple(R if i == 1 else torch.lerp(now, old, weight)
                 for i, (old, now) in enumerate(zip(previous, current)))


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S[:6]
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(H.transpose(-1, -2) @ R),
            (Rt @ v.unsqueeze(-1)).squeeze(-1),
            (Rt @ w.unsqueeze(-1)).squeeze(-1),
            q,
            qd,
        ) + tuple(S[6:]),
        -1,
    )


INV_DIM = STATE_DIM


class MDP:
    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, cfg: RewardCfg = RewardCfg(),
                 action_contract=None):
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.runtime_workspace = None
        if GAP_DIM and os.environ.get('XEE_SUPERMIMIC_RUNTIME_SERIAL') != '1':
            from .runtime_workspace import RuntimeWorkspace
            self.runtime_workspace = RuntimeWorkspace(JOINT_NAMES, default_q.device)
        self.default_q = default_q
        self.action_contract = action_contract
        self.action_scale = default_q.new_tensor([action_scale(n) for n in JOINT_NAMES])
        self.neck_ids = [i for i, n in enumerate(JOINT_NAMES) if n.startswith("neck_")]
        self.head_chain = kin.rotation_chain('neck_yaw_link') if cfg.w_head_orientation else None
        self.ankle_ids = [i for i, n in enumerate(JOINT_NAMES) if "_ankle_" in n]
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        self.obs_noise = OBS_NOISE.to(dev)
        self.obs_noise_scale = 1.0
        self.obs_scale = OBS_SCALE.to(dev)
        self.orientation_weights = torch.ones(len(kin.tracked_idx), device=dev)
        self.position_weights = torch.ones(len(kin.tracked_idx), device=dev)
        if cfg.foot_orientation_weight != 1. or cfg.foot_position_weight != 1.:
            feet = [kin.tracked_idx.index(kin.body_names.index(name))
                    for name in FOOT_BODY_NAMES]
            self.orientation_weights[feet] = cfg.foot_orientation_weight
            self.position_weights[feet] = cfg.foot_position_weight
        if (cfg.w_foot_slip or cfg.w_foot_spin) and cfg.foot_slip_mode != 'actual_contact' and not motion.has_foot_contacts:
            raise ValueError('Foot slip reward requires left/right foot contact labels in every motion')
        foot_reward_enabled = bool(
            cfg.w_foot_slip or cfg.w_foot_spin or cfg.w_reference_contact_phase
            or cfg.w_stance_anchor_drift or cfg.foot_slip_mode == 'actual_contact'
        )
        if foot_reward_enabled or cfg.w_instanttrack_contact:
            self.foot_idx = [kin.tracked_idx.index(kin.body_names.index(name))
                             for name in FOOT_BODY_NAMES]
            model = source_model()
            self.foot_site_pos = torch.tensor(
                np.stack([model.site(f'{side}_foot').pos.copy() for side in ('left', 'right')]),
                device=dev, dtype=default_q.dtype,
            )
            if foot_reward_enabled and cfg.foot_slip_mode in ('reference', 'contact', 'support_reference'):
                self.sole_points = sole_contact_points(dev)
                if cfg.foot_slip_mode in ('contact', 'support_reference'):
                    self.hull_points = collision_hull_points(dev)
        if cfg.w_reference_contact_phase and not motion.has_foot_contacts:
            raise ValueError('Reference contact phase requires reference foot contact labels')
        if (cfg.w_stance_anchor_drift and cfg.stance_anchor_mode == 'reference_phase'
                and not motion.has_foot_contacts):
            raise ValueError('Reference-phase stance anchor requires reference contact labels')

    def foot_site_xy(self, S) -> torch.Tensor:
        return self.foot_site_state(S)[0][..., :2]

    def foot_site_state(self, S) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bp, bR, bv, bw = self.kin.forward(*S[:6])
        rotation = bR[..., self.foot_idx, :, :]
        offset = (rotation @ self.foot_site_pos.unsqueeze(-1)).squeeze(-1)
        position = bp[..., self.foot_idx, :] + (
            rotation @ self.foot_site_pos.unsqueeze(-1)
        ).squeeze(-1)
        angular_velocity = bw[..., self.foot_idx, :]
        velocity = bv[..., self.foot_idx, :] + torch.cross(angular_velocity, offset, dim=-1)
        return position, velocity, angular_velocity

    def policy_action(self, raw_action: torch.Tensor) -> torch.Tensor:
        if self.action_contract is not None:
            return self.action_contract.squash(raw_action)
        return clip_actions(raw_action)

    def exploration_action(self, raw_action: torch.Tensor, noise_std: float,
                           deterministic_mask: torch.Tensor) -> torch.Tensor:
        noise = noise_std * torch.randn_like(raw_action)
        noise = noise.masked_fill(deterministic_mask[:, None], 0.)
        return self.policy_action(raw_action + noise)

    def joint_target(self, action: torch.Tensor, calibration: torch.Tensor) -> torch.Tensor:
        if self.action_contract is not None:
            return self.action_contract.target(action, calibration)
        return self.default_q + calibration + self.action_scale * action

    def target_delta(self, action: torch.Tensor) -> torch.Tensor:
        if self.action_contract is not None:
            return self.action_contract.delta(action)
        return self.action_scale * action
    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f, imu_mount_rotation=None) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S[:6]
        if GAP_DIM:
            q, qd = q - S[6], qd - S[7]

        Rt = R.transpose(-1, -2)
        if imu_mount_rotation is not None:
            Rt = imu_mount_rotation.transpose(-1, -2) @ Rt
        dq0 = xi[..., 1:1 + NUM_J]
        g_b = (Rt @ gravity_plane(xi).unsqueeze(-1)).squeeze(-1)
        rel = mat_to_6d(Rt @ self.motion.root_R[f])
        return torch.cat((q - self.default_q - dq0, qd, (Rt @ w.unsqueeze(-1)).squeeze(-1), g_b, a_prev, rel), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise * self.obs_noise_scale

    def feedback_obs(self, previous, current, delay_s, a_prev, xi, f, imu_mount_rotation=None):
        # Local last command and reference clock remain current. Only measured
        # robot state is delayed, including the root orientation used by rel.
        return self.obs(
            interpolate_feedback_state(previous, current, delay_s),
            a_prev,
            xi,
            f,
            imu_mount_rotation,
        )

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False, *, episode_step=None, contacts=None,
               q_before=None, xi=None, anchor_drift_cost=None, w_instanttrack_contact=0.):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S[:6]
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        rp, rR = m.root_p[f], m.root_R[f]
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        dR = yaw_mat(R @ rR.transpose(-1, -2))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + ((dR.unsqueeze(-3) @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1))
        ref_bR = dR.unsqueeze(-3) @ m.body_R[f]
        e_pos = (((ref_bp - bp) ** 2).sum(-1) * self.position_weights).mean(-1)
        e_ori = (rot_angle_sq(ref_bR, bR) * self.orientation_weights).mean(-1)
        e_lv = ((m.body_v[f] - bv) ** 2).sum(-1).mean(-1)
        e_av = ((m.body_w[f] - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        r_track = (
            torch.exp(-e_pos / c.body_pos_std**2)
            + torch.exp(-e_ori / c.body_ori_std**2)
            + torch.exp(-e_lv / c.body_linvel_std**2)
            + torch.exp(-e_av / c.body_angvel_std**2)
            + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
            + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
        )
        if c.control_cost_space == "joint_target":
            if q_before is None or xi is None:
                raise ValueError("joint_target cost requires pre-step q_before and xi")
            # Same mapping as TrackingSim.step, including per-episode calibration.
            # S is the POST-step state; using its q here would reward fast motion.
            target = self.joint_target(a, xi[..., CALIBRATION])
            initial_cost = (target - q_before).square().sum(-1)
            previous_target = self.joint_target(a_prev, xi[..., CALIBRATION])
            if self.action_contract is not None:
                initial_cost = ((target - q_before) / .10).square().mean(-1)
                r_rate = ((target - previous_target) / .10).square().mean(-1)
                target_error = ((target - q_before) / .20).square().mean(-1)
            else:
                r_rate = (target - previous_target).square().sum(-1)
                target_error = torch.zeros_like(r_rate)
        else:
            # Retain historical reward semantics when reading old checkpoints.
            initial_cost = a.square().sum(-1)
            r_rate = ((a - a_prev) ** 2).sum(-1)
            target_error = torch.zeros_like(r_rate)
        rate_weight = c.w_action_rate
        if c.w_initial_action is not None:
            if episode_step is None:
                raise ValueError("Initial action penalty requires episode_step, not reference frame")
            first = episode_step == 0
            r_rate = torch.where(first, initial_cost, r_rate)
            rate_weight = torch.where(first, c.w_initial_action, c.w_action_rate)
        neck_cost = torch.zeros_like(r_track)
        head_angle_sq = torch.zeros_like(r_track)
        if self.head_chain is not None:
            actual_head = self.kin.body_rotation(R, q, self.head_chain)
            reference_head = dR @ self.kin.body_rotation(rR, m.q[f], self.head_chain)
            head_angle_sq = rot_angle_sq(reference_head, actual_head)

        ankle_error = torch.zeros_like(r_track)
        ankle_excess = torch.zeros_like(r_track)
        if c.w_neck_reference:
            neck_cost = (q[..., self.neck_ids] - m.q[f][..., self.neck_ids]).square().sum(-1)
        if c.w_ankle_target_error:
            # Penalize a persistent large position error even when target slew is zero.
            ankle_error = (target[..., self.ankle_ids] - q_before[..., self.ankle_ids]).square().sum(-1)
        if c.w_ankle_target_excess:
            previous_target = self.joint_target(a_prev, xi[..., CALIBRATION])
            delta = torch.where(first[..., None], target - q_before, target - previous_target)
            ankle_excess = torch.relu(delta[..., self.ankle_ids].abs() - c.ankle_target_step_threshold).square().sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        slip_sq = torch.zeros_like(r_track)
        spin_sq = torch.zeros_like(r_track)
        support_count = torch.zeros_like(r_track)
        slip_penalty = torch.zeros_like(r_track)
        anchor_cost = torch.zeros_like(r_track)
        anchor_penalty = torch.zeros_like(r_track)
        contact_phase_match = torch.zeros_like(r_track)
        instanttrack_match = torch.zeros_like(r_track)
        instanttrack_stillness = torch.zeros_like(r_track)
        instanttrack_reward = torch.zeros_like(r_track)
        if c.foot_slip_mode == 'actual_contact':
            from .contacts import contact_cost
            if contacts is None or contacts.shape[-3:] != (4,2,6):
                raise ValueError('Actual-contact reward requires measured or predicted four-substep contacts')
            support = contacts[...,0]
            slip_sq = (support * (contacts[...,2:4].square().sum(-1)+contacts[...,4].square())).mean(dim=(-1,-2))
            spin_sq = (support * contacts[...,5].square()).mean(dim=(-1,-2))
            support_count = support.sum(-1).mean(-1)
            slip_penalty = -contact_cost(
                contacts, -c.w_foot_slip, -c.w_foot_spin,
                deadzone=c.foot_slip_deadzone,
                speed_scale=c.foot_slip_speed_scale,
                normalize_by_contact_count=c.foot_slip_normalize_by_contact_count,
            ) * CONTROL_DT
            if c.w_stance_anchor_drift:
                if anchor_drift_cost is None:
                    raise ValueError('Stance anchor reward requires sequential anchor drift costs')

                anchor_cost = anchor_drift_cost
                anchor_penalty = c.w_stance_anchor_drift * anchor_cost * CONTROL_DT
            if c.w_reference_contact_phase:
                reference_contact = m.foot_contacts[f].to(contacts.dtype)
                contact_phase_match = 1. - (
                    contacts[..., -1, :, 0] - reference_contact
                ).abs().mean(-1)
        elif m.has_foot_contacts and (
            c.w_foot_slip or c.w_foot_spin or c.w_reference_contact_phase
            or c.w_stance_anchor_drift
        ):
            idx = self.foot_idx
            if c.foot_slip_mode == 'reference_phase':
                rotation = bR[..., idx, :, :]
                offset = (rotation @ self.foot_site_pos.unsqueeze(-1)).squeeze(-1)
                site_velocity = bv[..., idx, :] + torch.cross(bw[..., idx, :], offset, dim=-1)
                slip_sq, spin_sq, support_count, cost = reference_phase_slip_terms(
                    site_velocity, bw[..., idx, :], m.foot_contacts[f], -c.w_foot_slip,
                    -c.w_foot_spin, deadzone=c.foot_slip_deadzone,
                    speed_scale=c.foot_slip_speed_scale,
                    normalize_by_contact_count=c.foot_slip_normalize_by_contact_count,
                )
                slip_penalty = -cost * CONTROL_DT
                if c.w_stance_anchor_drift:
                    if anchor_drift_cost is None:
                        raise ValueError('Reference stance anchor reward requires sequential drift costs')

                    anchor_cost = anchor_drift_cost
                    anchor_penalty = c.w_stance_anchor_drift * anchor_cost * CONTROL_DT
            elif c.foot_slip_mode == 'support_reference':
                slip_sq, spin_sq, support_count, cost = support_reference_slip_terms(
                    bp[..., idx, :], bR[..., idx, :, :], bv[..., idx, :], bw[..., idx, :],
                    self.hull_points, m.foot_contacts[f], m.body_R[f][..., idx, :, :],
                    m.body_v[f][..., idx, :], m.body_w[f][..., idx, :], -c.w_foot_slip, -c.w_foot_spin)
                slip_penalty = -cost * CONTROL_DT
            elif c.foot_slip_mode == 'contact':
                slip_sq, spin_sq, support_count, cost = contact_slip_terms(
                    bp[..., idx, :], bR[..., idx, :, :], bv[..., idx, :], bw[..., idx, :],
                    self.hull_points, m.foot_contacts[f], -c.w_foot_slip, -c.w_foot_spin,
                    c.foot_slip_linear_tail)
                slip_penalty = -cost * CONTROL_DT
            else:
                slip_sq = support_slip_sq(bp[..., idx, :], bR[..., idx, :, :], bv[..., idx, :],
                                          bw[..., idx, :], self.sole_points, m.foot_contacts[f])
                support_count = m.foot_contacts[f].sum(-1)
                slip_penalty = c.w_foot_slip * slip_sq * CONTROL_DT
        if w_instanttrack_contact:
            if w_instanttrack_contact != c.w_instanttrack_contact:
                raise ValueError('InstantTrack imagined reward weight differs from the saved contract')
            idx = self.foot_idx
            site_rotation = bR[..., idx, :, :]
            site_offset = (site_rotation @ self.foot_site_pos.unsqueeze(-1)).squeeze(-1)
            site_position = bp[..., idx, :] + site_offset
            site_velocity = bv[..., idx, :] + torch.cross(bw[..., idx, :], site_offset, dim=-1)
            reference_rotation = ref_bR[..., idx, :, :]
            reference_offset = (
                reference_rotation @ self.foot_site_pos.unsqueeze(-1)
            ).squeeze(-1)
            reference_position = ref_bp[..., idx, :] + reference_offset
            instanttrack_match, instanttrack_stillness, _, _ = instanttrack_contact_terms(
                site_position,
                site_velocity,
                reference_position,
                contact_height=c.instanttrack_contact_height,
                contact_temperature=c.instanttrack_contact_temperature,
                slip_speed_scale=c.instanttrack_slip_speed_scale,
            )
            instanttrack_reward = (
                w_instanttrack_contact * (instanttrack_match + instanttrack_stillness) * CONTROL_DT
            )
        r = ((r_track + rate_weight * r_rate + c.w_target_error * target_error + c.w_joint_limit * r_lim
              + c.w_neck_reference * neck_cost + c.w_head_orientation * head_angle_sq / c.body_ori_std**2
              + c.w_ankle_target_error * ankle_error
              + c.w_ankle_target_excess * ankle_excess
              + c.w_reference_contact_phase * contact_phase_match) * CONTROL_DT
             + slip_penalty + anchor_penalty + instanttrack_reward)
        if terms:
            return r, {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_body_linvel": e_lv,
                "e_body_angvel": e_av,
                "e_root_pos": e_rp,
                "e_root_ori": e_ro,
                "action_rate": r_rate,
                "action_rate_penalty": rate_weight * r_rate * CONTROL_DT,
                "target_error": target_error,
                "target_error_penalty": c.w_target_error * target_error * CONTROL_DT,
                "neck_reference_penalty": c.w_neck_reference * neck_cost * CONTROL_DT,
                "head_orientation_error_sq": head_angle_sq,
                "head_orientation_penalty": c.w_head_orientation * head_angle_sq / c.body_ori_std**2 * CONTROL_DT,
                "ankle_target_error_penalty": c.w_ankle_target_error * ankle_error * CONTROL_DT,
                "ankle_target_excess_penalty": c.w_ankle_target_excess * ankle_excess * CONTROL_DT,
                "joint_limit": r_lim,
                "foot_slip_sq": slip_sq,
                "foot_slip_penalty": slip_penalty,
                "foot_spin_sq": spin_sq,
                "foot_support_count": support_count,
                "stance_anchor_cost": anchor_cost,
                "stance_anchor_penalty": anchor_penalty,
                "reference_contact_phase_match": contact_phase_match,
                "instanttrack_contact_match": instanttrack_match,
                "instanttrack_stance_stillness": instanttrack_stillness,
                "instanttrack_contact_reward": instanttrack_reward,
            }
        return r

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt))
        if self.runtime_workspace is not None:
            invalid = self.runtime_workspace.invalid(S[4], S[6])
            alive = torch.where(invalid, torch.zeros_like(alive), alive)
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        p, R, v, w, q, qd = S[:6]
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        dR = yaw_mat(R @ rR.transpose(-1, -2))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + ((dR.unsqueeze(-3) @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1))
        e_body = (Ht.unsqueeze(-3) @ (ref_bp - bp).unsqueeze(-1)).squeeze(-1).flatten(-2)
        e_root = (Ht @ (rp - p).unsqueeze(-1)).squeeze(-1)
        rel = mat_to_6d(R.transpose(-1, -2) @ rR)
        return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, context_features(S, xi)), -1)


CRITIC_EXTRA = NUM_J + len(TRACKED_BODIES) * 3 + 3 + 6 + CONTEXT_FEATURE_DIM
