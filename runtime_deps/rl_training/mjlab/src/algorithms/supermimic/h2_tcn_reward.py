"""H2-281.5k tracking reward semantics mapped to X1 without root velocity."""

from __future__ import annotations

import torch

from src.tasks.supermimic.motion import CONTROL_DT
from src.tasks.supermimic.robot import JOINT_NAMES, source_model


class X1H2Reward:
    def __init__(self, mdp):
        self.mdp = mdp
        self.motion = mdp.motion
        self.kin = mdp.kin
        self.groups = {
            'leg': self._joint_ids(('hip', 'knee', 'ankle')),
            'waist': self._joint_ids(('waist',)),
            'upper': self._joint_ids(('shoulder', 'elbow', 'wrist')),
            'neck': self._joint_ids(('neck',)),
        }
        self.site_specs = {}
        model = source_model()
        for side in ('left', 'right'):
            site = model.site(f'{side}_foot')
            body_name = model.body(model.site_bodyid[site.id]).name
            tracked = self.kin.tracked_idx.index(self.kin.body_names.index(body_name))
            self.site_specs[side] = (
                tracked,
                torch.tensor(site.pos.copy(), device=mdp.default_q.device, dtype=mdp.default_q.dtype),
            )
        self.hand_indices = [
            self.kin.tracked_idx.index(self.kin.body_names.index(f'{side}_wrist_roll_link'))
            for side in ('left', 'right')
        ]

    def _joint_ids(self, tokens):
        return torch.tensor(
            [index for index, name in enumerate(JOINT_NAMES) if any(token in name for token in tokens)],
            device=self.mdp.default_q.device,
            dtype=torch.long,
        )

    @staticmethod
    def _joint_position(actual, reference, std):
        return torch.exp(-(actual - reference).square().mean(-1) / std**2)

    @staticmethod
    def _joint_velocity(actual, reference, std, speed_scale):
        sigma = std + speed_scale * reference.abs()
        return torch.exp(-((actual - reference) / sigma.clamp_min(1.0e-3)).square().mean(-1))

    def _sites(self, body_p, body_R, body_v, body_w):
        positions, velocities = [], []
        for side in ('left', 'right'):
            index, local = self.site_specs[side]
            offset = (body_R[:, index] @ local[:, None]).squeeze(-1)
            positions.append(body_p[:, index] + offset)
            velocities.append(body_v[:, index] + torch.cross(body_w[:, index], offset, dim=-1))
        return torch.stack(positions, 1), torch.stack(velocities, 1)

    def __call__(
        self,
        before,
        after,
        frame,
        action,
        previous_action,
        root_height_anchor,
        terminated,
        slip_penalty,
        anchor_penalty,
        joint_reference,
        joint_acceleration,
    ):
        motion = self.motion
        p, rotation, _v, angular_velocity, q, qd = after
        _p0, _r0, _v0, _w0, _q0, _qd0 = before
        body_p, body_R, body_v, body_w = self.kin.forward(*after)
        ref_p, ref_R = motion.root_p[frame], motion.root_R[frame]
        reward = torch.zeros_like(p[:, 0])
        terms = {}
        position_cfg = {
            'leg': (2.5, .20),
            'waist': (2.0, .15),
            'upper': (2.5, .25),
            'neck': (1.0, .20),
        }
        velocity_cfg = {
            'leg': (.5, 2.20, .25),
            'waist': (.25, 1.50, .25),
            'upper': (.25, 2.00, .25),
            'neck': (.25, 2.00, .25),
        }
        for name, ids in self.groups.items():
            weight, std = position_cfg[name]
            score = self._joint_position(q[:, ids], joint_reference[:, ids], std)
            reward += weight * score
            terms[f'{name}_position'] = score
            weight, std, speed_scale = velocity_cfg[name]
            score = self._joint_velocity(
                qd[:, ids], motion.qd[frame][:, ids], std, speed_scale
            )
            reward += weight * score
            terms[f'{name}_velocity'] = score

        gravity = -rotation[..., 2, :]
        ref_gravity = -ref_R[..., 2, :]
        tilt = torch.exp(-(gravity[:, :2] - ref_gravity[:, :2]).square().sum(-1) / .15**2)
        reward += .75 * tilt
        terms['root_tilt'] = tilt

        feet, foot_velocity = self._sites(body_p, body_R, body_v, body_w)
        ref_feet, ref_foot_velocity = self._sites(
            motion.body_p[frame], motion.body_R[frame], motion.body_v[frame], motion.body_w[frame]
        )
        feet_local = (
            rotation.transpose(-1, -2)[:, None]
            @ (feet - p[:, None]).unsqueeze(-1)
        ).squeeze(-1)
        ref_feet_local = (
            ref_R.transpose(-1, -2)[:, None]
            @ (ref_feet - ref_p[:, None]).unsqueeze(-1)
        ).squeeze(-1)
        foot_position = torch.exp(-(feet_local - ref_feet_local).square().mean((1, 2)) / .15**2)
        reward += 2. * foot_position
        terms['foot_position'] = foot_position

        foot_sigma = foot_velocity.new_tensor((.75, .75, .35))[None, None]
        foot_sigma = foot_sigma + .20 * ref_foot_velocity.abs()
        foot_velocity_score = torch.exp(
            -((foot_velocity - ref_foot_velocity) / foot_sigma).square().mean((1, 2))
        )
        reward += .75 * foot_velocity_score
        terms['foot_velocity'] = foot_velocity_score

        hands = body_p[:, self.hand_indices]
        ref_hands = motion.body_p[frame][:, self.hand_indices]
        hands_local = (
            rotation.transpose(-1, -2)[:, None]
            @ (hands - p[:, None]).unsqueeze(-1)
        ).squeeze(-1)
        ref_hands_local = (
            ref_R.transpose(-1, -2)[:, None]
            @ (ref_hands - ref_p[:, None]).unsqueeze(-1)
        ).squeeze(-1)
        hand_position = torch.exp(-(hands_local - ref_hands_local).square().mean((1, 2)) / .12**2)
        reward += 2. * hand_position
        terms['hand_position'] = hand_position

        relative_height = torch.exp(-((p[:, 2] - ref_p[:, 2]) / .10).square())
        reward += .5 * relative_height
        terms['root_height_relative'] = relative_height
        clip_first = motion.clip_start[motion.clip_id[frame]]
        actual_delta = p[:, 2] - root_height_anchor
        reference_delta = ref_p[:, 2] - motion.root_p[clip_first, 2]
        height_delta = torch.exp(-((actual_delta - reference_delta) / .08).square())
        reward += .5 * height_delta
        terms['root_height_delta'] = height_delta

        angular_body = (
            rotation.transpose(-1, -2) @ angular_velocity.unsqueeze(-1)
        ).squeeze(-1)
        angular_reference = motion.root_w_local[frame]
        angular_error = torch.linalg.vector_norm(angular_body - angular_reference, dim=-1)
        angular_speed = torch.linalg.vector_norm(angular_reference, dim=-1)
        angular_score = torch.exp(-(angular_error / (.35 + .20 * angular_speed)).square())
        angular_coarse = torch.exp(-(angular_error / (1.50 + .30 * angular_speed)).square())
        reward += angular_score + .25 * angular_coarse
        terms['root_angular_velocity'] = angular_score

        tracking_positive = reward.clone()
        acceleration_cost = joint_acceleration.square().sum(-1)
        action_rate = (action - previous_action).square().sum(-1)
        limit_cost = (
            torch.relu(q - self.mdp.soft_hi) + torch.relu(self.mdp.soft_lo - q)
        ).sum(-1)
        acceleration_penalty = -1.0e-7 * acceleration_cost * CONTROL_DT
        action_rate_penalty = -.02 * action_rate * CONTROL_DT
        joint_limit_penalty = -10. * limit_cost * CONTROL_DT
        termination_penalty = -100. * terminated.float() * CONTROL_DT
        reward += -1.0e-7 * acceleration_cost - .02 * action_rate - 10. * limit_cost
        reward *= CONTROL_DT
        reward += slip_penalty + anchor_penalty
        reward += termination_penalty
        terms['joint_acceleration_cost'] = acceleration_cost
        terms['joint_acceleration_penalty'] = acceleration_penalty
        terms['action_rate_cost'] = action_rate
        terms['action_rate_penalty'] = action_rate_penalty
        terms['joint_limit_cost'] = limit_cost
        terms['joint_limit_penalty'] = joint_limit_penalty
        terms['termination_penalty'] = termination_penalty
        terms['tracking_positive'] = tracking_positive * CONTROL_DT
        terms['tracking_total'] = reward - slip_penalty - anchor_penalty
        return reward, terms
