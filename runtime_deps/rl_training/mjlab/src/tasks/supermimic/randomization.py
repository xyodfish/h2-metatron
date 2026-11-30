"""Per-world physics, slope-frame coordinates and explicit finite-duration pushes.

Physics parameters are sampled at startup; calibration offsets and push schedules
are refreshed at resets. The context accompanies every replay transition.
"""
from dataclasses import dataclass, asdict, replace
import math
import os

import torch
from .robot_contract import EMBODIMENT, NUM_J, source_model
from .rotations import so3_exp, mat_to_quat

RUNTIME_X1 = os.environ.get('XEE_SUPERMIMIC_RUNTIME_X1', '0') == '1'
ALIGNED_DR = RUNTIME_X1 and os.environ.get('XEE_SUPERMIMIC_RUNTIME_DR_V2') == '1'
SERIAL = RUNTIME_X1 and os.environ.get('XEE_SUPERMIMIC_RUNTIME_SERIAL') == '1'

BODY_NAMES = tuple(source_model().body(i).name for i in range(1, source_model().nbody))
NB = len(BODY_NAMES)
MU = 0
CALIBRATION = slice(1, 1 + NUM_J)
COM = slice(CALIBRATION.stop, CALIBRATION.stop + 3)
MASS = slice(COM.stop, COM.stop + NB)
INERTIA = slice(MASS.stop, MASS.stop + NB)
KP = slice(INERTIA.stop, INERTIA.stop + NUM_J)
KD = slice(KP.stop, KP.stop + NUM_J)
FRICTION = slice(KD.stop, KD.stop + NUM_J)
SLOPE = slice(FRICTION.stop, FRICTION.stop + 2)
PUSH_FORCE = slice(SLOPE.stop, SLOPE.stop + 3)
PUSH_PHASE = PUSH_FORCE.stop
PUSH_DURATION = PUSH_PHASE + 1
PUSH_PERIOD = PUSH_PHASE + 2
BASE_XI_DIM = PUSH_PERIOD + 1
ARMATURE = slice(BASE_XI_DIM, BASE_XI_DIM + NUM_J)
COMMAND_DELAY = ARMATURE.stop
PREVIOUS_COMMAND = slice(COMMAND_DELAY + 1, COMMAND_DELAY + 1 + NUM_J)
GROUND_SCALE = PREVIOUS_COMMAND.stop
XI_DIM = GROUND_SCALE + 1 if ALIGNED_DR else BASE_XI_DIM
# Slope (2 numbers) is replaced by body-frame gravity (3) for dynamics/critic.
CONTEXT_FEATURE_DIM = XI_DIM + 1


@dataclass(frozen=True)
class RandomizationCfg:
    enabled: bool = True
    runtime_dr_revision: int = 0
    mass_range: tuple = (.9, 1.1)
    inertia_range: tuple = (.9, 1.1)
    kp_range: tuple = (.8, 1.2)
    kd_range: tuple = (.8, 1.2)
    effort_range: tuple = (1., 1.)
    joint_friction_range: tuple = (.9, 1.1)
    joint_frictionloss_zero_range: tuple = (0., 0.)  # N m, for XML frictionloss == 0
    contact_friction_range: tuple = (.3, 1.2)
    com_bound: tuple = (.025, .05, .05)
    calibration_bound: float = .01
    slope_degrees: float = 5.
    flat_fraction: float = .25
    push_force_range: tuple = (20., 100.)
    push_duration_s: tuple = (.1, .2)
    push_interval_s: tuple = (3., 6.)
    feedback_delay_s_range: tuple = (0., 0.)
    v3_contract: bool = False
    coupled_mass_inertia_alpha_range: tuple = (0., 0.)
    imu_mount_rpy_bias_degrees: tuple = (0., 0., 0.)
    velocity_push_range: tuple = (0., 0., 0., 0., 0., 0.)
    velocity_push_interval_s: tuple = (4., 10.)

    def __post_init__(self):
        if self.runtime_dr_revision not in (0, 1, 2):
            raise ValueError('Unknown Runtime randomization revision')

        lo, hi = self.joint_frictionloss_zero_range
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo <= hi):
            raise ValueError('Invalid joint_frictionloss_zero_range')
        if hi > lo and self.joint_friction_range[0] == self.joint_friction_range[1]:
            raise ValueError('Zero-base friction randomization requires varying joint_friction_range')
        lo, hi = self.feedback_delay_s_range
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo <= hi <= .02):
            raise ValueError('feedback_delay_s_range must lie within one 20 ms control period')
        for name in ('mass_range', 'inertia_range', 'kp_range', 'kd_range', 'effort_range', 'joint_friction_range',
                     'contact_friction_range', 'push_duration_s', 'push_interval_s'):
            lo, hi = getattr(self, name)
            if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= hi):
                raise ValueError(f'Invalid randomization range: {name}')
        if len(self.com_bound) != 3 or any(not math.isfinite(x) or x < 0 for x in self.com_bound):
            raise ValueError('com_bound must have three nonnegative finite half widths')
        if not 0 <= self.slope_degrees <= 5 or not 0 <= self.flat_fraction <= 1:
            raise ValueError('Slope must be within 0..5 degrees; flat_fraction within 0..1')
        if not math.isfinite(self.calibration_bound) or self.calibration_bound < 0:
            raise ValueError('Invalid calibration_bound')
        if not 0 <= self.push_force_range[0] <= self.push_force_range[1] < float('inf'):
            raise ValueError('Invalid push_force_range')
        if self.push_duration_s[1] >= self.push_interval_s[0] or self.push_duration_s[0] < .02:
            raise ValueError('Push duration must be >= one control step and shorter than the interval')
        if len(self.velocity_push_range) != 6 or any(value < 0 for value in self.velocity_push_range):
            raise ValueError('velocity_push_range must contain six nonnegative half widths')

    def to_dict(self):
        # JSON-stable lists for checkpoint equality.
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}


def user_training_randomization(base=None):
    """2026-10-22 user recipe; keep all other inherited physical randomization."""
    from dataclasses import replace
    return replace(base or RandomizationCfg(), feedback_delay_s_range=(0., .003),
                   push_force_range=(0., 50.), joint_friction_range=(.7, 1.3),
                   contact_friction_range=(.4, 1.2))


def frictionloss_values(baseline, factors, cfg):
    """Reuse the existing per-joint context draw; preserve WM input dimensions.

    Nonzero XML friction keeps multiplicative DR. Zero XML friction maps the
    same uniform draw to an absolute range, correlated with passive damping.
    """
    lo, hi = cfg.joint_frictionloss_zero_range
    if hi == 0:
        return baseline * factors
    a, b = cfg.joint_friction_range
    u = ((factors - a) / max(b - a, 1e-12)).clamp(0., 1.)
    return torch.where(baseline == 0, lo + (hi - lo) * u, baseline * factors)


def sample_feedback_delay(like, cfg):
    lo, hi = cfg.feedback_delay_s_range
    if not cfg.enabled or hi == 0:
        return torch.zeros_like(like)
    return lo + (hi - lo) * torch.rand_like(like)


def terrain_rotation(xi):
    rv = torch.cat((xi[..., SLOPE], torch.zeros_like(xi[..., :1])), -1)
    return so3_exp(rv)


def transform_state(S, rotation):
    p, R, v, w, q, qd = S[:6]
    rotate = lambda x: (rotation @ x.unsqueeze(-1)).squeeze(-1)
    return (rotate(p), rotation @ R, rotate(v), rotate(w), q, qd) + tuple(S[6:])


def gravity_plane(xi):
    # World gravity remains vertical. Express its direction in the terrain frame.
    return -terrain_rotation(xi)[..., 2, :]


def sample_push_parameters(xi, cfg):
    r = lambda bounds: bounds[0] + (bounds[1] - bounds[0]) * torch.rand_like(xi[..., 0])
    angle = torch.rand_like(xi[..., 0]) * (2 * math.pi)
    mag = r(cfg.push_force_range)
    force_world = torch.stack((mag * angle.cos(), mag * angle.sin(), torch.zeros_like(mag)), -1)
    force_plane = (terrain_rotation(xi).transpose(-1, -2) @ force_world.unsqueeze(-1)).squeeze(-1)
    duration = torch.ceil(r(cfg.push_duration_s) / .02)
    period = torch.ceil(r(cfg.push_interval_s) / .02)
    return force_plane, duration, period


def sample_context(count, device, cfg):
    xi = torch.zeros(count, XI_DIM, device=device)
    xi[:, MU] = 1.
    for field in (MASS, INERTIA, KP, KD, FRICTION):
        xi[:, field] = 1.
    if ALIGNED_DR:
        xi[:, ARMATURE] = 1.
        xi[:, GROUND_SCALE] = 1.
    if not cfg.enabled:
        return xi
    if ALIGNED_DR:
        from .runtime_x1 import alignment_config
        ranges = alignment_config()['training_alignment']['ranges']
        xi[:, ARMATURE].uniform_(*ranges['armature_scale'])
        xi[:, COMMAND_DELAY] = torch.randint(0, 3, (count,), device=device).float()
        xi[:, GROUND_SCALE].uniform_(*ranges['contact_stiffness'])
    for field, bounds in ((MASS, cfg.mass_range), (INERTIA, cfg.inertia_range),
                          (KP, cfg.kp_range), (KD, cfg.kd_range), (FRICTION, cfg.joint_friction_range)):
        xi[:, field].uniform_(*bounds)
    alpha_lo, alpha_hi = cfg.coupled_mass_inertia_alpha_range
    if alpha_hi > alpha_lo:
        alpha = torch.empty(count, NB, device=device).uniform_(alpha_lo, alpha_hi)
        xi[:, MASS] = torch.exp(2. * alpha)
        xi[:, INERTIA] = 1.
    xi[:, MU].uniform_(*cfg.contact_friction_range)
    xi[:, COM] = (torch.rand(count, 3, device=device) * 2 - 1) * torch.tensor(cfg.com_bound, device=device)
    xi[:, CALIBRATION].uniform_(-cfg.calibration_bound, cfg.calibration_bound)
    azimuth = torch.rand(count, device=device) * (2 * math.pi)
    tilt = torch.rand(count, device=device) * math.radians(cfg.slope_degrees)
    tilt *= (torch.rand(count, device=device) >= cfg.flat_fraction)
    xi[:, SLOPE] = tilt[:, None] * torch.stack((azimuth.cos(), azimuth.sin()), -1)
    force, duration, period = sample_push_parameters(xi, cfg)
    xi[:, PUSH_FORCE], xi[:, PUSH_DURATION], xi[:, PUSH_PERIOD] = force, duration, period
    xi[:, PUSH_PHASE] = duration  # start with a quiet interval
    return xi


def push_force(xi):
    active = (xi[..., PUSH_PERIOD] > 0) & (xi[..., PUSH_PHASE] < xi[..., PUSH_DURATION])
    return xi[..., PUSH_FORCE] * active.unsqueeze(-1)


def advance_context(xi, cfg, action=None):
    """Advance one 20 ms control step, sampling a new pulse at each interval boundary."""
    enabled = xi[..., PUSH_PERIOD] > 0
    phase = xi[..., PUSH_PHASE] + 1
    due = enabled & (phase >= xi[..., PUSH_PERIOD])
    force, duration, period = sample_push_parameters(xi, cfg)
    tail = torch.cat((torch.where(due.unsqueeze(-1), force, xi[..., PUSH_FORCE]),
                      torch.where(enabled, torch.where(due, 0., phase), 0.).unsqueeze(-1),
                      torch.where(due, duration, xi[..., PUSH_DURATION]).unsqueeze(-1),
                      torch.where(due, period, xi[..., PUSH_PERIOD]).unsqueeze(-1)), -1)
    result = torch.cat((xi[..., :PUSH_FORCE.start], tail), -1)
    if ALIGNED_DR:
        previous = xi[..., PREVIOUS_COMMAND] if action is None else action
        result = torch.cat((result, xi[..., ARMATURE], xi[..., COMMAND_DELAY:COMMAND_DELAY+1],
                            previous, xi[..., GROUND_SCALE:GROUND_SCALE+1]), -1)
    return result


def normalize_xi(xi):
    normalized = torch.cat(((xi[..., :1] - .75) / .45, xi[..., CALIBRATION] / .01,
                      xi[..., COM] / .05, (xi[..., MASS] - 1) / .1,
                      (xi[..., INERTIA] - 1) / .1, (xi[..., KP] - 1) / .2,
                      (xi[..., KD] - 1) / .2, (xi[..., FRICTION] - 1) / .1,
                      xi[..., SLOPE] / math.radians(5), xi[..., PUSH_FORCE] / 100,
                      xi[..., PUSH_PHASE:PUSH_PHASE+1] / 300,
                      xi[..., PUSH_DURATION:PUSH_DURATION+1] / 10,
                      xi[..., PUSH_PERIOD:PUSH_PERIOD+1] / 300), -1)
    if ALIGNED_DR:
        normalized = torch.cat((normalized, (xi[..., ARMATURE]-1.)/.2,
                                xi[..., COMMAND_DELAY:COMMAND_DELAY+1]/2.,
                                xi[..., PREVIOUS_COMMAND],
                                (xi[..., GROUND_SCALE:GROUND_SCALE+1]-1.)/.4), -1)
    return normalized


def context_features(S, xi_n):
    """Keep directional context consistent with heading-invariant state features."""
    Rt = S[1].transpose(-1, -2)
    slope = xi_n[..., SLOPE] * math.radians(5)
    rotation = so3_exp(torch.cat((slope, torch.zeros_like(slope[..., :1])), -1))
    gravity = -rotation[..., 2, :]
    active = (xi_n[..., PUSH_PERIOD] > 0) & (xi_n[..., PUSH_PHASE] * 300 < xi_n[..., PUSH_DURATION] * 10 - 1e-4)
    force = xi_n[..., PUSH_FORCE] * active.unsqueeze(-1)
    return torch.cat((xi_n[..., :SLOPE.start], (Rt @ gravity.unsqueeze(-1)).squeeze(-1),
                      (Rt @ force.unsqueeze(-1)).squeeze(-1), xi_n[..., PUSH_PHASE:]), -1)


class DomainRandomizer:
    def __init__(self, sim, robot, cfg):
        from mjlab.managers.event_manager import RecomputeLevel
        if ALIGNED_DR != (cfg.runtime_dr_revision == 2):
            raise ValueError("Runtime randomization revision and WM context schema differ")
        self.sim, self.robot, self.cfg = sim, robot, cfg
        self.base_cfg = cfg
        self.curriculum_iteration = None
        self.push_probability = 1.
        self.xi = sample_context(sim.num_envs, sim.device, cfg)
        self.body_ids = robot.indexing.body_ids
        if tuple(robot.body_names) != BODY_NAMES:
            raise ValueError('Context body order must match the X1 model')
        self.torso_id = int(self.body_ids[BODY_NAMES.index('torso_link')])
        self.root_id = robot.indexing.root_body_id
        self.ground_id = sim.mj_model.geom('ground').id
        self.runtime_ground = None
        self.foot_geom_ids = None
        if EMBODIMENT == "h2":
            self.foot_geom_ids = torch.tensor(
                [
                    sim.mj_model.geom(f"robot/{side}_foot{index}_collision").id
                    for side in ("left", "right")
                    for index in range(1, 8)
                ],
                dtype=torch.long,
                device=sim.device,
            )
        if RUNTIME_X1:
            from .robot_contract import FOOT_BODY_NAMES
            foot_ids = {sim.mj_model.body('robot/'+n).id for n in FOOT_BODY_NAMES}
            # Fixed toe bodies remain separate in the description MJCF. Include
            # their collisions in the same sole compliance draw as the ankle.
            for body_id in range(sim.mj_model.nbody):
                if int(sim.mj_model.body_parentid[body_id]) in foot_ids:
                    foot_ids.add(body_id)

            self.foot_geom_ids = torch.tensor([
                i for i in range(sim.mj_model.ngeom)
                if sim.mj_model.geom_bodyid[i] in foot_ids and
                (sim.mj_model.geom_contype[i] or sim.mj_model.geom_conaffinity[i])
            ], dtype=torch.long, device=sim.device)

        policy_joint_ids = torch.tensor(
            [robot.joint_names.index(name) for name in source_model_joint_names()],
            dtype=torch.long,
            device=sim.device,
        )
        self.policy_joint_v_adr = robot.indexing.joint_v_adr[policy_joint_ids]
        bias = torch.tensor(cfg.imu_mount_rpy_bias_degrees, device=sim.device) * math.pi / 180.
        mount_rpy = (torch.rand(sim.num_envs, 3, device=sim.device) * 2. - 1.) * bias
        self.imu_mount_rotation = so3_exp(mount_rpy)
        self.push_scale = 0.
        self.effort_scale = torch.ones(sim.num_envs, NUM_J, device=sim.device)
        self.push_countdown = torch.zeros(sim.num_envs, dtype=torch.long, device=sim.device)
        self._reset_push_countdown(torch.arange(sim.num_envs, device=sim.device))
        if cfg.enabled:
            fields = ('body_mass', 'body_inertia', 'body_ipos', 'actuator_gainprm', 'actuator_biasprm',
                      'dof_frictionloss', 'dof_damping', 'geom_friction', 'geom_quat',
                      'body_subtreemass', 'dof_invweight0', 'body_invweight0',
                      'tendon_length0', 'tendon_invweight0')
            if RUNTIME_X1:
                fields += ('tendon_damping', 'tendon_frictionloss')
                if ALIGNED_DR:
                    fields += ('dof_armature',)
                if cfg.runtime_dr_revision:
                    fields += ('jnt_range', 'geom_solref')

            sim.expand_model_fields(fields)
            m = sim.model
            default = sim.get_default_field
            b, v, a = self.body_ids, self.policy_joint_v_adr, robot.indexing.ctrl_ids
            m.body_mass[:, b] = default('body_mass')[b] * self.xi[:, MASS]
            m.body_inertia[:, b] = default('body_inertia')[b] * (self.xi[:, MASS] * self.xi[:, INERTIA]).unsqueeze(-1)
            m.body_ipos[:, self.torso_id] = default('body_ipos')[self.torso_id] + self.xi[:, COM]
            if not RUNTIME_X1:
                m.actuator_gainprm[:, a, 0] = default('actuator_gainprm')[a, 0] * self.xi[:, KP]
                m.actuator_biasprm[:, a, 1] = default('actuator_biasprm')[a, 1] * self.xi[:, KP]
                m.actuator_biasprm[:, a, 2] = default('actuator_biasprm')[a, 2] * self.xi[:, KD]
            m.dof_frictionloss[:, v] = frictionloss_values(default('dof_frictionloss')[v], self.xi[:, FRICTION], cfg)
            if EMBODIMENT != "h2" and not RUNTIME_X1:
                m.dof_damping[:, v] = default('dof_damping')[v] * self.xi[:, FRICTION]
                m.geom_friction[:, :, 0] = self.xi[:, MU:MU+1]
            else:
                m.dof_damping[:, v] = default('dof_damping')[v]
                m.geom_friction[:, self.foot_geom_ids, 0] = self.xi[:, MU:MU+1]
            m.geom_quat[:, self.ground_id] = mat_to_quat(terrain_rotation(self.xi))
            if RUNTIME_X1:
                self.apply_runtime_friction()
                if cfg.runtime_dr_revision:
                    from .runtime_randomization import RuntimeGroundRandomizer
                    self.runtime_ground = RuntimeGroundRandomizer(self)

            sim.recompute_constants(RecomputeLevel.set_const)
        self.rotation = terrain_rotation(self.xi)
        self.sync_ground(slice(None))

    def set_v2_curriculum(self, iteration, force=False):
        """Refresh expanded per-world physics at 100-iteration curriculum intervals."""
        bucket = int(iteration) // 100
        if not force and bucket == self.curriculum_iteration:
            return

        self.curriculum_iteration = bucket
        if os.environ.get('XEE_SUPERMIMIC_COMPACT_DISCO') == '1':
            iteration *= 10

        if self.base_cfg.v3_contract:
            if iteration < 5_000:
                scale, push_probability, push_scale = .25, 0., 0.
            elif iteration < 15_000:
                progress = (iteration - 5_000) / 10_000
                scale = .25 + .75 * progress
                push_probability = progress
                push_scale = progress
            else:
                scale, push_probability, push_scale = 1., 1., 1.
            flat_fraction, delay_hi = 1., 0.
            self.push_scale = push_scale
        elif iteration < 5_000:
            scale, push_probability, flat_fraction, delay_hi = .25, 0., .75, 0.
        elif iteration < 20_000:
            progress = (iteration - 5_000) / 15_000
            scale, push_probability = .25 + .45 * progress, .05 * progress
            flat_fraction, delay_hi = .75, .0015 * progress
        elif iteration < 50_000:
            progress = (iteration - 20_000) / 30_000
            scale, push_probability = .70 + .30 * progress, .05 + .10 * progress
            flat_fraction, delay_hi = .75 - .50 * progress, .0015 + .0015 * progress
        else:
            scale, push_probability, flat_fraction, delay_hi = 1., .15, .25, .003

        around_one = lambda bounds: (1 + (bounds[0] - 1) * scale, 1 + (bounds[1] - 1) * scale)
        friction = self.base_cfg.contact_friction_range
        contact_friction = (
            friction if self.base_cfg.v3_contract
            else (1 + (friction[0] - 1) * scale, 1 + (friction[1] - 1) * scale)
        )
        self.cfg = replace(
            self.base_cfg,
            mass_range=around_one(self.base_cfg.mass_range),
            inertia_range=around_one(self.base_cfg.inertia_range),
            kp_range=around_one(self.base_cfg.kp_range),
            kd_range=around_one(self.base_cfg.kd_range),
            effort_range=around_one(self.base_cfg.effort_range),
            joint_friction_range=around_one(self.base_cfg.joint_friction_range),
            contact_friction_range=contact_friction,
            com_bound=tuple(value * scale for value in self.base_cfg.com_bound),
            calibration_bound=self.base_cfg.calibration_bound * scale,
            slope_degrees=self.base_cfg.slope_degrees * scale,
            flat_fraction=flat_fraction,
            feedback_delay_s_range=(0., delay_hi),
        )
        if self.base_cfg.v3_contract:
            self.cfg = replace(
                self.cfg,
                coupled_mass_inertia_alpha_range=self.base_cfg.coupled_mass_inertia_alpha_range,
                imu_mount_rpy_bias_degrees=self.base_cfg.imu_mount_rpy_bias_degrees,
            )
        self.push_probability = push_probability
        previous_command = self.xi[:, PREVIOUS_COMMAND].clone() if ALIGNED_DR else None
        previous_calibration = self.xi[:, CALIBRATION].clone()
        previous_mu = self.xi[:, MU].clone()
        self.xi.copy_(sample_context(self.sim.num_envs, self.sim.device, self.cfg))
        if ALIGNED_DR:
            self.xi[:, PREVIOUS_COMMAND] = previous_command
            self.xi[:, ARMATURE] = 1. + (self.xi[:, ARMATURE]-1.) * scale
        if self.base_cfg.v3_contract:
            self.xi[:, CALIBRATION] = previous_calibration
            self.xi[:, MU] = previous_mu
        self.effort_scale.uniform_(*self.cfg.effort_range)
        self._disable_inactive_pushes(torch.arange(self.sim.num_envs, device=self.sim.device))
        self._apply_context()

    def _disable_inactive_pushes(self, ids):
        if self.push_probability >= 1:
            return

        inactive = torch.rand(len(ids), device=self.sim.device) >= self.push_probability
        selected = self.xi[ids]
        selected[inactive, PUSH_FORCE] = 0.
        selected[inactive, PUSH_DURATION:PUSH_PERIOD + 1] = 0.
        self.xi[ids] = selected

    def _apply_context(self):
        if not self.cfg.enabled:
            return

        from mjlab.managers.event_manager import RecomputeLevel
        m = self.sim.model
        default = self.sim.get_default_field
        b, v, a = self.body_ids, self.policy_joint_v_adr, self.robot.indexing.ctrl_ids
        m.body_mass[:, b] = default('body_mass')[b] * self.xi[:, MASS]
        m.body_inertia[:, b] = default('body_inertia')[b] * (self.xi[:, MASS] * self.xi[:, INERTIA]).unsqueeze(-1)
        m.body_ipos[:, self.torso_id] = default('body_ipos')[self.torso_id] + self.xi[:, COM]
        if not RUNTIME_X1:
            m.actuator_gainprm[:, a, 0] = default('actuator_gainprm')[a, 0] * self.xi[:, KP]
            m.actuator_biasprm[:, a, 1] = default('actuator_biasprm')[a, 1] * self.xi[:, KP]
            m.actuator_biasprm[:, a, 2] = default('actuator_biasprm')[a, 2] * self.xi[:, KD]
        m.dof_frictionloss[:, v] = frictionloss_values(default('dof_frictionloss')[v], self.xi[:, FRICTION], self.cfg)
        if EMBODIMENT != "h2" and not RUNTIME_X1:
            m.dof_damping[:, v] = default('dof_damping')[v] * self.xi[:, FRICTION]
            m.geom_friction[:, :, 0] = self.xi[:, MU:MU+1]
        else:
            m.dof_damping[:, v] = default('dof_damping')[v]
            m.geom_friction[:, self.foot_geom_ids, 0] = self.xi[:, MU:MU+1]
        m.geom_quat[:, self.ground_id] = mat_to_quat(terrain_rotation(self.xi))
        if RUNTIME_X1:
            self.apply_runtime_friction()
            if self.runtime_ground is not None:
                self.runtime_ground.sync(torch.arange(self.sim.num_envs, device=self.sim.device))

        self.sim.recompute_constants(RecomputeLevel.set_const)
        self.rotation = terrain_rotation(self.xi)
        self.sync_ground(slice(None))

    def apply_runtime_friction(self):
        import warp as wp
        from .runtime_x1 import load_name

        names = list(source_model_joint_names())
        factors = self.xi[:, FRICTION]
        # A coupled mechanism uses one factor to preserve symmetric dissipation.
        if not self.cfg.runtime_dr_revision:
            for kind in ('left_ankle', 'right_ankle', 'waist', 'neck'):
                roll, pitch = names.index(kind+'_roll'), names.index(kind+'_pitch')
                factors[:, roll] = factors[:, pitch]

        physics = self.sim.runtime_x1_physics
        if ALIGNED_DR and not SERIAL:
            # Runtime uses one pitch multiplier for the coupled friction model.
            factors = factors.clone()
            for kind in ('left_ankle', 'right_ankle', 'waist'):
                factors[:, names.index(kind+'_roll')] = factors[:, names.index(kind+'_pitch')]

        wp.to_torch(physics.friction_scale)[:, self.policy_joint_v_adr] = factors
        ids = [self.sim.mj_model.tendon('robot/'+load_name(n)).id for n in names]
        default = self.sim.get_default_field
        self.sim.model.tendon_damping[:, ids] = default('tendon_damping')[ids] * self.xi[:, FRICTION]
        self.sim.model.tendon_frictionloss[:, ids] = default('tendon_frictionloss')[ids] * factors
        # All load friction lives on sum tendons / the identified callback.
        self.sim.model.dof_frictionloss[:, self.policy_joint_v_adr] = 0.
        if ALIGNED_DR:
            from .runtime_x1 import alignment_config
            upper = alignment_config()['actuator_physics']['upper_armature_kg_m2']
            scale_view = wp.to_torch(physics.friction_scale)
            # Absolute Coulomb range [0,.15], centred on nominal .075.
            for name in upper:
                j = names.index(name)
                scale_view[:, self.policy_joint_v_adr[j]] = 1. + (self.xi[:, FRICTION][:, j]-1.)/.3
            armature = self.xi[:, ARMATURE]
            wp.to_torch(physics.inertia_scale)[:, self.policy_joint_v_adr] = armature
            values = default('dof_armature')[self.policy_joint_v_adr] * armature
            if not SERIAL:
                for name in ('left_ankle_pitch', 'left_ankle_roll', 'right_ankle_pitch',
                             'right_ankle_roll', 'waist_pitch', 'waist_roll'):
                    values[:, names.index(name)] = 1.e-6
            self.sim.model.dof_armature[:, self.policy_joint_v_adr] = values

    def sync_ground(self, ids):
        # MJWarp skips world-welded geoms in _geom_local_to_global. Changing
        # model.geom_quat alone does not update the collision plane's cached pose.
        self.sim.data.geom_xmat[ids, self.ground_id] = self.rotation[ids]
        self.sim.data.geom_xpos[ids, self.ground_id] = 0.

    def reset(self, ids):
        self.sync_ground(ids)
        if not self.cfg.enabled:
            return
        selected = self.xi[ids].clone()
        if ALIGNED_DR:
            selected[:, COMMAND_DELAY] = torch.randint(0, 3, (len(ids),), device=self.sim.device).float()
        if not self.base_cfg.v3_contract and EMBODIMENT != "h2":
            selected[:, CALIBRATION].uniform_(-self.cfg.calibration_bound, self.cfg.calibration_bound)
        force, duration, period = sample_push_parameters(selected, self.cfg)
        selected[:, PUSH_FORCE], selected[:, PUSH_DURATION], selected[:, PUSH_PERIOD] = force, duration, period
        selected[:, PUSH_PHASE] = duration
        self.xi[ids] = selected
        self._disable_inactive_pushes(ids)
        self._reset_push_countdown(ids)

    def apply_push(self):
        if self.base_cfg.v3_contract:
            self.sim.data.xfrc_applied[:, self.root_id] = 0.
            self.push_countdown -= 1
            due = self.push_countdown <= 0
            active = due & (torch.rand(self.sim.num_envs, device=self.sim.device) < self.push_probability)
            kick = torch.zeros(self.sim.num_envs, 6, device=self.sim.device)
            if active.any():
                half_width = torch.tensor(
                    self.base_cfg.velocity_push_range,
                    device=self.sim.device,
                    dtype=kick.dtype,
                )
                kick[active] = (
                    torch.rand(int(active.sum().item()), 6, device=self.sim.device) * 2. - 1.
                ) * half_width * self.push_scale
                self.sim.data.qvel[:, self.robot.indexing.free_joint_v_adr] += kick
            if due.any():
                self._reset_push_countdown(due.nonzero(as_tuple=False).squeeze(-1))
            return kick[:, :3]

        force_world = (self.rotation @ push_force(self.xi).unsqueeze(-1)).squeeze(-1)
        self.sim.data.xfrc_applied[:, self.root_id, :3] = force_world
        self.sim.data.xfrc_applied[:, self.root_id, 3:] = 0.
        return force_world

    def advance(self, action=None):
        self.xi.copy_(advance_context(self.xi, self.cfg, action))

    def _reset_push_countdown(self, ids):
        lo, hi = self.base_cfg.velocity_push_interval_s
        low_steps = max(1, round(lo / .02))
        high_steps = max(low_steps + 1, round(hi / .02) + 1)
        self.push_countdown[ids] = torch.randint(
            low_steps, high_steps, (len(ids),), device=self.sim.device
        )


def source_model_joint_names():
    """Keep domain-randomization tensors on the 30 deployable drive joints."""
    from .robot_contract import JOINT_NAMES

    return JOINT_NAMES
