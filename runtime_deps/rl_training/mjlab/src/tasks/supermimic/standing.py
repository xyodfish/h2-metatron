"""Opt-in standing convergence reset contract, versioned in checkpoints."""
import math
import torch
from .mdp import clip_actions
from .randomization import CALIBRATION


STANDING_RESET = dict(mode='standing_convergence_v1', joint_pos_noise=.1,
    root_pos_noise=[.05, .05, .01], root_rot_noise=[.1, .1, .2],
    root_lin_vel_noise=.05, root_ang_vel_noise=.1, first_step_fraction=.25)


def normalize_reset_config(config):
    if config is None:
        return None
    if config.get('mode') != STANDING_RESET['mode'] or set(config) - set(STANDING_RESET):
        raise ValueError('Unsupported reset_config mode or fields')
    result = {**STANDING_RESET, **config}
    for key, value in result.items():
        if key == 'mode':
            continue
        values = value if key in ('root_pos_noise', 'root_rot_noise') else [value]
        if (key in ('root_pos_noise', 'root_rot_noise') and len(values) != 3
                or any(not math.isfinite(v) or v < 0 for v in values)):
            raise ValueError(f'Invalid reset_config {key}')
        if key in ('root_pos_noise', 'root_rot_noise'):
            result[key] = list(values)
    if result['first_step_fraction'] > 1:
        raise ValueError('first_step_fraction must be within [0, 1]')
    return result


def validate_standing_motion(motion):
    """Every goal must be the same finite stationary pose, including rotations."""
    for name in ('root_p', 'root_R', 'q', 'root_v', 'root_w', 'qd'):
        value = getattr(motion, name)
        target = torch.zeros_like(value) if name in ('root_v', 'root_w', 'qd') else value[:1].expand_as(value)
        if not torch.isfinite(value).all() or not torch.allclose(value, target, atol=1e-5, rtol=0):
            raise ValueError(f'Standing convergence requires a stationary reference: {name}')
    if (motion.clip_len < 2).any():
        raise ValueError('Standing convergence needs at least two reference frames')


def action_for_current_q(q, default_q, alpha, xi):
    """Invert the existing calibrated, scaled and clipped position-action map."""
    return clip_actions((q - default_q - xi[:, CALIBRATION]) / alpha)
