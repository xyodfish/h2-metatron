"""AMP_mjlab X1 torque-speed curves applied to native PD at every physics step.

Parameter snapshot (2026-10-22): AMP_mjlab/src/assets/robots/xeeform_x1/
xeeform_actuators.py motor classes. Speeds refer to gearbox output. As in AMP,
Y2=Y1 (no separate braking measurements); min(XML cap, fitted curve) preserves
the fitted slope. With parallel mapping disabled, ankle/waist joint speeds are
used directly: this is an independent-axis approximation, not a linkage model.
"""
import math

import warp as wp


# Knee-point rpm, zero-torque rpm, fitted low-speed Nm. Keep source fit precision.
MOTOR_CURVES = {
    'hip_knee': (128.360002, 230.324249, 285.4999),
    'waist': (148.218452, 263.704818, 123.5999),
    'ankle': (201.702439, 347.620771, 39.9999),
    'shoulder': (100.360214, 117.048030, 36.1999),
    'elbow_shoulder_yaw': (57.187118, 87.658379, 26.7999),
    'wrist_neck': (56.773500, 227.434298, 9.9999),
}


def motor_curve(name):
    """Return (constant-torque speed, cutoff speed, plateau), in rad/s and Nm."""
    if 'hip' in name or 'knee' in name:
        family = 'hip_knee'
    elif 'waist' in name:
        family = 'waist'
    elif 'ankle' in name:
        family = 'ankle'
    elif 'elbow' in name or 'shoulder_yaw' in name:
        family = 'elbow_shoulder_yaw'
    elif 'shoulder' in name:
        family = 'shoulder'
    elif 'wrist' in name or 'neck' in name:
        family = 'wrist_neck'
    else:
        raise ValueError(f'No X1 torque-speed curve for {name}')
    x1, x2, y = MOTOR_CURVES[family]
    return round(x1 * math.tau / 60, 6), round(x2 * math.tau / 60, 6), y


@wp.kernel
def _update_limits(ids: wp.array[int], curves: wp.array[wp.vec3], xml_caps: wp.array[float],
                   effort_scale: wp.array2d[float], velocity: wp.array2d[float],
                   limits: wp.array2d[wp.vec2]):
    world, j = wp.tid()
    actuator = ids[j]
    curve = curves[j]
    taper = wp.clamp((curve[1] - wp.abs(velocity[world, actuator])) / (curve[1] - curve[0]), 0.0, 1.0)
    cap = wp.min(xml_caps[j], curve[2] * taper) * effort_scale[world, j]
    limits[world, actuator] = wp.vec2(-cap, cap)


class TorqueSpeedLimiter:
    """Control callback: fresh velocities, before native actuator force evaluation.

    Captured by mjlab's step/forward CUDA graphs. Native PD and its randomized
    gains remain intact; changing a target once per control step cannot bypass
    the bound as velocity evolves over the four physics substeps.
    """
    def __init__(self, sim, robot, effort_scale=None):
        import torch

        from .robot import JOINT_NAMES, effort_limit
        if sim.wp_model.callback.control is not None:
            raise RuntimeError('X1 torque-speed limiter requires the control callback')
        if tuple(robot.actuator_names) != JOINT_NAMES:
            raise ValueError(
                'X1 torque-speed limiter requires actuator order to match JOINT_NAMES: '
                f'{robot.actuator_names}'
            )

        self.ids = wp.array(robot.indexing.ctrl_ids.cpu().numpy(), dtype=int, device=sim.wp_device)
        self.curves = wp.array([motor_curve(n) for n in JOINT_NAMES], dtype=wp.vec3, device=sim.wp_device)
        self.xml_caps = wp.array([effort_limit(n) for n in JOINT_NAMES], dtype=float, device=sim.wp_device)
        if effort_scale is None:
            effort_scale = torch.ones(sim.num_envs, len(JOINT_NAMES), device=sim.device)
        if effort_scale.shape != (sim.num_envs, len(JOINT_NAMES)):
            raise ValueError('Torque-speed effort scale must have shape [num_envs, 30]')

        self.effort_scale_torch = effort_scale
        self.effort_scale = wp.from_torch(self.effort_scale_torch)
        sim.expand_model_fields(('actuator_forcerange',))
        sim.wp_model.callback.control = self
        sim.create_graph()

    def __call__(self, model, data):
        wp.launch(_update_limits, dim=(data.nworld, self.ids.size),
                  inputs=[self.ids, self.curves, self.xml_caps, self.effort_scale,
                          data.actuator_velocity],
                  outputs=[model.actuator_forcerange], device=data.qpos.device)
