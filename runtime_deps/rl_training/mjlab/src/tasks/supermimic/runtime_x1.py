"""Runtime model and physics, with x1-description motor torque-speed curves."""

from functools import lru_cache
from pathlib import Path
import math
import os

import mujoco
import yaml


ASSETS = Path(os.environ.get('XEE_SUPERMIMIC_RUNTIME_ASSETS', str(Path(__file__).resolve().parents[3] / 'assets/x1/supermimic/runtime_e009d06_actuators_41bfc967'))).resolve()
XML = ASSETS / 'model/mjcf/xeeform_x1.xml'
SCENE = ASSETS / 'model/mjcf/scene.xml'
ALIGNED_DR = os.environ.get('XEE_SUPERMIMIC_RUNTIME_DR_V2') == '1'
SERIAL = os.environ.get('XEE_SUPERMIMIC_RUNTIME_SERIAL') == '1'


@lru_cache(maxsize=1)
def alignment_config():
    return yaml.safe_load((ASSETS / 'runtime_alignment_20261105.yaml').read_text())


@lru_cache(maxsize=1)
def motor_module():
    """Load only motor curves; do not invoke the source's model/physics builders."""
    import importlib.util
    import sys

    name = '_supermimic_x1_frozen_actuators'
    spec = importlib.util.spec_from_file_location(
        name, ASSETS / 'rl_actuator_cfg/xeeform_actuators.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def motor_curves():
    module = motor_module()
    result = {}
    for kind in ('Hip', 'Knee', 'Waist', 'Ankle', 'Shoulder', 'Elbow', 'Wrist', 'Neck'):
        cfg = getattr(module, kind + 'Motor')
        result[kind.lower()] = (cfg.X1, cfg.X2, cfg.Y1, cfg.Y1 if cfg.Y2 is None else cfg.Y2)

    return result


def joint_curve(name):
    kind = name.removeprefix('left_').removeprefix('right_').split('_')[0]
    if name.endswith('shoulder_yaw'):
        kind = 'elbow'

    return motor_curves()[kind]


@lru_cache(maxsize=1)
def configuration():
    return {
        name: yaml.safe_load((ASSETS / 'runtime_config' / f'{name}.yaml').read_text())
        for name in ('simulation', 'hardware', 'dynamics_compensation')
    }


def gap_name(name):
    return name + '__backlash_gap'


def load_name(name):
    return name + '__backlash_load'


def model_spec():
    """Port of Runtime LoadBacklashModel; retain original collision properties."""
    spec = mujoco.MjSpec.from_file(str(XML))
    model = spec.compile()
    config = configuration()['simulation']['backlash']
    if not config['enabled']:
        raise ValueError('This frozen Runtime contract requires backlash')

    for key in list(spec.keys):
        spec.delete(key)

    names = [model.joint(int(model.actuator_trnid[a, 0])).name for a in range(model.nu)]
    # MjSpec element IDs are stale during topology edits; cache owners first.
    entries = [(name, spec.joint(name), spec.joint(name).parent) for name in names]
    for name, drive, body in entries:
        width = config['joint_total_width_deg'].get(name, config['total_width_deg'])
        half = math.radians(width) / 2
        gap = body.add_joint(
            name=gap_name(name), type=mujoco.mjtJoint.mjJNT_HINGE,
            pos=tuple(drive.pos), axis=tuple(drive.axis),
            limited=True, range=(-half, half), armature=0., damping=0.,
            frictionloss=0., stiffness=0., ref=0., springref=0., margin=0.,
            actfrclimited=False, group=5,
            solref_limit=(.004, 1.), solimp_limit=(.999, .999, .001, .5, 2.),
        )
        load = spec.add_tendon(
            name=load_name(name), limited=bool(model.joint(name).limited[0]),
            range=tuple(drive.range), margin=float(drive.margin),
            damping=float(drive.damping[0]), frictionloss=float(drive.frictionloss),
            stiffness=float(drive.stiffness[0]),
            solref_limit=tuple(drive.solref_limit), solimp_limit=tuple(drive.solimp_limit),
            solref_friction=tuple(drive.solref_friction), solimp_friction=tuple(drive.solimp_friction),
            group=5, rgba=(.5, .5, .5, 0.),
        )
        load.wrap_joint(name, 1.)
        load.wrap_joint(gap.name, 1.)
        drive.limited = False
        drive.damping = [0., 0., 0.]
        drive.stiffness = [0., 0., 0.]
        drive.frictionloss = 0.

    # Refresh element IDs after adding gap joints before resolving names again.
    spec.compile()
    # Runtime IdentifiedSimulationDynamics::initialize overrides only identified terms.
    groups = configuration()['dynamics_compensation']['joint_dynamics_parameters']
    for name, inertia in groups['direct_joint_rotor_inertia'].items():
        spec.joint(name).armature = float(inertia)

    for name, friction in groups['direct_joint_friction'].items():
        spec.tendon(load_name(name)).damping = [float(friction['viscous']), 0., 0.]
        spec.tendon(load_name(name)).frictionloss = 0.

    for prefix, friction in (
        ('left_ankle', groups['ankle_structure_friction']['left']),
        ('right_ankle', groups['ankle_structure_friction']['right']),
        ('waist', groups['waist_structure_friction']),
    ):
        for axis in ('pitch', 'roll'):
            name = prefix + '_' + axis
            spec.joint(name).armature = 1.e-6
            spec.tendon(load_name(name)).damping = [float(friction[axis]['viscous']), 0., 0.]
            spec.tendon(load_name(name)).frictionloss = 0.

    if ALIGNED_DR:
        for name, inertia in alignment_config()['actuator_physics']['upper_armature_kg_m2'].items():
            spec.joint(name).armature = float(inertia)
            spec.tendon(load_name(name)).damping = [.05, 0., 0.]
            spec.tendon(load_name(name)).frictionloss = 0.

    if SERIAL:
        module = motor_module()
        for side in ('left', 'right'):
            for axis in ('pitch', 'roll'):
                spec.joint(side+'_ankle_'+axis).armature = module.AnkleMotor.armature
        for axis in ('pitch', 'roll'):
            spec.joint('waist_'+axis).armature = module.WaistMotor.armature

    return spec


def robot_cfg(joint_names, default_q):
    from mjlab.actuator import BuiltinMotorActuatorCfg
    from mjlab.entity import EntityCfg, EntityArticulationInfoCfg

    def spec_fn():
        spec = model_spec()
        for actuator in list(spec.actuators):
            spec.delete(actuator)

        return spec

    baseline = model_spec().compile()
    actuators = tuple(BuiltinMotorActuatorCfg(
        target_names_expr=(name,), effort_limit=float(baseline.jnt_actfrcrange[baseline.joint(name).id, 1]),
        armature=float(baseline.dof_armature[baseline.joint(name).dofadr[0]]), frictionloss=0.,
    ) for name in joint_names)
    return EntityCfg(spec_fn=spec_fn, sort_actuators=True,
                     articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=.9),
                     init_state=EntityCfg.InitialStateCfg(pos=(0., 0., 1.03),
                         joint_pos={**dict(zip(joint_names, default_q)), '.*__backlash_gap': 0.}))
