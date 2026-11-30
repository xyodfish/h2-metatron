"""X1 native PD, speed derating, self collisions, and optional knee backlash.

Fractional feedback delay belongs to the observation/randomization layer.
Set BFM_X1_XML before importing to use another copy of the same X1 model.
Set BFM_X1_BACKLASH_GROUND_V3=1 only for the frozen H2-TCN V3 contract.
"""
from functools import lru_cache
import json
import math
import os
from pathlib import Path

import mujoco
import numpy as np

from .paths import MOTION_DIR

MJLAB_ROOT = Path(__file__).resolve().parents[3]
ASSET_ROOT = MJLAB_ROOT / 'assets/x1/supermimic'
LEGACY_XML = ASSET_ROOT / 'x1_legacy_a919ef3/mjcf/xeeform_x1.xml'
SOLE_XML = ASSET_ROOT / 'x1_98cb506/mjcf/xeeform_x1.xml'
MULTICONTACT_XML = ASSET_ROOT / 'x1_98cb506/mjcf/xeeform_x1_v3_multicontact.xml'
DEPLOYMENT_PD_CONFIG = ASSET_ROOT / 'x1_deployment_pd.json'
MJCF_PATH = Path(os.environ.get('BFM_X1_XML', SOLE_XML)).resolve()
# MuJoCo-Warp 3.8.1's default 24-edge EPA workspace overflows on X1 self contacts.
EPA_HORIZON_CAPACITY = 64
LEGACY_PD_PROFILE = 'bfm-x1-independent-pd-v3-speed-self-collision'
DEPLOYMENT_PD_PROFILE = 'bfm-x1-independent-pd-v4-deployment-gains'
USER_PD_PROFILE = 'bfm-x1-independent-pd-v5-user-gains-feedback'
BACKLASH_GROUND_V3 = os.environ.get('BFM_X1_BACKLASH_GROUND_V3', '0') == '1'
RUNTIME_X1 = os.environ.get('XEE_SUPERMIMIC_RUNTIME_X1', '0') == '1'
TORQUE_SPEED_LIMITER = not RUNTIME_X1
if RUNTIME_X1:
    from .runtime_x1 import XML
    if BACKLASH_GROUND_V3:
        raise ValueError('Runtime X1 cannot use the legacy V4 plant')
    if 'BFM_X1_XML' in os.environ and MJCF_PATH != XML.resolve():
        raise ValueError('Runtime X1 requires its frozen Runtime XML')
    MJCF_PATH = XML.resolve()
FOOT_BODY_NAMES = ('left_ankle_roll_link', 'right_ankle_roll_link')
FOOT_SITE_NAMES = ('left_foot', 'right_foot')
BACKLASH_JOINT_NAMES = ('left_knee_backlash', 'right_knee_backlash')
LOAD_TENDON_NAMES = ('left_knee_load', 'right_knee_load')
CAPSULE7_FOOT_GEOM_NAMES = tuple(
    f'{side}_foot{index}_collision'
    for side in ('left', 'right')
    for index in range(1, 8)
)

# X1 ankle-roll-frame centerlines.  A 10 mm capsule radius preserves the
# multi-cylinder sole's -55..194 mm x, +/-45 mm y, and -48 mm bottom envelope.
_CAPSULE7_CENTERLINES = (
    (.065, -.035, .154, -.035),
    (-.030, -.025, .154, -.025),
    (-.045, -.015, .170, -.015),
    (-.045, .000, .184, .000),
    (-.045, .015, .170, .015),
    (-.030, .025, .154, .025),
    (.065, .035, .154, .035),
)

with DEPLOYMENT_PD_CONFIG.open() as config_file:
    DEPLOYMENT_PD = {name: tuple(gains) for name, gains in json.load(config_file).items()}


@lru_cache(maxsize=1)
def source_model():
    return mujoco.MjModel.from_xml_path(str(MJCF_PATH))


JOINT_NAMES = tuple(source_model().joint(j).name for j in range(source_model().njnt)
                    if source_model().jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE)
NUM_J = len(JOINT_NAMES)
if NUM_J != 30:
    raise ValueError(f'Expected the 30-axis X1 XML, found {NUM_J} joints in {MJCF_PATH}')
TRACKED_BODIES = (
    'pelvis', 'left_hip_roll_link', 'left_knee_link', 'left_ankle_roll_link',
    'right_hip_roll_link', 'right_knee_link', 'right_ankle_roll_link', 'torso_link',
    'left_shoulder_roll_link', 'left_elbow_link', 'left_wrist_roll_link',
    'right_shoulder_roll_link', 'right_elbow_link', 'right_wrist_roll_link',
)


def _legacy_pd_gains(name):
    if 'ankle' in name or 'neck' in name:
        return 40., 2.
    if name.startswith('waist'):
        return 150., 3.
    if 'wrist' in name:
        return 40., 0.2
    if 'shoulder_yaw' in name:
        return 80., 2.
    if 'shoulder' in name or 'elbow' in name:
        return 200., 3.
    return 200., 4.


def pd_gains(name, profile=None):
    profile = profile or os.environ.get('BFM_X1_PD_PROFILE', USER_PD_PROFILE)
    if profile == LEGACY_PD_PROFILE:
        return _legacy_pd_gains(name)
    if profile == USER_PD_PROFILE:
        if 'hip' in name or 'knee' in name:
            return 300., 20.
        if 'ankle' in name:
            return 40., 3.
        if name == 'waist_yaw':
            return 100., 6.
        if name.startswith('waist'):
            return 190., 10.
        if name.startswith('neck'):
            return 20., 2.
        return _legacy_pd_gains(name)
    if profile != DEPLOYMENT_PD_PROFILE:
        raise ValueError(f'Checkpoint X1 physical/control configuration does not match: {profile}')
    try:
        return DEPLOYMENT_PD[name]
    except KeyError as exc:
        raise ValueError(f'Missing X1 deployment gains for joint: {name}') from exc


def effort_limit(name):
    m = source_model()
    jid = m.joint(name).id
    lo, hi = m.jnt_actfrcrange[jid]
    if not m.jnt_actfrclimited[jid] or lo >= 0 or not np.isclose(-lo, hi):
        raise ValueError(f'{name}: expected a finite symmetric XML torque limit')
    return float(hi)


def action_scale(name):
    # Independent of deployment gains: preserve learned action -> joint target.
    return 0.25 * effort_limit(name) / _legacy_pd_gains(name)[0]


def default_joint_pos_list():
    return [math.radians(8 if 'knee' in n else -4 if 'hip_pitch' in n or 'ankle_pitch' in n else 0)
            for n in JOINT_NAMES]


def _robot_spec(xml_path: Path, *, knee_backlash: bool) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(xml_path))
    # Keep the original assets and collision geometry. Only replace the actuators.
    mesh_dir = (xml_path.parent / spec.meshdir).resolve()
    spec.assets = {f'{spec.meshdir}/{p.name}': p.read_bytes()
                   for p in mesh_dir.iterdir() if p.is_file()}
    for actuator in list(spec.actuators):
        spec.delete(actuator)

    for sensor in list(spec.sensors):
        spec.delete(sensor)

    for key in list(spec.keys):
        spec.delete(key)

    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            # Preserve source collision masks/exclusions, including cross-leg contacts.
            geom.condim = 3
            geom.friction[0] = 1.0

    site_names = {site.name for site in spec.sites}
    for side in ('left', 'right'):
        name = f'{side}_palm'
        if name not in site_names:
            body = next(
                item for item in spec.bodies
                if item.name == f'{side}_wrist_roll_link'
            )
            body.add_site(name=name, pos=(0., 0., -.03), size=(.01, .01, .01))

    if knee_backlash:
        _add_knee_backlash(spec)

    return spec


def robot_spec():
    return _robot_spec(MJCF_PATH, knee_backlash=BACKLASH_GROUND_V3)


def _add_imu_sensors(spec: mujoco.MjSpec) -> None:
    for name, sensor_type in (
        ('imu_ang_vel', mujoco.mjtSensor.mjSENS_GYRO),
        ('imu_lin_vel', mujoco.mjtSensor.mjSENS_VELOCIMETER),
        ('imu_lin_acc', mujoco.mjtSensor.mjSENS_ACCELEROMETER),
    ):
        spec.add_sensor(
            name=name,
            type=sensor_type,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname='imu',
        )


def x1_h2_multicontact_backlash_spec():
    """Explicit plant for the manager-based H2-framework X1 task."""
    spec = _robot_spec(MULTICONTACT_XML, knee_backlash=True)
    _add_imu_sensors(spec)
    return spec


def _replace_x1_foot_collisions_with_capsule7(spec: mujoco.MjSpec) -> None:
    old_names = {
        f'{side}_{kind}_{index}_collision'
        for side in ('left', 'right')
        for kind, count in (('toe', 3), ('sole', 8))
        for index in range(1, count + 1)
    }
    old_geoms = [geom for geom in spec.geoms if geom.name in old_names]
    if {geom.name for geom in old_geoms} != old_names:
        missing = sorted(old_names - {geom.name for geom in old_geoms})
        raise ValueError(f'X1 multi-contact foot geoms are incomplete: {missing}')

    for geom in old_geoms:
        spec.delete(geom)

    for side, contype, conaffinity in (
        ('left', 2, 5),
        ('right', 4, 3),
    ):
        foot = next(
            body for body in spec.bodies
            if body.name == f'{side}_ankle_roll_link'
        )
        for index, (x0, y0, x1, y1) in enumerate(
            _CAPSULE7_CENTERLINES, start=1
        ):
            foot.add_geom(
                name=f'{side}_foot{index}_collision',
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=(x0, y0, -.038, x1, y1, -.038),
                size=(.01, 0., 0.),
                contype=contype,
                conaffinity=conaffinity,
                condim=3,
                friction=(1., .005, .0001),
                group=3,
                rgba=(.38, .7, .36, 1.),
            )


def x1_h2_capsule7_backlash_spec():
    """X1 H2-framework plant with a fitted seven-capsule sole per foot."""
    spec = _robot_spec(MULTICONTACT_XML, knee_backlash=True)
    _replace_x1_foot_collisions_with_capsule7(spec)
    _add_imu_sensors(spec)
    return spec


def _add_knee_backlash(spec):
    """Move knee load-side limit, damping, and friction to q_drive + q_gap."""
    for side in ('left', 'right'):
        drive = next(joint for joint in spec.joints if joint.name == f'{side}_knee')
        load_range = tuple(float(value) for value in drive.range)
        load_damping = float(drive.damping[0])
        load_friction = float(drive.frictionloss)
        drive.limited = False
        drive.damping = [0., 0., 0.]
        drive.frictionloss = 0.
        backlash = drive.parent.add_joint(
            name=f'{side}_knee_backlash',
            type=mujoco.mjtJoint.mjJNT_HINGE,
            pos=tuple(float(value) for value in drive.pos),
            axis=tuple(float(value) for value in drive.axis),
            limited=True,
            range=(-math.radians(2.5), math.radians(2.5)),
            armature=0.,
            damping=0.,
            frictionloss=0.,
            stiffness=0.,
            ref=0.,
            springref=0.,
            actfrclimited=False,
            solref_limit=(.01, 1.),
            solimp_limit=(.99, .999, .001, .5, 2.),
        )
        load = spec.add_tendon(
            name=f'{side}_knee_load',
            limited=True,
            range=load_range,
            damping=load_damping,
            frictionloss=load_friction,
            solref_limit=(.01, 1.),
            solimp_limit=(.99, .999, .001, .5, 2.),
        )
        load.wrap_joint(drive.name, 1.)
        load.wrap_joint(backlash.name, 1.)


def _robot_cfg(spec_fn, model: mujoco.MjModel, *, knee_backlash: bool):
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityCfg, EntityArticulationInfoCfg

    actuators = tuple(BuiltinPositionActuatorCfg(
        target_names_expr=(n,), stiffness=pd_gains(n)[0], damping=pd_gains(n)[1],
        effort_limit=float(model.jnt_actfrcrange[model.joint(n).id, 1]),
        armature=float(model.dof_armature[model.joint(n).dofadr[0]]),
        frictionloss=(0. if knee_backlash and n.endswith('_knee')
                      else float(model.dof_frictionloss[model.joint(n).dofadr[0]])),
    ) for n in JOINT_NAMES)

    return EntityCfg(spec_fn=spec_fn, sort_actuators=True,
                     articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=0.9),
                     init_state=EntityCfg.InitialStateCfg(pos=(0., 0., 1.03),
                         joint_pos=dict(zip(JOINT_NAMES, default_joint_pos_list()))))


def robot_cfg():
    if RUNTIME_X1:
        from .runtime_x1 import robot_cfg as runtime_robot_cfg
        return runtime_robot_cfg(JOINT_NAMES, default_joint_pos_list())

    return _robot_cfg(
        robot_spec, source_model(), knee_backlash=BACKLASH_GROUND_V3
    )


def x1_h2_multicontact_backlash_robot_cfg():
    """X1 multi-point foot plus passive-knee plant without import-time flags."""
    model = mujoco.MjModel.from_xml_path(str(MULTICONTACT_XML))
    return _robot_cfg(
        x1_h2_multicontact_backlash_spec,
        model,
        knee_backlash=True,
    )


def x1_h2_capsule7_backlash_robot_cfg():
    """X1 seven-capsule foot plus passive-knee plant."""
    model = mujoco.MjModel.from_xml_path(str(MULTICONTACT_XML))
    return _robot_cfg(
        x1_h2_capsule7_backlash_spec,
        model,
        knee_backlash=True,
    )


def robot_signature(profile=None, xml_path=None):
    """Reject checkpoints trained with a different physical/control configuration."""
    import hashlib
    from .drive import motor_curve
    xml_path = Path(xml_path or MJCF_PATH)
    model = source_model() if xml_path == MJCF_PATH else mujoco.MjModel.from_xml_path(str(xml_path))
    limits = [float(model.jnt_actfrcrange[model.joint(n).id, 1]) for n in JOINT_NAMES]
    profile = profile or os.environ.get('BFM_X1_PD_PROFILE', USER_PD_PROFILE)
    signature = dict(profile=profile, xml_sha256=hashlib.sha256(xml_path.read_bytes()).hexdigest(),
                joint_names=list(JOINT_NAMES), gains=[list(pd_gains(n, profile)) for n in JOINT_NAMES],
                torque_limits=limits,
                action_scales=[.25 * cap / _legacy_pd_gains(n)[0] for n, cap in zip(JOINT_NAMES, limits)],
                control_dt=0.02, physics_dt=0.005, friction=1.0, self_collision=True,
                collision_filter='source-xml', torque_speed_curves=[list(motor_curve(n)) for n in JOINT_NAMES],
                epa_horizon_capacity=EPA_HORIZON_CAPACITY,
                torque_speed_rule='min-xml-fit-symmetric-every-physics-step-v1',
                terrain_cache='mjwarp-static-geom-v1')
    if profile == USER_PD_PROFILE:
        signature['feedback_model'] = 'control-frame-linear-vectors-geodesic-orientation-v1'
    # Keep historical signatures readable; new assets fingerprint mesh contents too.
    if xml_path.resolve() != LEGACY_XML.resolve():
        import xml.etree.ElementTree as ET
        root = ET.parse(xml_path).getroot()
        meshdir = xml_path.parent / root.find('compiler').get('meshdir', '')
        digest = hashlib.sha256(xml_path.read_bytes())
        for name in sorted({e.get('file') for e in root.findall('./asset/mesh')}):
            digest.update(name.encode())
            digest.update((meshdir / name).read_bytes())
        signature['asset_sha256'] = digest.hexdigest()
    if RUNTIME_X1:
        from .runtime_x1 import ASSETS, motor_curves
        from .runtime_x1 import SERIAL
        signature['plant'] = ('xee-runtime-serial-description-tn-v1' if SERIAL
                              else 'xee-runtime-e009d06-description-tn-v1')
        signature['torque_speed_curves'] = motor_curves()
        signature['torque_speed_rule'] = ('description-independent-joint-motor-tn' if SERIAL
                                          else 'description-motor-tn-runtime-jacobian-common-scale')
        signature['torque_speed_source_sha256'] = hashlib.sha256(
            (ASSETS / 'rl_actuator_cfg/xeeform_actuators.py').read_bytes()).hexdigest()
        signature['collision_filter'] = 'runtime-scene-source-properties'
        signature['runtime_configs'] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ASSETS / 'runtime_config').glob('*.yaml'))
        }
        from .runtime_x1 import ALIGNED_DR
        if ALIGNED_DR:
            signature['runtime_randomization_v2'] = hashlib.sha256((ASSETS / 'runtime_alignment_20261105.yaml').read_bytes()).hexdigest()
        signature['runtime_implementation'] = {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('runtime_x1.py', 'runtime_x1_physics.py')
        }

    return signature


def validate_deployment_pd_migration(source_signature):
    """Allow only the known v3 -> deployment gain change, never other physics."""
    if source_signature != robot_signature(LEGACY_PD_PROFILE):
        raise ValueError('PD migration source physical/control configuration does not match the known v3 profile')


def validate_user_pd_migration(source_signature):
    if source_signature not in [robot_signature(p) for p in (LEGACY_PD_PROFILE, DEPLOYMENT_PD_PROFILE)]:
        raise ValueError('User PD migration source physical/control configuration does not match known v3/v4 profiles')


def validate_sole_migration(source_signature, source_xml):
    """Explicit legacy-foot -> pinned-sole migration, with identical joint dynamics."""
    if Path(source_xml).resolve() != LEGACY_XML.resolve() or MJCF_PATH != SOLE_XML.resolve():
        raise ValueError('Sole migration configuration must use known legacy and pinned sole assets')
    if source_signature != robot_signature(source_signature.get('profile'), xml_path=source_xml):
        raise ValueError('Sole migration source physical/control configuration does not match')
    old = mujoco.MjModel.from_xml_path(str(source_xml))
    new = source_model()
    for field in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'body_pos', 'body_quat',
                  'body_parentid', 'jnt_type', 'jnt_axis', 'jnt_pos', 'jnt_range', 'jnt_actfrcrange',
                  'dof_armature', 'dof_damping', 'dof_frictionloss'):
        if not np.array_equal(getattr(old, field), getattr(new, field)):
            raise ValueError(f'Sole migration changes unrelated physical configuration: {field}')


def validate_multicontact_migration(source_signature, source_xml):
    """Allow the pinned merged sole -> pinned multi-primitive sole migration only."""
    if Path(source_xml).resolve() != SOLE_XML.resolve() or MJCF_PATH != MULTICONTACT_XML.resolve():
        raise ValueError('Multi-contact migration must use the pinned merged and multi-primitive sole assets')
    if source_signature != robot_signature(source_signature.get('profile'), xml_path=source_xml):
        raise ValueError('Multi-contact migration source physical/control configuration does not match')

    old = mujoco.MjModel.from_xml_path(str(source_xml))
    new = source_model()
    for field in (
            'body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'body_pos', 'body_quat',
            'body_parentid', 'jnt_type', 'jnt_axis', 'jnt_pos', 'jnt_range', 'jnt_actfrcrange',
            'dof_armature', 'dof_damping', 'dof_frictionloss'):
        if not np.array_equal(getattr(old, field), getattr(new, field)):
            raise ValueError(f'Multi-contact migration changes unrelated physical configuration: {field}')
