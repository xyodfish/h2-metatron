"""Pinned official 31-DoF Unitree H2 contract for SuperMimic."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import os
from pathlib import Path

import mujoco
import numpy as np


MJLAB_ROOT = Path(__file__).resolve().parents[3]
ASSET_ROOT = MJLAB_ROOT / "assets/unitree_h2/supermimic_official_2ac63ffc"
MJCF_PATH = ASSET_ROOT / "h2_mujoco.xml"
SOLE_XML = MJCF_PATH
XML_SHA256 = "2ac63ffc436fd4a368a448acacfd4f0915e7f986596b254fa681b6a95b69c47f"
EPA_HORIZON_CAPACITY = 64
PROFILE = "unitree-h2-official-ideal-pd-v1"
LEGACY_PD_PROFILE = PROFILE
DEPLOYMENT_PD_PROFILE = PROFILE
USER_PD_PROFILE = PROFILE
BACKLASH_GROUND_V3 = False
BACKLASH_JOINT_NAMES: tuple[str, ...] = ()
LOAD_TENDON_NAMES: tuple[str, ...] = ()
CAPSULE7_FOOT_GEOM_NAMES: tuple[str, ...] = ()
TORQUE_SPEED_LIMITER = False
FOOT_BODY_NAMES = ("left_ankle_pitch_link", "right_ankle_pitch_link")
FOOT_SITE_NAMES = ("left_foot", "right_foot")
TRACKED_BODIES = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_pitch_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_pitch_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
) + (("head_yaw_link",) if os.environ.get("XEE_SUPERMIMIC_H2_TRACK_HEAD") == "1" else ())
JOINT_NAMES = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_roll_joint",
  "left_ankle_pitch_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_roll_joint",
  "right_ankle_pitch_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "head_pitch_joint",
  "head_yaw_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)
NUM_J = len(JOINT_NAMES)


def _verify_asset() -> None:
  digest = hashlib.sha256(MJCF_PATH.read_bytes()).hexdigest()
  if digest != XML_SHA256:
    raise RuntimeError(f"H2 XML digest mismatch: expected {XML_SHA256}, got {digest}")


def _spec() -> mujoco.MjSpec:
  _verify_asset()
  spec = mujoco.MjSpec.from_file(str(MJCF_PATH))
  spec.assets = {
    f"{spec.meshdir}/{path.name}": path.read_bytes()
    for path in (ASSET_ROOT / "meshes").iterdir()
    if path.is_file()
  }
  for actuator in list(spec.actuators):
    spec.delete(actuator)

  for sensor in list(spec.sensors):
    spec.delete(sensor)

  for key in list(spec.keys):
    spec.delete(key)

  for body in spec.bodies:
    collisions = [
      geom for geom in body.geoms if geom.contype != 0 or geom.conaffinity != 0
    ]
    if body.name in FOOT_BODY_NAMES:
      if len(collisions) != 7:
        raise RuntimeError(f"{body.name}: expected 7 official foot collision geoms")

      side = body.name.split("_", 1)[0]
      for index, geom in enumerate(collisions, start=1):
        geom.name = f"{side}_foot{index}_collision"

  for side, y in (("left", 0.0365), ("right", -0.0365)):
    foot = next(body for body in spec.bodies if body.name == f"{side}_ankle_pitch_link")
    foot.add_site(name=f"{side}_foot", pos=(0.04, y, -0.05), size=(0.01, 0.0, 0.0))
    wrist = next(body for body in spec.bodies if body.name == f"{side}_wrist_yaw_link")
    wrist.add_site(name=f"{side}_palm", pos=(0.08, 0.0, 0.0), size=(0.01, 0.0, 0.0))

  return spec


def robot_spec() -> mujoco.MjSpec:
  return _spec()


@lru_cache(maxsize=1)
def source_model() -> mujoco.MjModel:
  return _spec().compile()


def pd_gains(name: str, profile: str | None = None) -> tuple[float, float]:
  if profile not in (None, PROFILE):
    raise ValueError(f"unsupported H2 PD profile: {profile}")

  if "hip_" in name or "knee" in name:
    return 200.0, 4.0
  if "ankle_" in name:
    return 40.0, 2.0
  if name == "waist_yaw_joint":
    return 150.0, 3.0
  if name in ("waist_roll_joint", "waist_pitch_joint"):
    return 150.0, 3.0
  if "head_" in name:
    return 50.0, 5.0
  if "shoulder_" in name or "elbow" in name or "wrist_roll" in name:
    return 40.0, 2.0
  if "wrist_pitch" in name or "wrist_yaw" in name:
    return 20.0, 1.0

  raise ValueError(f"missing official H2 gains for {name}")


def effort_limit(name: str) -> float:
  model = source_model()
  joint_id = model.joint(name).id
  low, high = model.jnt_actfrcrange[joint_id]
  if not model.jnt_actfrclimited[joint_id] or low >= 0 or not np.isclose(-low, high):
    raise ValueError(f"{name}: expected finite symmetric effort limits")

  return float(high)


def action_scale(name: str) -> float:
  del name
  return 0.25


def default_joint_pos_list() -> list[float]:
  return [0.0] * NUM_J


def robot_cfg():
  from mjlab.actuator import BuiltinPositionActuatorCfg
  from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

  model = source_model()
  actuators = tuple(
    BuiltinPositionActuatorCfg(
      target_names_expr=(name,),
      stiffness=pd_gains(name)[0],
      damping=pd_gains(name)[1],
      effort_limit=effort_limit(name),
      armature=float(model.dof_armature[model.joint(name).dofadr[0]]),
      frictionloss=float(model.dof_frictionloss[model.joint(name).dofadr[0]]),
    )
    for name in JOINT_NAMES
  )
  return EntityCfg(
    spec_fn=robot_spec,
    sort_actuators=True,
    articulation=EntityArticulationInfoCfg(
      actuators=actuators,
      soft_joint_pos_limit_factor=0.9,
    ),
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, 1.03),
      joint_pos=dict(zip(JOINT_NAMES, default_joint_pos_list(), strict=True)),
    ),
  )


def robot_signature(profile: str | None = None, xml_path=None) -> dict[str, object]:
  if profile not in (None, PROFILE):
    raise ValueError(f"unsupported H2 PD profile: {profile}")
  if xml_path is not None and Path(xml_path).resolve() != MJCF_PATH.resolve():
    raise ValueError("H2 SuperMimic only accepts the pinned repository asset")

  digest = hashlib.sha256(MJCF_PATH.read_bytes())
  for path in sorted((ASSET_ROOT / "meshes").iterdir()):
    if path.is_file():
      digest.update(path.name.encode())
      digest.update(path.read_bytes())

  return {
    "embodiment": "unitree_h2",
    "profile": PROFILE,
    "xml_sha256": XML_SHA256,
    "asset_sha256": digest.hexdigest(),
    "joint_names": list(JOINT_NAMES),
    "tracked_bodies": list(TRACKED_BODIES),
    "gains": [list(pd_gains(name)) for name in JOINT_NAMES],
    "torque_limits": [effort_limit(name) for name in JOINT_NAMES],
    "control_dt": 0.02,
    "physics_dt": 0.005,
    "torque_speed_rule": "none-official-effort-limits-only",
  }


def validate_deployment_pd_migration(source_signature) -> None:
  del source_signature
  raise ValueError("H2 from-zero run does not support X1 checkpoint migrations")


validate_user_pd_migration = validate_deployment_pd_migration
validate_sole_migration = validate_deployment_pd_migration
validate_multicontact_migration = validate_deployment_pd_migration
