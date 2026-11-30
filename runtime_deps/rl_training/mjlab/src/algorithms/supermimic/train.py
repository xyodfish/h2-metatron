"""SuperMimic training (Algorithm A.1): collect -> fit world model -> BPTT policy + critic update."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

MJLAB_ROOT = Path(__file__).resolve().parents[3]
MOTION_DIR = Path(
    os.environ.get(
        "XEE_SUPERMIMIC_DATASET_ROOT",
        "/media/xiayu/xee-motion/motion_datasets/x1_supermimic",
    )
) / "lafan40/motions"


parser = argparse.ArgumentParser()
parser.add_argument("--embodiment", choices=("x1", "h2"), default="x1")
parser.add_argument('--runtime_serial', action='store_true', help='Independent-joint approximation, no parallel dynamics or workspace')
parser.add_argument('--runtime_assets', help='Frozen Runtime configuration and robot asset directory')
parser.add_argument('--lafan_disco_curriculum', action='store_true', help='30k compact LAFAN to Disco curriculum')
parser.add_argument('--runtime_randomization_v2', action='store_true', help='Pinned Runtime randomization including rotor inertia and command delay')
parser.add_argument('--runtime_x1', action='store_true', help='Use frozen Runtime e009d06 X1 plant')
parser.add_argument('--resume_runtime_randomization', action='store_true',
                    help='Restore V5 randomization on Runtime; preserve learning state in a new run')
parser.add_argument('--resume_x1_head_reward', action='store_true',
                    help='Add X1 head orientation tracking only; full-state resume in a new run')
parser.add_argument(
    "--h2-track-head",
    action="store_true",
    help="Include H2 head_yaw_link in body tracking; fresh H2 runs only",
)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--iterations", type=int, default=320_000)
parser.add_argument("--buffer_steps", type=int, default=500)
parser.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
parser.add_argument("--horizon", type=int, default=32)
parser.add_argument("--goal_frames", type=int, default=10)
parser.add_argument("--hist", type=int, default=10)
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_batches", type=int, default=10)
parser.add_argument("--wm_batch", type=int, default=512)
parser.add_argument("--pi_batch", type=int, default=256)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument("--action_noise", type=float, default=0.1)
parser.add_argument('--deterministic_env_fraction', type=float, default=None,
                    help='Fraction of fixed collector worlds without action exploration noise; default: inherit on resume, otherwise 0')
parser.add_argument("--critic_epochs", type=int, default=5)
parser.add_argument("--critic_minibatches", type=int, default=4)
parser.add_argument("--no_critic", action="store_true")
parser.add_argument("--warmup_steps", type=int, default=64, help="sim steps before any update")
parser.add_argument("--wm_only_iters", type=int, default=500, help="world-model-only iterations at the start")
parser.add_argument('--resume_wm_only_iters', type=int, default=0,
                    help='World-model-only updates at the start of this resume; not inherited on later resumes')
parser.add_argument('--resume_slip_friction', action='store_true',
                    help='Explicit new-run migration: zero-base joint friction U[0,.15] N m and stance slip penalty -2; requires labeled motions and WM warmup')
parser.add_argument('--resume_contact_slip', action='store_true',
                    help='New-run migration: bounded contact-speed and yaw penalties, plus zero-base joint friction; requires labeled motions and WM warmup')
parser.add_argument('--resume_slip_linear_tail', action='store_true',
                    help='Reward-only new-run migration from contact mode: add linear slip cost above0.2m/s; preserve physics/motions')
parser.add_argument('--resume_support_reference_slip', action='store_true',
                    help='Reward-only migration from original contact checkpoint: support-point velocity residual, slip weight x2')
parser.add_argument('--resume_contact_penalty_scale', type=float, default=None,
                    help='New-run reward-only migration: multiply existing contact tangential/spin weights; preserve all physics/data')
parser.add_argument('--resume_foot_orientation_weight', type=float, default=None,
                    help='New-run reward-only migration: set weight of existing two foot orientation errors; all other tracking/physics unchanged')
parser.add_argument('--resume_foot_position_weight', type=float, default=None,
                    help='New-run reward-only migration: set weight of existing two foot position errors; preserves reference anchoring and physics')
parser.add_argument("--lr_decay_iters", type=int, default=250_000)
parser.add_argument("--ckpt_every", type=int, default=2000)
parser.add_argument("--log_every", type=int, default=50)
parser.add_argument("--motion_dir", type=str, default=str(MOTION_DIR))
parser.add_argument("--log_dir", type=str, default=str(MJLAB_ROOT / "logs/supermimic/x1"))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", type=str, default=None)
parser.add_argument('--resume_motion_dir', help='Explicitly replace the checkpoint motion library while resuming; requires a new run directory')
parser.add_argument('--resume_deployment_pd', action='store_true',
                    help='Migrate known v3 gains to BeyondMimic deployment gains; requires a new run and positive --resume_wm_only_iters')
parser.add_argument('--resume_x1_feedback_pd', action='store_true',
                    help='Migrate v3/v4 to user PD table, 0-3 ms feedback, 0-50 N pushes and friction preset; new run + WM warmup required')
parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"], help="autocast dtype for MLP matmuls")
parser.add_argument('--device', default='cuda:0')
parser.add_argument('--threads', type=int, default=8)
parser.add_argument('--no_compile', action='store_true', help='eager execution for quick smoke checks')
parser.add_argument('--compile_threads', type=int, default=4,
                    help='Maximum TorchInductor compilation workers')
parser.add_argument('--motion_pattern', default='*.npz')
parser.add_argument('--max_clips', type=int, default=0, help='0 loads all matching clips')
parser.add_argument('--robot_xml', default=None)
parser.add_argument('--resume_sole_model', action='store_true',
                    help='Explicitly migrate old feet to pinned x1-description sole assets in a new run; requires WM warmup')
parser.add_argument('--motion_z_offset', type=float, default=None,
                    help='Constant reference root height shift in metres; inherited on resume, 0.007 for new sole model')
parser.add_argument('--randomization_config', help='JSON overrides for RandomizationCfg')
parser.add_argument('--no_randomization', action='store_true', help='explicit nominal-physics ablation')
parser.add_argument('--resume_standing_convergence', action='store_true',
                    help='New-run standing task: stationary frame-zero reference, recoverable resets and current-q previous action')
parser.add_argument('--resume_initial_action_weight', type=float, default=None,
                    help='New-run initial weight: legacy action mode uses zero; joint_target mode uses pre-step measured q')
parser.add_argument('--resume_action_rate_weight', type=float, default=None,
                    help='New-run standing reward change: change subsequent action-rate weight, retain initial weight and all controls')
parser.add_argument('--resume_target_delta_cost', action='store_true',
                    help='New-run standing cost: first target minus pre-step measured q; later target deltas, in rad^2')
parser.add_argument('--resume_standing_neck_ankle', action='store_true',
                    help='Standing reward preset: neck reference and ankle target error/large-delta penalties; requires target-delta migration')
parser.add_argument('--resume_contact_dynamics', action='store_true',
                    help='New-run migration: privileged state/contact WM; calibration required before adaptation')
parser.add_argument('--resume_contact_calibration_v31', action='store_true',
                    help='New-run calibration treatment from the stopped X1 V3 iteration-5000 checkpoint')
parser.add_argument('--resume_reference_phase_slip', action='store_true',
                    help='New-run state-only migration: multi-contact sole plus reference-phase slip/anchor rewards')
parser.add_argument('--reference_phase_rewards_from_scratch', action='store_true',
                    help='Fresh state-only run: use packed contact labels for foot-site slip and stance anchors')
parser.add_argument('--resume_backlash_ground_v4', action='store_true',
                    help='New-run migration from the frozen InstantTrack 120k deployment checkpoint to the V4 knee-backlash/ground plant')
parser.add_argument('--backlash_ground_v4_from_scratch', action='store_true',
                    help='Fresh X1 run with the V4 knee-backlash and explicit-ground plant')
parser.add_argument('--contact_dynamics_from_scratch', action='store_true',
                    help='Fresh run only: initialize privileged contact dynamics from zero and gate actor updates')
parser.add_argument('--v3_contact_rewards', action='store_true',
                    help='Fresh contact run: G1/H2 slip deadzone, stance anchor and reference contact phase')
parser.add_argument('--infer_reference_contacts', action='store_true',
                    help='Derive 50 Hz reference foot phases from adaptive FK foot heights')
parser.add_argument('--contact_stage', choices=('calibrate','adapt'), default=None,
                    help='Contact mode only: calibrate freezes actor/critic; adapt requires fresh validation')
parser.add_argument('--contact_policy_warm_start', default=None,
                    help='Resume-only contact calibration: replace an untouched actor with this tracking-policy checkpoint')
parser.add_argument('--action_bounds', default=None,
                    help='Enable the V2 asymmetric tanh action contract from this frozen JSON file')
parser.add_argument('--split_manifest', default=None,
                    help='V2 lineage split manifest; training loads only records assigned to train')
parser.add_argument('--packed_motion', default=None,
                    help='Packed GMT-format motion NPZ; requires family map and alignment artifact')
parser.add_argument('--family_map', default=None)
parser.add_argument('--alignment', default=None)
parser.add_argument('--instanttrack_contact_reward', type=float, default=None,
                    help='InstantTrack contact-match and stance-stillness weight in imagined rollout only')
args = parser.parse_args()
os.environ["XEE_SUPERMIMIC_STANDALONE"] = "1"
os.environ["XEE_SUPERMIMIC_EMBODIMENT"] = args.embodiment
os.environ["XEE_SUPERMIMIC_H2_TRACK_HEAD"] = "1" if args.h2_track_head else "0"
if args.h2_track_head and args.embodiment != "h2":
    parser.error("--h2-track-head is only valid for H2")
if args.embodiment == "h2":
    forbidden = (
        args.robot_xml or args.resume_sole_model or args.resume_deployment_pd
        or args.resume_x1_feedback_pd or args.resume_backlash_ground_v4
    )
    if forbidden:
        parser.error("H2 from-zero path rejects X1 XML and checkpoint migration flags")
    if not all((args.packed_motion, args.family_map, args.alignment, args.action_bounds)):
        parser.error("H2 requires --packed_motion, --family_map, --alignment and --action_bounds")
    if args.split_manifest or args.motion_dir != str(MOTION_DIR):
        parser.error("H2 packed path cannot also select the X1 motion directory or split manifest")
if (args.instanttrack_contact_reward is not None
        and (not math.isfinite(args.instanttrack_contact_reward)
             or args.instanttrack_contact_reward < 0)):
    parser.error('--instanttrack_contact_reward must be finite and nonnegative')
if args.contact_dynamics_from_scratch:
    if args.resume or args.contact_stage not in (None, 'calibrate'):
        parser.error('From-scratch contact dynamics requires a fresh run and starts in calibrate stage')
    if args.no_randomization:
        parser.error('From-scratch contact dynamics must use the configured V2 randomization contract')
if args.v3_contact_rewards:
    if not args.contact_dynamics_from_scratch or not args.infer_reference_contacts:
        parser.error('V3 contact rewards require a fresh contact run with inferred reference contacts')

if args.resume_contact_dynamics:
    if not args.resume or args.contact_stage == 'adapt':
        parser.error('Contact migration requires --resume and starts in calibrate stage')
    conflicts = [k for k,v in vars(args).items() if k.startswith('resume_')
                 and k not in ('resume_contact_dynamics','resume_motion_dir') and v]
    if conflicts or args.no_randomization or args.randomization_config:
        parser.error('Contact migration allows explicit motion replacement but preserves physics/other rewards')
if args.resume_contact_calibration_v31:
    if not args.resume or args.contact_stage == 'adapt':
        parser.error('V3.1 contact calibration requires --resume and starts in calibrate stage')
if args.resume_reference_phase_slip:
    allowed = {'resume_reference_phase_slip', 'resume_wm_only_iters'}
    conflicts = [key for key, value in vars(args).items()
                 if key.startswith('resume_') and key not in allowed and value]
    if (not args.resume or args.resume_wm_only_iters <= 0 or not args.infer_reference_contacts
            or conflicts or args.contact_stage is not None or args.randomization_config
            or args.no_randomization):
        parser.error(
            'Reference-phase slip migration requires a state-only resume, positive WM warmup, '
            'inferred reference contacts and no other migration/override'
        )

if args.reference_phase_rewards_from_scratch:
    if (args.resume or args.contact_dynamics_from_scratch or args.v3_contact_rewards
            or args.infer_reference_contacts or args.contact_stage is not None):
        parser.error(
            'From-scratch reference-phase rewards require a fresh state-only run with '
            'packed contact labels'
        )

if args.resume_backlash_ground_v4:
    allowed = {'resume_backlash_ground_v4', 'resume_wm_only_iters'}
    conflicts = [key for key, value in vars(args).items()
                 if key.startswith('resume_') and key not in allowed and value]
    if (not args.resume or args.resume_wm_only_iters <= 0 or conflicts
            or args.randomization_config or args.no_randomization
            or args.contact_stage is not None or args.infer_reference_contacts):
        parser.error(
            'Backlash/ground V4 migration requires an InstantTrack resume, positive WM/critic '
            'warmup, and no other migration, randomization override, or contact-phase change'
        )

if args.backlash_ground_v4_from_scratch:
    if args.embodiment != 'x1' or args.resume or args.contact_dynamics_from_scratch:
        parser.error('From-scratch backlash/ground V4 requires a fresh state-only X1 run')

if args.contact_stage is not None and not (args.resume or args.contact_dynamics_from_scratch):
    parser.error('--contact_stage requires a contact checkpoint or --contact_dynamics_from_scratch')
if args.contact_policy_warm_start and not args.resume:
    parser.error('--contact_policy_warm_start requires --resume')
if args.resume_standing_neck_ankle and not (args.resume and args.resume_target_delta_cost):
    parser.error('--resume_standing_neck_ankle requires --resume and --resume_target_delta_cost')
if args.resume_target_delta_cost:
    if not args.resume:
        parser.error('--resume_target_delta_cost requires --resume')
    if (args.resume_slip_friction or args.resume_contact_slip or args.resume_slip_linear_tail
            or args.resume_support_reference_slip or args.resume_contact_penalty_scale is not None
            or args.resume_foot_orientation_weight is not None or args.resume_foot_position_weight is not None
            or args.resume_deployment_pd or args.resume_x1_feedback_pd or args.resume_sole_model
            or args.randomization_config or args.no_randomization or args.resume_wm_only_iters):
        parser.error('Target-delta migration preserves physics, randomization and tracking rewards')
if args.resume_action_rate_weight is not None:
    if not args.resume or not math.isfinite(args.resume_action_rate_weight) or args.resume_action_rate_weight >= 0:
        parser.error('--resume_action_rate_weight requires --resume and a finite negative weight')
    if (args.resume_slip_friction or args.resume_contact_slip or args.resume_slip_linear_tail
            or args.resume_support_reference_slip or args.resume_contact_penalty_scale is not None
            or args.resume_foot_orientation_weight is not None or args.resume_foot_position_weight is not None
            or args.resume_deployment_pd or args.resume_x1_feedback_pd or args.resume_sole_model
            or args.randomization_config or args.no_randomization or args.resume_wm_only_iters):
        parser.error('Action-rate migration changes only the existing standing action-rate weight')
if args.resume_initial_action_weight is not None:
    if not args.resume or not math.isfinite(args.resume_initial_action_weight) or args.resume_initial_action_weight >= 0:
        parser.error('--resume_initial_action_weight requires --resume and a finite negative weight')
    if (args.resume_slip_friction or args.resume_contact_slip or args.resume_slip_linear_tail
            or args.resume_support_reference_slip or args.resume_contact_penalty_scale is not None
            or args.resume_foot_orientation_weight is not None or args.resume_foot_position_weight is not None
            or args.resume_deployment_pd or args.resume_x1_feedback_pd or args.resume_sole_model
            or args.randomization_config or args.no_randomization or args.resume_wm_only_iters):
        parser.error('Initial action weighting preserves physics, randomization and other reward terms')
if args.resume_standing_convergence:
    if not args.resume:
        parser.error('--resume_standing_convergence requires --resume and a new run directory')
    if (args.resume_slip_friction or args.resume_contact_slip or args.resume_slip_linear_tail
            or args.resume_support_reference_slip or args.resume_contact_penalty_scale is not None
            or args.resume_foot_orientation_weight is not None or args.resume_foot_position_weight is not None
            or args.resume_deployment_pd or args.resume_x1_feedback_pd or args.resume_sole_model
            or args.randomization_config or args.no_randomization or args.resume_wm_only_iters):
        parser.error('Standing convergence preserves physics/rewards/randomization and uses no WM-only warmup')
foot_tracking_overrides = {name: getattr(args, 'resume_' + name)
                          for name in ('foot_orientation_weight', 'foot_position_weight')
                          if getattr(args, 'resume_' + name) is not None}
if foot_tracking_overrides:
    if not args.resume or any(not math.isfinite(v) or v <= 0 for v in foot_tracking_overrides.values()):
        parser.error('Foot tracking weighting requires --resume and finite positive weights')
    if any((args.resume_support_reference_slip, args.resume_slip_linear_tail, args.resume_contact_slip,
            args.resume_slip_friction, args.resume_motion_dir, args.resume_sole_model,
            args.resume_deployment_pd, args.resume_x1_feedback_pd, args.randomization_config,
            args.no_randomization, args.resume_wm_only_iters)) or args.resume_contact_penalty_scale is not None:
        parser.error('Foot tracking weighting cannot combine other migrations or WM warmup')
if args.resume_contact_penalty_scale is not None:
    if not args.resume or not math.isfinite(args.resume_contact_penalty_scale) or args.resume_contact_penalty_scale <= 0:
        parser.error('Contact penalty scaling requires --resume and a finite positive scale')
    if any((args.resume_support_reference_slip, args.resume_slip_linear_tail, args.resume_contact_slip,
            args.resume_slip_friction, args.resume_motion_dir, args.resume_sole_model,
            args.resume_deployment_pd, args.resume_x1_feedback_pd, args.randomization_config,
            args.no_randomization, args.resume_wm_only_iters)):
        parser.error('Contact penalty scaling cannot combine other migrations or WM warmup')
if args.resume_support_reference_slip:
    if not args.resume:
        parser.error('--resume_support_reference_slip requires --resume')
    if (args.resume_slip_linear_tail or args.resume_contact_slip
            or args.resume_slip_friction or args.resume_motion_dir or args.resume_sole_model
            or args.resume_deployment_pd or args.resume_x1_feedback_pd or args.randomization_config
            or args.no_randomization or args.resume_wm_only_iters):
        parser.error('Support-only migration cannot add other migrations or WM warmup')
if args.resume_slip_linear_tail:
    if not args.resume:
        parser.error('--resume_slip_linear_tail requires --resume')
    if (args.resume_contact_slip or args.resume_slip_friction or args.resume_motion_dir
            or args.resume_sole_model or args.resume_deployment_pd or args.resume_x1_feedback_pd
            or args.randomization_config or args.no_randomization):
        parser.error('--resume_slip_linear_tail cannot be combined with motion/physics migrations')
if args.resume_contact_slip and args.resume_slip_friction:
    parser.error('Select only one slip migration')
if args.resume_slip_friction or args.resume_contact_slip:
    if not args.resume or args.resume_wm_only_iters <= 0:
        parser.error('Slip migration requires --resume and positive --resume_wm_only_iters')
    if (args.resume_sole_model or args.resume_deployment_pd or args.resume_x1_feedback_pd
            or args.randomization_config or args.no_randomization):
        parser.error('Slip migration cannot be combined with other physics migrations/overrides')
if args.resume_sole_model and (not args.resume or args.resume_wm_only_iters <= 0 or args.resume_deployment_pd):
    parser.error('--resume_sole_model requires --resume, positive --resume_wm_only_iters and no --resume_deployment_pd')
if args.motion_z_offset is not None and not math.isfinite(args.motion_z_offset):
    parser.error('--motion_z_offset must be finite')
if args.resume_motion_dir and not args.resume:
    parser.error('--resume_motion_dir requires --resume')
if args.resume_deployment_pd and (not args.resume or args.resume_wm_only_iters <= 0):
    parser.error('--resume_deployment_pd requires --resume and positive --resume_wm_only_iters')
if args.resume_x1_feedback_pd:
    if not args.resume or args.resume_wm_only_iters <= 0:
        parser.error('--resume_x1_feedback_pd requires --resume and positive --resume_wm_only_iters')
    if args.resume_deployment_pd or args.randomization_config or args.no_randomization:
        parser.error('--resume_x1_feedback_pd defines its own gains/randomization; conflicting override')
if args.max_clips < 0:
    parser.error('--max_clips must be nonnegative')
if args.deterministic_env_fraction is not None and (
        not math.isfinite(args.deterministic_env_fraction) or not 0 <= args.deterministic_env_fraction <= 1):
    parser.error('--deterministic_env_fraction must be finite and within [0, 1]')
if args.resume_wm_only_iters < 0 or (args.resume_wm_only_iters and not args.resume):
    parser.error('--resume_wm_only_iters must be nonnegative and requires --resume')
if not math.isfinite(args.action_noise) or args.action_noise < 0:
    parser.error('--action_noise must be finite and nonnegative')
if args.robot_xml and args.embodiment == "x1":
    os.environ['BFM_X1_XML'] = os.path.abspath(args.robot_xml)
if args.runtime_x1:
    if args.embodiment != 'x1' or args.resume_backlash_ground_v4 or args.backlash_ground_v4_from_scratch:
        parser.error('--runtime_x1 requires X1 and cannot use the V4 plant')
    os.environ['XEE_SUPERMIMIC_RUNTIME_X1'] = '1'
if args.resume_backlash_ground_v4 or args.backlash_ground_v4_from_scratch:
    os.environ['BFM_X1_BACKLASH_GROUND_V3'] = '1'
for key in ('num_envs', 'buffer_steps', 'utd', 'horizon', 'hist', 'goal_frames', 'wm_window', 'wm_batches',
            'wm_batch', 'pi_batch', 'critic_epochs', 'critic_minibatches', 'warmup_steps', 'ckpt_every', 'log_every'):
    if getattr(args, key) <= 0:
        parser.error(f'--{key} must be positive')
if args.buffer_steps < args.wm_window or args.horizon * args.pi_batch < args.critic_minibatches:
    parser.error('buffer/window or critic batch dimensions are incompatible')
if args.compile_threads <= 0:
    parser.error('--compile_threads must be positive')

import torch
import torch.nn as nn
import numpy as np

# Select the checkpoint's controls before env/MDP construct any gain-dependent tensors.
# An ordinary resume/evaluation always retains its trained physics.
if args.resume:
    ck = torch.load(args.resume, map_location='cpu', weights_only=False)
    if bool(args.runtime_x1) != bool(ck.get('args', {}).get('runtime_x1', False)):
        raise ValueError('Resume must preserve the Runtime X1 plant')
    if args.embodiment == "h2" and bool(args.h2_track_head) != bool(
        ck.get("args", {}).get("h2_track_head", False)
    ):
        raise ValueError("Resume must preserve the H2 head-tracking contract")

    if bool(args.runtime_serial) != bool(ck.get('args', {}).get('runtime_serial', False)):
        raise ValueError('Cannot resume across serial/parallel plants')
    args.runtime_randomization_v2 = ck.get('args', {}).get('runtime_randomization_v2', False) or args.runtime_randomization_v2
    saved_task_migration = ck.get('task_migration') or {}
    if (args.embodiment == "x1"
            and (saved_task_migration.get('kind') == 'x1-supermimic-instanttrack-backlash-ground-v4-v1'
                 or saved_task_migration.get('backlash_ground_v4'))):
        os.environ['BFM_X1_BACKLASH_GROUND_V3'] = '1'

    if (args.infer_reference_contacts != ck.get('args', {}).get('infer_reference_contacts', False)
            and not args.resume_reference_phase_slip):
        raise ValueError('Resume must preserve the reference-contact inference contract')
    if args.embodiment == "x1" and args.resume_sole_model and not args.robot_xml:
        os.environ.pop('BFM_X1_XML', None)
    checkpoint_xml = ck.get('args', {}).get('robot_xml')
    if (args.embodiment == "x1" and not args.robot_xml and not args.resume_sole_model and checkpoint_xml
            and os.path.isfile(checkpoint_xml)):
        os.environ['BFM_X1_XML'] = checkpoint_xml
if args.runtime_randomization_v2:
    if not args.runtime_x1:
        raise ValueError('Runtime randomization v2 requires Runtime X1')
    os.environ['XEE_SUPERMIMIC_RUNTIME_DR_V2'] = '1'
if args.runtime_serial:
    if not (args.runtime_x1 and args.runtime_randomization_v2):
        raise ValueError('Serial plant requires Runtime DR v2')
    os.environ['XEE_SUPERMIMIC_RUNTIME_SERIAL'] = '1'
if args.resume:
    for key in ('runtime_assets', 'lafan_disco_curriculum'):
        if getattr(args, key) != ck.get('args', {}).get(key, False if key == 'lafan_disco_curriculum' else None):
            raise ValueError(f'Resume must preserve {key}')

if args.lafan_disco_curriculum and not (args.runtime_serial and args.runtime_assets):
    raise ValueError('Compact Disco curriculum requires frozen serial Runtime assets')

os.environ['XEE_SUPERMIMIC_COMPACT_DISCO'] = '1' if args.lafan_disco_curriculum else '0'
if args.runtime_assets:
    os.environ['XEE_SUPERMIMIC_RUNTIME_ASSETS'] = str(Path(args.runtime_assets).resolve())

# Robot import loads the XML, so checkpoint asset selection must precede it.
from src.tasks.supermimic.robot_contract import (
    DEPLOYMENT_PD_PROFILE, EMBODIMENT, USER_PD_PROFILE, LEGACY_PD_PROFILE, SOLE_XML,
    validate_deployment_pd_migration, validate_multicontact_migration,
    validate_user_pd_migration, validate_sole_migration,
)
if EMBODIMENT != args.embodiment:
    raise RuntimeError(
        f"Robot contract was imported too early: {EMBODIMENT} != {args.embodiment}"
    )
if args.resume and args.embodiment == "x1":
    os.environ['BFM_X1_PD_PROFILE'] = (USER_PD_PROFILE if args.resume_x1_feedback_pd
                                     else DEPLOYMENT_PD_PROFILE if args.resume_deployment_pd
                                     else ck.get('robot', {}).get('profile', 'unknown'))

from src.tasks.supermimic.standing import normalize_reset_config, validate_standing_motion
from src.algorithms.supermimic.buffer import ReplayBuffer
from src.tasks.supermimic.env import TrackingSim
from src.tasks.supermimic.kinematics import Kinematics
from src.tasks.supermimic.mdp import (
    ACTION_LIMIT, CRITIC_EXTRA, INV_DIM, MDP, OBS_DIM, RewardCfg, invariant_features,
    normalize_xi, reference_stance_anchor_drift, unflatten_state,
)
from src.tasks.supermimic.action_contract import AsymmetricTargetContract
from src.tasks.supermimic.motion import MotionLib, GOAL_FRAME_DIM
from src.algorithms.supermimic import networks
from src.algorithms.supermimic.networks import Critic, Policy, WorldModel, velocity_state_loss
from src.tasks.supermimic.contacts import (ContactConfig, ContactPredictor, CONTACT_FEATURE_DIM, contact_features,
    predict_contacts, joint_rollout, contact_loss, migrate_privilege, stance_anchor_drift)
from src.tasks.supermimic.robot_contract import (JOINT_NAMES, MJCF_PATH, NUM_J,
                                                 default_joint_pos_list, robot_signature)
from src.tasks.supermimic.randomization import RandomizationCfg, advance_context, sample_feedback_delay, user_training_randomization

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args.seed)
random.seed(args.seed)
np.random.seed(args.seed)
torch.set_num_threads(args.threads)
networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
dev = args.device
if not torch.cuda.is_available() or not dev.startswith('cuda'):
    raise RuntimeError('BFM training requires a CUDA GPU')
args.robot_xml = str(MJCF_PATH)
signature = robot_signature()


def file_sha256(path):
    if path is None:
        return None
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)

    return digest.hexdigest()


artifact_sha256 = {
    key: file_sha256(getattr(args, key))
    for key in ('packed_motion', 'family_map', 'alignment', 'action_bounds')
    if getattr(args, key) is not None
}
if args.motion_z_offset is None:
    args.motion_z_offset = (ck['args'].get('motion_z_offset', 0.) if args.resume and not args.resume_sole_model
                            else .007 if MJCF_PATH == SOLE_XML.resolve() else 0.)
if args.resume and not (args.resume_sole_model or args.resume_motion_dir):
    if args.motion_z_offset != ck.get('args', {}).get('motion_z_offset', 0.):
        raise ValueError('Changing reference height requires explicit model/data migration in a new run')
dr_values = user_training_randomization().to_dict() if signature['profile'] == USER_PD_PROFILE else {}
if args.randomization_config:
    dr_values.update(json.load(open(args.randomization_config)))
if args.no_randomization:
    dr_values['enabled'] = False
if args.runtime_randomization_v2:
    dr_values['runtime_dr_revision'] = 2
dr_cfg = RandomizationCfg(**dr_values)
if args.resume_runtime_randomization and not (args.runtime_x1 and args.resume):
    raise ValueError('--resume_runtime_randomization requires Runtime X1 and a checkpoint')

if args.resume_x1_head_reward and not (args.runtime_x1 and args.resume):
    raise ValueError('--resume_x1_head_reward requires Runtime X1 and a checkpoint')

if os.path.exists(os.path.join(args.log_dir, 'last.pt')) and not args.resume:
    raise ValueError('Run directory already has a checkpoint: use --resume or a new --log_dir')
os.makedirs(args.log_dir, exist_ok=True)

kin = Kinematics(dev)
motion_migration = None
pd_migration = None
task_migration = ck.get('task_migration') if args.resume else None
reset_config = normalize_reset_config(ck.get('reset_config')) if args.resume else None
if args.resume_standing_convergence:
    if reset_config is not None:
        raise ValueError('Standing convergence already configured; omit migration flag on ordinary resume')
    reset_config = normalize_reset_config({'mode': 'standing_convergence_v1'})
    task_migration = dict(source_checkpoint=os.path.abspath(args.resume), source_iteration=ck['iteration'],
                          kind='standing_convergence_v1', source_reset_config=ck.get('reset_config'),
                          target_reset_config=reset_config, wm_only_iters=0)
reward_cfg = RewardCfg.from_dict(ck.get('reward_config', {})) if args.resume else RewardCfg()
if args.runtime_serial and not args.resume:
    reward_cfg = replace(reward_cfg, w_head_orientation=-.5)
if args.resume_x1_head_reward:
    if reward_cfg.w_head_orientation:
        raise ValueError('Head reward already enabled; use ordinary resume')

    reward_cfg = replace(reward_cfg, w_head_orientation=-.5)
    task_migration = dict(task_migration or {})
    task_migration['x1_head_reward'] = {
        'source_checkpoint': os.path.abspath(args.resume), 'source_iteration': ck['iteration'],
        'body': 'neck_yaw_link', 'weight': -.5, 'orientation_std_rad': reward_cfg.body_ori_std,
        'alignment': 'same pelvis yaw alignment as existing body tracking',
    }

if args.action_bounds and not args.resume:
    reward_cfg = replace(reward_cfg, control_cost_space='joint_target', w_action_rate=-.05,
                         w_initial_action=-.05, w_target_error=-.02)
if args.resume:
    saved_embodiment = ck.get('args', {}).get('embodiment', 'x1')
    if saved_embodiment != args.embodiment:
        raise ValueError(f'Resume embodiment mismatch: {saved_embodiment} != {args.embodiment}')
    saved_instanttrack_weight = reward_cfg.w_instanttrack_contact
    if (args.instanttrack_contact_reward is not None
            and not math.isclose(args.instanttrack_contact_reward, saved_instanttrack_weight)):
        raise ValueError('Resume must preserve the saved InstantTrack contact reward weight')
    args.instanttrack_contact_reward = saved_instanttrack_weight
else:
    args.instanttrack_contact_reward = args.instanttrack_contact_reward or 0.
    reward_cfg = replace(
        reward_cfg,
        w_instanttrack_contact=args.instanttrack_contact_reward,
        instanttrack_contact_height=(.03952 if args.embodiment == "h2" else .038),
    )
contact_cfg = ContactConfig(**ck['contact_config']) if args.resume and ck.get('contact_config') else None
V31_VERSION = 'x1-contact-calibration-v31'
V31_CONTACT_SAMPLING = {'reset': .15, 'transition': .30, 'fast': .20, 'uniform': .35}
V31_LOSS = {
    'stratified_contact_loss': True,
    'targeted_category_weight': .5,
    'velocity_state_weight': .1,
    'velocity_state_scales': {'root_linear_m_s': .1, 'root_angular_rad_s': .2,
                              'joint_rad_s': .5},
}
saved_contact_calibration = ck.get('contact_calibration') if args.resume else None
if saved_contact_calibration and saved_contact_calibration.get('version') != V31_VERSION:
    raise ValueError('Unknown saved contact calibration treatment')
if saved_contact_calibration and (
        saved_contact_calibration.get('replay_sampling') != V31_CONTACT_SAMPLING
        or saved_contact_calibration.get('loss') != V31_LOSS):
    raise ValueError('Saved V3.1 calibration contract differs from this trainer')

if args.resume_contact_calibration_v31 and saved_contact_calibration:
    raise ValueError('V3.1 calibration already enabled; omit the migration flag on ordinary resume')
v31_enabled = bool(args.resume_contact_calibration_v31 or saved_contact_calibration)
contact_calibration = saved_contact_calibration
if args.reference_phase_rewards_from_scratch:
    reward_cfg = replace(
        reward_cfg,
        foot_slip_mode='reference_phase',
        w_foot_slip=-.8,
        w_foot_spin=0.,
        foot_slip_linear_tail=0.,
        foot_slip_deadzone=.02,
        foot_slip_speed_scale=.20,
        foot_slip_normalize_by_contact_count=True,
        w_stance_anchor_drift=-.5,
        stance_anchor_mode='reference_phase',
        stance_anchor_deadzone=.02,
        stance_anchor_distance_scale=.05,
        stance_anchor_max_normalized_drift=3.,
        w_reference_contact_phase=0.,
    )
    task_migration = {
        'kind': f'{args.embodiment}-supermimic-reference-phase-from-scratch-v1',
        'source_checkpoint': None,
        'source_iteration': None,
        'target_reward': asdict(reward_cfg),
        'world_model': 'state-only; no contact observations or contact predictor',
        'reference_contact_use': 'packed labels gate foot-site slip and touchdown anchors',
    }

if args.runtime_x1 and not args.resume:
    if task_migration is None:
        raise ValueError('Runtime X1 requires --reference_phase_rewards_from_scratch')

    task_migration['kind'] = 'x1-supermimic-runtime-description-tn-from-scratch-v1'
    task_migration['world_model'] = 'load state plus 30 gap positions/velocities; actor encoder feedback only'
    if args.runtime_serial:
        task_migration['kind'] = 'x1-supermimic-runtime-serial-from-scratch-v1'
        task_migration['approximation'] = 'independent motor per logical joint; no parallel Jacobian/inertia/workspace'
        task_migration['randomization_source'] = 'runtime_dr_revision=2; same ranges and curriculum'

if args.backlash_ground_v4_from_scratch:
    if task_migration is None:
        task_migration = {
            'kind': 'x1-supermimic-backlash-ground-v4-from-scratch-v1',
            'source_checkpoint': None,
            'source_iteration': None,
        }
    else:
        task_migration['kind'] = (
            'x1-supermimic-reference-phase-backlash-ground-v4-from-scratch-v1'
        )

    task_migration['backlash_ground_v4'] = {
        'knee_backlash_total_width_degrees': [5., 11.],
        'ground_compliance_scale': [.1, 1.],
        'ground_solref_time_constant': '.02/sqrt(scale)',
        'explicit_ground_pairs': '11 toe/sole primitives per foot',
        'pair_friction': 'contact friction U[.4,1.2]',
    }

if args.contact_dynamics_from_scratch:
    contact_cfg = ContactConfig()
    args.contact_stage = 'calibrate'
    reward_cfg = replace(reward_cfg, foot_slip_mode='actual_contact', foot_slip_linear_tail=0.,
                         w_foot_slip=-.5, w_foot_spin=-.1)
    task_migration = {
        'kind': 'privileged-contact-v1-from-scratch',
        'source_checkpoint': None,
        'source_iteration': None,
        'changed': 'contact-aware world model, contact predictor and actual-contact foot cost',
        'target_reward': asdict(reward_cfg),
    }
    if args.v3_contact_rewards:
        reward_cfg = replace(
            reward_cfg,
            w_foot_slip=-.8,
            w_foot_spin=0.,
            foot_slip_deadzone=.02,
            foot_slip_speed_scale=.20,
            foot_slip_normalize_by_contact_count=True,
            w_stance_anchor_drift=-.5,
            stance_anchor_deadzone=.02,
            stance_anchor_distance_scale=.05,
            stance_anchor_max_normalized_drift=3.,
            w_reference_contact_phase=.75,
        )
        task_migration = {
            'kind': 'x1-supermimic-v3-multicontact-from-scratch',
            'source_checkpoint': None,
            'source_iteration': None,
            'changed': (
                'multi-primitive rigid foot contact, G1/H2 v2.2 slip deadzone and stance anchor, '
                'adaptive reference contact phase'
            ),
            'target_reward': asdict(reward_cfg),
        }

if args.resume_contact_dynamics:
    if contact_cfg is not None:raise ValueError('Contact dynamics already enabled; omit migration flag')
    contact_cfg = ContactConfig()
    task_migration = dict(kind=contact_cfg.version, source_checkpoint=os.path.abspath(args.resume),
        source_iteration=ck['iteration'],source_reward=asdict(reward_cfg),
        changed='privileged state/contact dynamics, critic context and actual-contact foot cost')
    reward_cfg = replace(reward_cfg,foot_slip_mode='actual_contact',foot_slip_linear_tail=0.,
                         w_foot_slip=reward_cfg.w_foot_slip or -1.,w_foot_spin=reward_cfg.w_foot_spin or -.25)
    task_migration['target_reward'] = asdict(reward_cfg)
if args.resume_contact_calibration_v31:
    if contact_cfg is None:
        raise ValueError('V3.1 calibration requires a contact-enabled V3 checkpoint')
    if ck.get('iteration') != 5000 or ck.get('contact_stage') != 'calibrate':
        raise ValueError('V3.1 calibration source must be the stopped V3 calibrate checkpoint at iteration 5000')
    if ck.get('contact_policy_updates', 0) != 0:
        raise ValueError('V3.1 calibration requires the untouched V2 warm-start actor')

    contact_calibration = {
        'version': V31_VERSION,
        'source_checkpoint': os.path.abspath(args.resume),
        'source_iteration': int(ck['iteration']),
        'target_iteration': 8000,
        'replay_sampling': V31_CONTACT_SAMPLING,
        'loss': V31_LOSS,
        'gate': {'thresholds': asdict(contact_cfg), 'changed': False},
        'preserved': (
            'motion data, robot/sole model, randomization, reward, actor, critic, world model, '
            'contact predictor architecture and optimizer states'
        ),
    }
    task_migration = {
        'kind': V31_VERSION,
        'source_checkpoint': os.path.abspath(args.resume),
        'source_iteration': int(ck['iteration']),
        'source_task_migration': ck.get('task_migration'),
        'changed': 'contact replay/loss stratification and physical-scale velocity state auxiliary',
        'target_reward': asdict(reward_cfg),
        'contact_calibration': contact_calibration,
    }

if args.resume_reference_phase_slip:
    if contact_cfg is not None or ck.get('contact_head') is not None:
        raise ValueError('Reference-phase slip migration requires a state-only checkpoint')
    if ck.get('iteration') != 120000:
        raise ValueError('Reference-phase slip migration source must be the frozen V2 iteration-120000 checkpoint')
    if ck.get('args', {}).get('infer_reference_contacts', False):
        raise ValueError('Reference-phase slip migration source already has a contact-phase contract')
    if reward_cfg.foot_slip_mode != 'reference' or reward_cfg.w_foot_slip != 0:
        raise ValueError('Reference-phase slip migration requires the original V2 tracking reward')

    source_reward = asdict(reward_cfg)
    reward_cfg = replace(
        reward_cfg,
        foot_slip_mode='reference_phase',
        w_foot_slip=-.8,
        w_foot_spin=0.,
        foot_slip_linear_tail=0.,
        foot_slip_deadzone=.02,
        foot_slip_speed_scale=.20,
        foot_slip_normalize_by_contact_count=True,
        w_stance_anchor_drift=-.5,
        stance_anchor_mode='reference_phase',
        stance_anchor_deadzone=.02,
        stance_anchor_distance_scale=.05,
        stance_anchor_max_normalized_drift=3.,
        w_reference_contact_phase=0.,
    )
    task_migration = {
        'kind': 'x1-supermimic-reference-phase-slip-v1',
        'source_checkpoint': os.path.abspath(args.resume),
        'source_iteration': int(ck['iteration']),
        'source_reward': source_reward,
        'target_reward': asdict(reward_cfg),
        'world_model': 'state-only; no contact features or contact predictor',
        'reference_contact_use': 'fixed phase gates foot-site slip and touchdown anchor only',
        'wm_only_iters': args.resume_wm_only_iters,
    }

if args.resume_backlash_ground_v4:
    if int(ck.get('iteration', -1)) != 120000:
        raise ValueError('Backlash/ground V4 source must be the frozen InstantTrack iteration-120000 checkpoint')
    if not math.isclose(reward_cfg.w_instanttrack_contact, .25):
        raise ValueError('Backlash/ground V4 source must preserve the InstantTrack reward weight 0.25')
    if ck.get('contact_config') or ck.get('contact_head'):
        raise ValueError('Backlash/ground V4 source must remain state-only')
    full_state_keys = {'critic', 'opt_wm', 'opt_pi', 'opt_v'}
    if full_state_keys.intersection(ck):
        raise ValueError('This migration is only for the frozen deployment checkpoint without optimizer state')

    task_migration = {
        'kind': 'x1-supermimic-instanttrack-backlash-ground-v4-v1',
        'source_checkpoint': os.path.abspath(args.resume),
        'source_iteration': int(ck['iteration']),
        'restored': 'actor, world model, sampler state, iteration and counters',
        'reinitialized': 'critic and all optimizer states; absent from the frozen deployment checkpoint',
        'preserved': 'InstantTrack reward, observations, actions, motions, sampling and existing randomization',
        'added_plant_randomization': {
            'knee_backlash_total_width_degrees': [5., 11.],
            'ground_compliance_scale': [.1, 1.],
            'ground_solref_time_constant': '.02/sqrt(scale)',
            'explicit_ground_pairs': '11 toe/sole primitives per foot',
            'pair_friction': 'existing contact friction U[.4,1.2]',
        },
        'wm_critic_only_iters': args.resume_wm_only_iters,
    }

if contact_cfg is None and args.contact_stage is not None:
    raise ValueError('Contact stage requires a contact-enabled checkpoint')
if contact_cfg is not None:
    allowed = {'resume_contact_dynamics', 'resume_contact_calibration_v31'}
    if args.resume_contact_dynamics:allowed.add('resume_motion_dir')
    other = [k for k,v in vars(args).items() if k.startswith('resume_') and k not in allowed and v]
    if other or args.randomization_config or args.no_randomization:
        raise ValueError('Contact dynamics cannot combine other migrations or physics overrides')
    args.contact_stage = args.contact_stage or (ck.get('contact_stage') if not args.resume_contact_dynamics else 'calibrate')
    if args.contact_stage not in ('calibrate','adapt'):raise ValueError('Missing contact checkpoint stage')
    if args.num_envs < 8 or args.buffer_steps < 32:raise ValueError('Contact validation requires at least8worlds and32buffersteps')
    if args.horizon > 32:raise ValueError('Contact adaptation horizons above32require extended validation')
    if reward_cfg.foot_slip_mode != 'actual_contact':raise ValueError('Contact checkpoint reward mismatch')
elif reward_cfg.foot_slip_mode == 'actual_contact':
    raise ValueError('Actual-contact training requires its contact dynamics checkpoint')
contact_run_change = bool(args.resume and contact_cfg and
                          (args.resume_contact_dynamics or args.resume_contact_calibration_v31
                           or args.contact_stage != ck.get('contact_stage')))
if args.resume:
    if args.resume_runtime_randomization:
        source_signature = dict(ck['robot'])
        source_implementation = dict(source_signature['runtime_implementation'])
        if source_implementation['runtime_x1_physics.py'] != '1cbf7fb9c39ef2ffd54e93ca7fee87e004d6cd7df0103cc8daced7ae4dd948a0':
            raise ValueError('Runtime DR repair requires the audited pre-repair implementation')

        source_implementation['runtime_x1_physics.py'] = signature['runtime_implementation']['runtime_x1_physics.py']
        source_signature['runtime_implementation'] = source_implementation
        if source_signature != signature:
            raise ValueError('Runtime DR repair cannot change other robot/control properties')

    elif args.resume_backlash_ground_v4:
        if ck.get('robot') != signature:
            raise ValueError('InstantTrack source controls or base XML do not match the V4 plant migration')
    elif args.resume_reference_phase_slip:
        validate_multicontact_migration(ck['robot'], ck['args']['robot_xml'])
    elif args.resume_sole_model:
        validate_sole_migration(ck['robot'], ck['args']['robot_xml'])
        if args.resume_x1_feedback_pd and ck['robot']['profile'] not in (LEGACY_PD_PROFILE, DEPLOYMENT_PD_PROFILE):
            raise ValueError('Existing v5 gains/feedback should be preserved: omit --resume_x1_feedback_pd')
    elif args.resume_x1_feedback_pd:
        validate_user_pd_migration(ck.get('robot'))
    elif args.resume_deployment_pd:
        validate_deployment_pd_migration(ck.get('robot'))
    elif ck.get('robot') != signature:
        raise ValueError('Checkpoint X1 physical/control configuration does not match')
    if args.randomization_config or args.no_randomization:
        if RandomizationCfg(**ck['randomization']).to_dict() != dr_cfg.to_dict():
            raise ValueError('Resume randomization settings differ from the checkpoint')
    else:
        dr_cfg = RandomizationCfg(**ck['randomization'])
    if args.resume_runtime_randomization:
        if dr_cfg.runtime_dr_revision:
            raise ValueError('Runtime randomization already repaired; use ordinary resume')

        dr_cfg = replace(dr_cfg, runtime_dr_revision=1)
        task_migration = dict(task_migration or {})
        task_migration['runtime_randomization_repair'] = {
            'source_checkpoint': os.path.abspath(args.resume),
            'source_iteration': ck['iteration'],
            'revision': 1,
            'source_robot_signature': ck['robot'],
            'knee_total_width_deg': [5., 11.],
            'ground_compliance_scale': [.1, 1.],
            'contact_friction_scope': 'all geoms including ground',
            'parallel_friction': 'independent per-axis draws; symmetric congruence scaling',
        }

    if args.resume_x1_feedback_pd:
        dr_cfg = user_training_randomization(dr_cfg)
    if args.resume_slip_friction:
        if reward_cfg.w_foot_slip or dr_cfg.joint_frictionloss_zero_range[1] > 0:
            raise ValueError('Slip/friction already configured: omit --resume_slip_friction for ordinary resume')
        task_migration = dict(source_checkpoint=os.path.abspath(args.resume), source_iteration=ck['iteration'],
                              source_randomization=dr_cfg.to_dict(), source_reward=asdict(reward_cfg),
                              wm_only_iters=args.resume_wm_only_iters)
        dr_cfg = replace(dr_cfg, joint_frictionloss_zero_range=(0., .15))
        reward_cfg = replace(reward_cfg, w_foot_slip=-2.)
        task_migration.update(target_randomization=dr_cfg.to_dict(), target_reward=asdict(reward_cfg))
    if args.resume_contact_slip:
        if reward_cfg.foot_slip_mode == 'contact':
            raise ValueError('Contact slip already configured: omit migration flag for ordinary resume')
        task_migration = dict(source_checkpoint=os.path.abspath(args.resume), source_iteration=ck['iteration'],
                              source_randomization=dr_cfg.to_dict(), source_reward=asdict(reward_cfg),
                              wm_only_iters=args.resume_wm_only_iters, kind='contact_slip_v2')
        dr_cfg = replace(dr_cfg, joint_frictionloss_zero_range=(0., .15))
        reward_cfg = replace(reward_cfg, foot_slip_mode='contact', w_foot_slip=-.5, w_foot_spin=-.25)
        task_migration.update(target_randomization=dr_cfg.to_dict(), target_reward=asdict(reward_cfg))
    if args.resume_slip_linear_tail:
        if reward_cfg.foot_slip_mode != 'contact' or reward_cfg.w_foot_slip == 0:
            raise ValueError('Linear slip tail migration requires an existing active contact penalty')
        if reward_cfg.foot_slip_linear_tail:
            raise ValueError('Linear slip tail already configured: omit migration flag for ordinary resume')
        task_migration = dict(source_checkpoint=os.path.abspath(args.resume), source_iteration=ck['iteration'],
                              source_randomization=dr_cfg.to_dict(), source_reward=asdict(reward_cfg),
                              wm_only_iters=args.resume_wm_only_iters, kind='contact_slip_linear_tail_v1')
        reward_cfg = replace(reward_cfg, foot_slip_linear_tail=1.)
        task_migration.update(target_randomization=dr_cfg.to_dict(), target_reward=asdict(reward_cfg))
    if args.resume_support_reference_slip:
        if (reward_cfg.foot_slip_mode != 'contact' or reward_cfg.foot_slip_linear_tail
                or reward_cfg.w_foot_slip >= 0):
            raise ValueError('Use the original contact checkpoint for support-only migration; omit flag on ordinary resume')
        task_migration = dict(source_checkpoint=os.path.abspath(args.resume), source_iteration=ck['iteration'],
                              source_randomization=dr_cfg.to_dict(), source_reward=asdict(reward_cfg),
                              wm_only_iters=0, kind='support_reference_slip_v1')
        reward_cfg = replace(reward_cfg, foot_slip_mode='support_reference', w_foot_slip=2 * reward_cfg.w_foot_slip)
        task_migration.update(target_randomization=dr_cfg.to_dict(), target_reward=asdict(reward_cfg))
    if args.resume_contact_penalty_scale is not None:
        if reward_cfg.foot_slip_mode != 'contact' or reward_cfg.foot_slip_linear_tail or reward_cfg.w_foot_slip >= 0 or reward_cfg.w_foot_spin >= 0:
            raise ValueError('Scaling requires a contact checkpoint with active tangential/spin penalties and no linear tail')
        task_migration = dict(source_checkpoint=os.path.abspath(args.resume), source_iteration=ck['iteration'],
            source_reward=asdict(reward_cfg), kind='contact_penalty_scale_v1',
            scale=args.resume_contact_penalty_scale, wm_only_iters=0)
        reward_cfg = replace(reward_cfg,
            w_foot_slip=reward_cfg.w_foot_slip * args.resume_contact_penalty_scale,
            w_foot_spin=reward_cfg.w_foot_spin * args.resume_contact_penalty_scale)
        task_migration.update(target_reward=asdict(reward_cfg))
    if foot_tracking_overrides:
        task_migration = dict(source_checkpoint=os.path.abspath(args.resume), source_iteration=ck['iteration'],
            source_reward=asdict(reward_cfg), kind='foot_tracking_weights_v1', wm_only_iters=0)
        reward_cfg = replace(reward_cfg, **foot_tracking_overrides)
        task_migration.update(target_reward=asdict(reward_cfg))
    if args.resume_initial_action_weight is not None:
        if reset_config is None:
            raise ValueError('Initial action weighting requires a standing checkpoint or --resume_standing_convergence')
        if args.resume_initial_action_weight >= reward_cfg.w_action_rate:
            raise ValueError('Initial weight must be more negative than the ordinary action-rate weight')
        if args.resume_initial_action_weight == reward_cfg.w_initial_action:
            raise ValueError('Initial weight already configured; omit migration flag on ordinary resume')
        task_migration = dict(source_checkpoint=os.path.abspath(args.resume), source_iteration=ck['iteration'],
            kind='standing_initial_zero_action_v1', source_reward=asdict(reward_cfg),
            initial_action_reference='zero', wm_only_iters=0)
        reward_cfg = replace(reward_cfg, w_initial_action=args.resume_initial_action_weight)
        task_migration['target_reward'] = asdict(reward_cfg)
    if args.resume_action_rate_weight is not None:
        if reset_config is None or reward_cfg.w_initial_action is None:
            raise ValueError('Action-rate migration requires a standing zero-initial-action checkpoint')
        if args.resume_action_rate_weight == reward_cfg.w_action_rate:
            raise ValueError('Action-rate weight already configured; omit flag on ordinary resume')
        task_migration = dict(source_checkpoint=os.path.abspath(args.resume), source_iteration=ck['iteration'],
            kind='standing_action_rate_weight_v1',
            source_reward=asdict(RewardCfg.from_dict(ck.get('reward_config', {}))), wm_only_iters=0)
        reward_cfg = replace(reward_cfg, w_action_rate=args.resume_action_rate_weight)
        task_migration['target_reward'] = asdict(reward_cfg)
    if args.resume_target_delta_cost:
        if reset_config is None:
            raise ValueError('Target-delta cost requires a standing task')
        if reward_cfg.control_cost_space == 'joint_target':
            raise ValueError('Target-delta cost already configured; omit flag on ordinary resume')
        reward_cfg = replace(reward_cfg, control_cost_space='joint_target',
            w_initial_action=(reward_cfg.w_initial_action if reward_cfg.w_initial_action is not None
                              else reward_cfg.w_action_rate))
        task_migration = dict(source_checkpoint=os.path.abspath(args.resume), source_iteration=ck['iteration'],
            kind='standing_joint_target_delta_v1',
            source_reward=asdict(RewardCfg.from_dict(ck.get('reward_config', {}))),
            target_reward=asdict(reward_cfg), initial_action_reference='pre_step_measured_q',
            control_cost_units='rad^2', observation_previous_action_on_reset='zero', wm_only_iters=0)
    if args.resume_standing_neck_ankle:
        reward_cfg = replace(reward_cfg, w_neck_reference=-10., w_ankle_target_error=-5.,
                             w_ankle_target_excess=-1000., ankle_target_step_threshold=math.radians(3.))
        task_migration.update(kind='standing_neck_ankle_target_v1', target_reward=asdict(reward_cfg))
    required = (('wm', 'pi', 'iteration', 'wall_time', 'sim_steps')
                if args.resume_backlash_ground_v4
                else ('wm', 'pi', 'critic', 'opt_wm', 'opt_pi', 'opt_v', 'iteration', 'wall_time', 'sim_steps'))
    if any(key not in ck for key in required):
        raise ValueError('Resume checkpoint is incomplete for the selected migration path')
    for key in ('hist', 'goal_frames'):
        if vars(args)[key] != ck['args'][key]:
            raise ValueError(f'Resume requires the original --{key}')
    motion_migration = ck.get('motion_migration')
    pd_migration = ck.get('pd_migration')
    if args.resume_motion_dir or args.resume_deployment_pd or args.resume_x1_feedback_pd or args.resume_sole_model or args.resume_reference_phase_slip or args.resume_backlash_ground_v4 or args.resume_slip_friction or args.resume_contact_slip or args.resume_slip_linear_tail or args.resume_support_reference_slip or args.resume_contact_penalty_scale is not None or foot_tracking_overrides or args.resume_standing_convergence or args.resume_initial_action_weight is not None or args.resume_action_rate_weight is not None or args.resume_target_delta_cost or contact_run_change or args.resume_runtime_randomization or args.resume_x1_head_reward:
        previous_dirs = {os.path.realpath(os.path.dirname(args.resume)),
                         os.path.realpath(ck['args'].get('log_dir', os.path.dirname(args.resume)))}
        run_records = {'args.json', 'motions.json', 'randomization.json', 'initial_context.pt',
                       'train_log.csv', 'motion_migration.json', 'last.pt', 'reward_config.json',
                       'task_migration.json', 'slip_log.csv', 'reset_config.json','contact_config.json'}
        existing = os.listdir(args.log_dir)
        occupied = bool(run_records.intersection(existing)) or any(
            name.startswith('ckpt_') and name.endswith('.pt') for name in existing)
        if os.path.realpath(args.log_dir) in previous_dirs or occupied:
            raise ValueError('Changing motions, physics, reward or resets requires a new run directory')
    if args.resume_deployment_pd or args.resume_x1_feedback_pd or args.resume_sole_model or args.resume_reference_phase_slip or args.resume_backlash_ground_v4:
        pd_migration = dict(source_checkpoint=os.path.abspath(args.resume), source_iteration=ck['iteration'],
                            source_robot=ck['robot'], target_robot=signature,
                            restored='networks, optimizers, iteration and counters',
                            rebuilt='replay and simulator state',
                            action_scales='preserved', wm_only_iters=args.resume_wm_only_iters,
                            source_randomization=ck['randomization'], target_randomization=dr_cfg.to_dict())
        pd_migration['source_motion_z_offset'] = ck['args'].get('motion_z_offset', 0.)
        pd_migration['target_motion_z_offset'] = args.motion_z_offset
        if args.resume_reference_phase_slip:
            pd_migration['kind'] = 'pinned-merged-to-multi-primitive-foot-v1'
        elif args.resume_backlash_ground_v4:
            pd_migration['kind'] = 'x1-knee-backlash-explicit-ground-v4-v1'
    if args.packed_motion and not args.resume_motion_dir:
        motion = MotionLib.from_packed(
            args.packed_motion, args.family_map, args.alignment, kin, dev,
            infer_foot_contacts=args.infer_reference_contacts,
        )
    elif args.resume_motion_dir:
        args.motion_dir = args.resume_motion_dir
        motion = MotionLib.from_dir(
            args.motion_dir, kin, dev, args.motion_pattern, args.max_clips,
            root_z_offset=args.motion_z_offset,
            infer_foot_contacts=args.infer_reference_contacts,
        )
        motion_migration = dict(source_checkpoint=os.path.abspath(args.resume), source_iteration=ck['iteration'],
                                source_motion_files=ck['motion_files'], target_motion_files=motion.files,
                                restored='world model, policy, critic, optimizers, iteration and counters',
                                rebuilt='replay, simulator state and motion sampling statistics')
    else:
        motion = MotionLib(
            ck['motion_files'], kin, dev, root_z_offset=args.motion_z_offset,
            groups=ck.get('motion_groups'),
            infer_foot_contacts=args.infer_reference_contacts,
        )
else:
    if args.packed_motion:
        motion = MotionLib.from_packed(
            args.packed_motion, args.family_map, args.alignment, kin, dev,
            infer_foot_contacts=args.infer_reference_contacts,
        )
    elif args.split_manifest:
        split_manifest = json.loads(Path(args.split_manifest).read_text())
        train_records = [record for record in split_manifest['records'] if record['split'] == 'train']
        if args.max_clips:
            train_records = train_records[:args.max_clips]

        motion = MotionLib(
            [record['path'] for record in train_records], kin, dev,
            root_z_offset=args.motion_z_offset,
            groups=[record['group'] for record in train_records],
            infer_foot_contacts=args.infer_reference_contacts,
        )
    else:
        motion = MotionLib.from_dir(
            args.motion_dir, kin, dev, args.motion_pattern, args.max_clips,
            root_z_offset=args.motion_z_offset,
            infer_foot_contacts=args.infer_reference_contacts,
        )
if (args.resume and not args.resume_reference_phase_slip
        and ck.get('reference_contact_contract', {'source': 'unavailable'}) != motion.contact_contract):
    raise ValueError('Checkpoint reference-contact contract does not match the loaded motion library')
if args.embodiment == 'h2' and not motion.has_foot_contacts:
    raise ValueError(
        'H2 requires packed foot contact labels or explicit --infer_reference_contacts'
    )
if (args.reference_phase_rewards_from_scratch
        and motion.contact_contract.get('source') == 'reference-fk-adaptive-height-v1'):
    raise ValueError('From-scratch reference-phase rewards reject legacy height-only contacts')
if reset_config is not None:
    validate_standing_motion(motion)
if args.deterministic_env_fraction is None:
    args.deterministic_env_fraction = ck['args'].get('deterministic_env_fraction', 0.) if args.resume else 0.
if not math.isfinite(args.deterministic_env_fraction) or not 0 <= args.deterministic_env_fraction <= 1:
    raise ValueError('Checkpoint deterministic_env_fraction must be finite and within [0, 1]')
deterministic_envs = int(args.num_envs * args.deterministic_env_fraction)
if args.deterministic_env_fraction > 0 and deterministic_envs == 0:
    raise ValueError('deterministic_env_fraction selects no environments; increase the fraction or num_envs')
collection_cfg = dict(deterministic_env_fraction=args.deterministic_env_fraction,
                      deterministic_envs=deterministic_envs, exploratory_envs=args.num_envs - deterministic_envs,
                      action_noise_std=args.action_noise, assignment='first N environment ids, fixed for this run',
                      observation_and_physics_randomization='unchanged')
if int(motion.clip_len.max()) <= args.horizon:
    raise ValueError('No motion is long enough for the imagination horizon')
print(f'{args.embodiment.upper()}: {len(motion.names)} clips, {motion.num_frames} frames; {args.num_envs} envs, '
      f'{args.pi_batch} imagined rollouts x {args.horizon}; device={dev}', flush=True)
action_contract = AsymmetricTargetContract(args.action_bounds, dev) if args.action_bounds else None
if args.resume:
    saved_action = ck.get('action_contract', {})
    saved_version = saved_action.get('version')
    expected_version = action_contract.version if action_contract is not None else 'shared-clip-v1'
    if saved_version != expected_version:
        raise ValueError(f'Resume action contract mismatch: {saved_version} != {expected_version}')

mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=dev), reward_cfg, action_contract)
K, Hh, HZ = args.goal_frames, args.hist, args.horizon
GOAL_DIM = GOAL_FRAME_DIM * K
CRITIC_IN = INV_DIM + CRITIC_EXTRA + GOAL_DIM + (CONTACT_FEATURE_DIM if contact_cfg else 0)

wm = WorldModel(contact_dim=CONTACT_FEATURE_DIM if contact_cfg else 0).to(dev)
pi = Policy(OBS_DIM, GOAL_DIM, hist=Hh).to(dev)
critic = Critic(CRITIC_IN).to(dev)
opt_wm = torch.optim.Adam(wm.parameters(), lr=args.lr)
opt_pi = torch.optim.Adam(pi.parameters(), lr=args.lr, betas=(0.9, 0.95))
opt_v = torch.optim.Adam(critic.parameters(), lr=args.lr)
pending_optimizer_states = None
start_it, wall_offset, sim_steps = 0, 0.0, 0
if args.resume:
    load_ck = {**ck, **migrate_privilege(ck)} if args.resume_contact_dynamics else ck
    wm.load_state_dict(load_ck["wm"])
    pi.load_state_dict(ck["pi"])
    if not args.resume_backlash_ground_v4:
        critic.load_state_dict(load_ck["critic"])
        pending_optimizer_states = (
            load_ck["opt_wm"],
            ck["opt_pi"],
            load_ck["opt_v"],
        )

    start_it, wall_offset, sim_steps = ck["iteration"], ck["wall_time"], ck["sim_steps"]
    if args.resume_motion_dir:
        print(f'Motion library migration: {len(ck["motion_files"])} -> {len(motion.files)} clips; learning state restored', flush=True)
policy_update_start = max(args.wm_only_iters, start_it + args.resume_wm_only_iters,
                          ck.get('policy_update_start', 0) if args.resume else 0)
critic_update_start = (
    start_it if args.resume_backlash_ground_v4
    else ck.get('critic_update_start', policy_update_start) if args.resume
    else policy_update_start
)
contact_head = ContactPredictor(wm.in_dim+NUM_J).to(dev) if contact_cfg else None
opt_contact = torch.optim.Adam(contact_head.parameters(),lr=contact_cfg.learning_rate) if contact_cfg else None
contact_updates = ck.get('contact_updates',0) if args.resume and contact_cfg else 0
contact_policy_updates = ck.get('contact_policy_updates',0) if args.resume and contact_cfg else 0
contact_iterations = ck.get('contact_iterations',0) if args.resume and contact_cfg else 0
contact_actor_warm_start = ck.get('contact_actor_warm_start') if args.resume else None
if contact_actor_warm_start and not args.contact_policy_warm_start:
    raise ValueError('Resume must preserve --contact_policy_warm_start from the checkpoint')
if args.contact_policy_warm_start:
    source_path = os.path.abspath(args.contact_policy_warm_start)
    if contact_cfg is None:
        raise ValueError('Contact policy warm-start requires contact dynamics')
    if contact_actor_warm_start:
        if source_path != contact_actor_warm_start['source_checkpoint']:
            raise ValueError('Contact policy warm-start checkpoint changed on resume')
    else:
        if args.contact_stage != 'calibrate' or contact_policy_updates or opt_pi.state:
            raise ValueError('Contact policy warm-start requires an untouched calibration actor')
        source = torch.load(source_path,map_location='cpu',weights_only=False)
        if any(key not in source for key in ('pi','iteration','action_contract','args')):
            raise ValueError('Contact policy warm-start requires a policy checkpoint with metadata')
        if any(source['args'].get(key) != getattr(args,key) for key in ('hist','goal_frames')):
            raise ValueError('Contact policy warm-start observation contract mismatch')
        source_action = source['action_contract']
        target_action = action_contract.metadata() if action_contract is not None else None
        if target_action is None or source_action.get('version') != target_action['version']:
            raise ValueError('Contact policy warm-start action contract version mismatch')
        if source_action.get('joint_names') != target_action['joint_names']:
            raise ValueError('Contact policy warm-start joint order mismatch')
        endpoint_delta = max(
            abs(a-b)
            for field in ('target_lo','target_hi')
            for a,b in zip(source_action[field],target_action[field])
        )
        if endpoint_delta > .011:
            raise ValueError('Contact policy warm-start action bounds differ by more than 0.011 rad')
        pi.load_state_dict(source['pi'])
        contact_actor_warm_start = {
            'version':'x1-v2-tracking-policy-v1',
            'source_checkpoint':source_path,
            'source_iteration':int(source['iteration']),
            'source_action_contract':source_action,
            'target_action_contract':target_action,
            'maximum_target_endpoint_delta_rad':endpoint_delta,
            'restored':'policy weights and observation/goal normalization only',
            'preserved':'V3 world model, contact predictor, critic and all optimizer state',
        }
        print(f'Contact calibration actor warm-started from {source_path} at iteration '
              f'{source["iteration"]}; max action endpoint delta={endpoint_delta:.6f} rad',flush=True)

contact_gate = None  # A saved pass never bypasses validation after resume.
if contact_cfg and args.contact_stage == 'adapt' and contact_iterations < contact_cfg.calibration_iters:
    raise ValueError('Contact adaptation requires completed calibration iterations first')
if contact_cfg and args.resume and not args.resume_contact_dynamics:
    contact_head.load_state_dict(ck['contact_head']);opt_contact.load_state_dict(ck['opt_contact'])
if contact_cfg:
    json.dump(asdict(contact_cfg),open(os.path.join(args.log_dir,'contact_config.json'),'w'),indent=2)
if contact_calibration:
    json.dump(contact_calibration,
              open(os.path.join(args.log_dir,'contact_calibration.json'),'w'),indent=2)

if contact_actor_warm_start:
    collection_cfg['contact_actor_warm_start'] = contact_actor_warm_start
    json.dump(contact_actor_warm_start,
              open(os.path.join(args.log_dir,'contact_actor_warm_start.json'),'w'),indent=2)

json.dump(motion.files, open(os.path.join(args.log_dir, 'motions.json'), 'w'), indent=2)
json.dump(vars(args), open(os.path.join(args.log_dir, 'args.json'), 'w'), indent=2)
json.dump(dr_cfg.to_dict(), open(os.path.join(args.log_dir, 'randomization.json'), 'w'), indent=2)
json.dump(asdict(reward_cfg), open(os.path.join(args.log_dir, 'reward_config.json'), 'w'), indent=2)
json.dump(motion.contact_contract, open(os.path.join(args.log_dir, 'reference_contact_contract.json'), 'w'), indent=2)
if task_migration is not None:
    json.dump(task_migration, open(os.path.join(args.log_dir, 'task_migration.json'), 'w'), indent=2)
json.dump(collection_cfg, open(os.path.join(args.log_dir, 'collection.json'), 'w'), indent=2)
print(f'Collection: {deterministic_envs}/{args.num_envs} worlds without action noise; '
      f'critic updates after iteration {critic_update_start}; '
      f'policy updates after iteration {policy_update_start}', flush=True)
print(f'PD profile: {signature["profile"]}; joint target scales preserved', flush=True)
if v31_enabled:
    print(f'Contact calibration: {V31_VERSION}; replay={V31_CONTACT_SAMPLING}; '
          f'gate thresholds unchanged; target iteration={contact_calibration["target_iteration"]}',
          flush=True)

json.dump(reset_config, open(os.path.join(args.log_dir, 'reset_config.json'), 'w'), indent=2)
if motion_migration is not None:
    json.dump(motion_migration, open(os.path.join(args.log_dir, 'motion_migration.json'), 'w'), indent=2)
if pd_migration is not None:
    json.dump(pd_migration, open(os.path.join(args.log_dir, 'pd_migration.json'), 'w'), indent=2)


# per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)
ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                       torch.full((NUM_J,), 3e-3), torch.full((NUM_J,), 5e-2))).to(dev)  # fmt: skip

if args.runtime_x1:
    ERR_FLOOR = torch.cat((ERR_FLOOR, ERR_FLOOR.new_full((NUM_J,), 3e-3),
                           ERR_FLOOR.new_full((NUM_J,), 5e-2)))


def _wm_rollout(s, a, xi, mask):
    # A terminal transition is supervised; rows AFTER it must not execute WM.
    S = unflatten_state(s[:, 0])
    preds = []
    for j in range(args.wm_window):
        ids = mask[:, j].bool().nonzero().flatten()
        next_state = tuple(value.detach().clone() for value in S)
        if ids.numel():
            prediction = wm.step(tuple(value[ids] for value in S), a[ids, j],
                                 normalize_xi(xi[ids, j]))
            next_state = tuple(base.index_copy(0, ids, value)
                               for base, value in zip(next_state, prediction))
        S = next_state
        preds.append(S)
    return tuple(torch.stack([P[i] for P in preds], 1) for i in range(len(S)))


def _wm_err(S_hat, s1, mask):
    std = torch.maximum(wm.out_norm.std(), ERR_FLOOR)
    active = mask.bool()
    # Select before nonlinear error calculations, not after squaring NaNs.
    predicted = tuple(value[active] for value in S_hat)
    target = unflatten_state(s1[active])
    e_active = (wm.state_error(predicted, target) / std).square().mean(-1)
    e = torch.zeros_like(mask).masked_scatter(active, e_active)
    return e_active.sum() / s1.shape[0], e[:, -1]


def _imag_step(S, o_hist, a_prev, f, xi, xi_n, g, contacts=None, contact_valid=None):
    a = mdp.policy_action(pi(o_hist, g))
    if contact_head is not None:
        prediction = predict_contacts(contact_head,wm,kin,S,a,xi_n,contacts,contact_valid)
    S1 = wm.step(S, a, xi_n, contacts, contact_valid)
    f1 = f + 1
    xi1 = advance_context(xi, dr_cfg, a)
    if dr_cfg.enabled and dr_cfg.feedback_delay_s_range[1] > 0:
        delay = sample_feedback_delay(f.to(dtype=torch.float32), dr_cfg)
        o1 = mdp.feedback_obs(S, S1, delay, a, xi1, f1)
    else:
        o1 = mdp.obs(S1, a, xi1, f1)
    o1 = mdp.add_noise(o1)
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    result = (S1, a, o_hist, f1, motion.goal(f1, K), xi1)
    return result + (prediction,) if contact_head is not None else result


def _reward_term(S, f, a, a_prev, episode_step, contacts=None, q_before=None, xi=None,
                 anchor_drift_cost=None):
    reward, terms = mdp.reward(
        S, f, a, a_prev, terms=True, episode_step=episode_step, contacts=contacts,
        q_before=q_before, xi=xi, anchor_drift_cost=anchor_drift_cost,
        w_instanttrack_contact=reward_cfg.w_instanttrack_contact,
    )
    return (
        reward,
        mdp.soft_termination(S, f),
        terms["instanttrack_contact_match"],
        terms["instanttrack_stance_stillness"],
    )


def _critic_input(S, f, xi_n, g, contacts=None, contact_valid=None):
    parts = (mdp.critic_features(S, f, xi_n), g)
    if contact_cfg:
        parts += (contact_features(contacts,contact_valid,S[1]),)
    return torch.cat(parts, -1)


def _contact_rollout(s,a,xi,c,valid,mask):
    return joint_rollout(wm,contact_head,kin,unflatten_state(s[:,0]),a,xi,c[:,0],valid[:,0],mask)


if not args.no_compile:
    torch._inductor.config.compile_threads = args.compile_threads

compile_fn = (lambda fn: fn) if args.no_compile else torch.compile
wm_rollout = compile_fn(_wm_rollout)
wm_err = compile_fn(_wm_err)
imag_step = compile_fn(_imag_step)
reward_term = compile_fn(_reward_term)
critic_input_c = compile_fn(_critic_input)
contact_rollout = compile_fn(_contact_rollout) if contact_cfg else None


def lr_at(it: int) -> float:
    if it >= args.lr_decay_iters:
        return args.lr * 0.03
    return args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / args.lr_decay_iters)))


def set_requires_grad(m: nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad_(flag)


# ------------------------------------------------------------------------------------------------
def wm_update():
    global contact_updates
    w = buffer.sample_windows(args.wm_batch, args.wm_window)
    if contact_head is not None:
        S_hat, predictions = contact_rollout(w['s'],w['a'],w['xi'],w['contacts'],w['contact_valid'],w['mask'])
    else:
        S_hat = wm_rollout(w["s"], w["a"], w["xi"], w["mask"])
    loss, e_last = wm_err(S_hat, w["s1"], w["mask"])
    velocity_aux = loss.new_zeros(())
    contact_fit = loss.new_zeros(())
    if v31_enabled:
        velocity_aux = velocity_state_loss(S_hat, unflatten_state(w['s1']), w['mask'])
        loss = loss + V31_LOSS['velocity_state_weight'] * velocity_aux

    if contact_head is not None:
        contact_fit = contact_loss(
            predictions, w['contact_targets'], w['mask'],
            previous=w['contacts'][:,0], valid=w['contact_valid'][:,0],
            stratified=v31_enabled,
        )
        loss = loss + contact_cfg.loss_weight * args.wm_window * contact_fit
        opt_contact.zero_grad(set_to_none=True)

    opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(wm.parameters(), 1.0, error_if_nonfinite=True)
    if contact_head is not None:
        nn.utils.clip_grad_norm_(contact_head.parameters(),1.,error_if_nonfinite=True)
        opt_contact.step()
        contact_updates += 1

    opt_wm.step()
    m = w["mask"][:, -1]
    return (loss.detach() / args.wm_window,
            (e_last.detach() * m).sum() / m.sum().clamp(min=1),
            contact_fit.detach(), velocity_aux.detach())


def sample_valid_starts(B: int):
    starts, hists, n = [], [], 0
    for _ in range(100):
        s, h = buffer.sample_starts(2 * B, Hh)
        f = s['f']
        ok = f + HZ <= motion.clip_end[motion.clip_id[f]]
        idx = ok.nonzero(as_tuple=False).squeeze(-1)[:B - n]
        starts.append({k: v[idx] for k, v in s.items()})
        hists.append({k: v[idx] for k, v in h.items()})
        n += len(idx)
        if n == B:
            return ({k: torch.cat([d[k] for d in starts]) for k in starts[0]},
                    {k: torch.cat([d[k] for d in hists]) for k in hists[0]})
    raise RuntimeError('Replay has too few starts with a full imagination horizon; use longer motions')


PROFILE = bool(int(os.environ.get("SM_PROFILE", "0")))


def policy_update(*, update_actor: bool = True):
    global contact_policy_updates
    if contact_cfg and (args.contact_stage != 'adapt' or not contact_gate or not contact_gate['passed']):
        raise RuntimeError('Contact actor updates require a fresh passing validation gate')
    if PROFILE:
        torch.cuda.synchronize(); tq0 = time.time()
    s, h = sample_valid_starts(args.pi_batch)
    S = unflatten_state(s["s"])
    xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
    xi_n = normalize_xi(xi)
    # Replay stores actual noise-free feedback, including fractional delay.
    if dr_cfg.enabled and dr_cfg.feedback_delay_s_range[1] > 0:
        o_hist = h['obs']
    else:
        with torch.no_grad():
            o_hist = mdp.obs(unflatten_state(h['s']), h['a_prev'], h['xi'], h['f'])
    o_hist = mdp.add_noise(o_hist)
    set_requires_grad(wm, False)
    set_requires_grad(critic, False)
    set_requires_grad(pi, update_actor)
    if contact_head is not None:set_requires_grad(contact_head,False)
    B = args.pi_batch
    g0 = motion.goal(f, K)
    g = g0
    S0, xi0 = S, xi
    Ss, As, Aps, Fs, Gs, Xis = [], [], [], [], [], []
    contact_predictions = []
    pre_qs, control_xis = [], []
    contacts, contact_valid = s.get('contacts'), s.get('contact_valid')
    initial_contacts, initial_valid = contacts, contact_valid
    active = torch.ones(B, device=dev, dtype=torch.bool)
    transition_masks = []
    for t in range(HZ):
        transition_masks.append(active.clone())
        Aps.append(a_prev)
        if reward_cfg.control_cost_space == "joint_target":
            pre_qs.append(S[4])
            control_xis.append(xi)
        ids = active.nonzero().flatten()
        if ids.numel():
            current = tuple(value[ids] for value in S)
            result = imag_step(
                current, o_hist[ids], a_prev[ids], f[ids], xi[ids],
                normalize_xi(xi[ids]), g[ids],
                *(() if contact_head is None else (contacts[ids], contact_valid[ids])),
            )
            predicted, next_a, next_hist, next_f, next_g, next_xi = result[:6]
            S = tuple(value.detach().index_copy(0, ids, new)
                      for value, new in zip(S, predicted))
            a_prev = a_prev.detach().index_copy(0, ids, next_a)
            o_hist = o_hist.detach().index_copy(0, ids, next_hist)
            f = f.index_copy(0, ids, next_f)
            g = g.index_copy(0, ids, next_g)
            xi = xi.index_copy(0, ids, next_xi)
            # Keep fractional survival differentiable in the return below.
            # Only exact terminal rows stop executing the learned dynamics.
            terminal = mdp.soft_termination(predicted, next_f).detach() >= 1
            active = active.index_copy(0, ids, ~terminal)
            if contact_head is not None:
                prediction = result[6]
                pred = prediction.new_zeros((B, *prediction.shape[1:])).index_copy(0, ids, prediction)
                contacts = contacts.detach().index_copy(0, ids, prediction[:, -1])
                contact_valid = contact_valid.index_fill(0, ids, 1.)
        if contact_head is not None:
            contact_predictions.append(pred if ids.numel() else pred.detach())
        Xis.append(xi)
        Ss.append(S), As.append(a_prev), Fs.append(f), Gs.append(g)
    flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
    S_all = tuple(flat([St[i] for St in Ss]) for i in range(len(S0)))
    f_all = flat(Fs)
    anchor_cost_all = None
    if reward_cfg.w_stance_anchor_drift:
        site_xy = mdp.foot_site_xy(S_all).view(HZ, B, 2, 2)
        anchor = s['stance_anchor']
        was_in_contact = s['stance_was_contact']
        anchor_costs = []
        if reward_cfg.foot_slip_mode == 'actual_contact':
            for t, prediction in enumerate(contact_predictions):
                cost, _drift, anchor, was_in_contact = stance_anchor_drift(
                    site_xy[t], prediction, anchor, was_in_contact,
                    deadzone=reward_cfg.stance_anchor_deadzone,
                    distance_scale=reward_cfg.stance_anchor_distance_scale,
                    max_normalized_drift=reward_cfg.stance_anchor_max_normalized_drift,
                )
                anchor_costs.append(cost)

        elif reward_cfg.foot_slip_mode == 'reference_phase':
            for t in range(HZ):
                cost, _drift, anchor, was_in_contact = reference_stance_anchor_drift(
                    site_xy[t], motion.foot_contacts[Fs[t]], anchor, was_in_contact,
                    deadzone=reward_cfg.stance_anchor_deadzone,
                    distance_scale=reward_cfg.stance_anchor_distance_scale,
                    max_normalized_drift=reward_cfg.stance_anchor_max_normalized_drift,
                )
                anchor_costs.append(cost)

        else:
            raise ValueError('Stance anchor reward has no rollout implementation for this slip mode')

        anchor_cost_all = flat(anchor_costs)
    # First means episode start, not the first imagined step of every rollout.
    episode_steps = ((s['ep_step'].unsqueeze(0) + torch.arange(HZ, device=dev).unsqueeze(1)).flatten()
                     if reward_cfg.w_initial_action is not None else None)
    valid_steps = torch.stack(transition_masks)
    valid_flat = valid_steps.flatten()
    def valid_optional(value):
        return None if value is None else value[valid_flat]
    r_valid, d_valid, match_valid, still_valid = reward_term(
        tuple(value[valid_flat] for value in S_all), f_all[valid_flat],
        flat(As)[valid_flat], flat(Aps)[valid_flat], valid_optional(episode_steps),
        valid_optional(flat(contact_predictions) if contact_head is not None else None),
        valid_optional(flat(pre_qs) if pre_qs else None),
        valid_optional(flat(control_xis) if control_xis else None),
        valid_optional(anchor_cost_all),
    )
    r = torch.zeros(HZ * B, device=dev).masked_scatter(valid_flat, r_valid).view(HZ, B)
    d = torch.ones(HZ * B, device=dev).masked_scatter(valid_flat, d_valid).view(HZ, B)
    instanttrack_match, instanttrack_stillness = match_valid, still_valid
    alive = torch.cumprod(1 - d, 0)  # c_{t+1}
    c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), 0)
    disc = args.gamma ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
    J = (disc * c_t * r).sum(0)
    c = alive[-1]
    r_sum = (c_t * r).detach().sum(0)
    rews, dones = r.detach(), d.detach()
    if not args.no_critic:
        ids = active.nonzero().flatten()
        if ids.numel():
            bootstrap = critic(_critic_input(
                tuple(value[ids] for value in S), f[ids], normalize_xi(xi[ids]), g[ids],
                None if contacts is None else contacts[ids],
                None if contact_valid is None else contact_valid[ids]))
            J = J.index_add(0, ids, (args.gamma**HZ) * c[ids] * bootstrap)
    loss = -J.mean()
    if PROFILE:
        torch.cuda.synchronize(); tq1 = time.time()
    gn = loss.new_zeros(())
    if update_actor:
        opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0, error_if_nonfinite=True)
        nn.utils.clip_grad_value_(pi.parameters(), 0.1)
        if torch.isfinite(gn):
            opt_pi.step()
            if contact_cfg:
                contact_policy_updates += 1

    if PROFILE:
        torch.cuda.synchronize(); tq2 = time.time()
    set_requires_grad(pi, True)
    set_requires_grad(wm, True)
    set_requires_grad(critic, True)
    if contact_head is not None:set_requires_grad(contact_head,True)
    # ---------------- critic: GAE(lambda) targets over the imagined transitions ----------------
    v_loss = torch.zeros(())
    if not args.no_critic:
        with torch.no_grad():
            S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i].detach() for St in Ss])), 0).flatten(0, 1) for i in range(len(S0)))
            f_c = torch.cat((s["f"].unsqueeze(0), torch.stack(Fs)), 0).flatten()
            g_c = torch.cat((g0.unsqueeze(0), torch.stack(Gs)), 0).flatten(0, 1)
            xi_c = normalize_xi(torch.cat((xi0.unsqueeze(0), torch.stack(Xis)), 0)).flatten(0, 1)
            Cc,Vc = None,None
            if contact_head is not None:
                Cc = torch.cat((initial_contacts.unsqueeze(0),torch.stack([p[:,-1].detach() for p in contact_predictions])),0).flatten(0,1)
                Vc = torch.cat((initial_valid.unsqueeze(0),torch.ones(HZ,B,1,device=dev)),0).flatten(0,1)
            X = critic_input_c(S_c, f_c, xi_c, g_c,Cc,Vc).view(HZ + 1, B, -1)
        valid_states = torch.cat((valid_steps, active.unsqueeze(0)), 0)
        critic.norm.update(X[valid_states])
        if contact_cfg:
            critic.norm.mean[-CONTACT_FEATURE_DIM:].zero_();critic.norm.var[-CONTACT_FEATURE_DIM:].fill_(1.)
        with torch.no_grad():
            V = X.new_zeros((HZ + 1, B)).masked_scatter(valid_states, critic(X[valid_states]))
            R = V[-1]
            targets = []
            for t in range(HZ - 1, -1, -1):
                R = rews[t] + args.gamma * (1 - dones[t]) * ((1 - args.lam) * V[t + 1] + args.lam * R)
                targets.append(R)
            targets = torch.stack(targets[::-1])  # (H, B)
        Xf, Yf = X[:-1][valid_steps], targets[valid_steps]
        n = Xf.shape[0]
        for _ in range(args.critic_epochs):
            perm = torch.randperm(n, device=dev)
            for idx in torch.tensor_split(perm, args.critic_minibatches):
                if not idx.numel():
                    continue
                v_loss = ((critic(Xf[idx]) - Yf[idx]) ** 2).mean()
                opt_v.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
                opt_v.step()
    if PROFILE:
        torch.cuda.synchronize()
        print(f"[prof] imagine fwd {1e3*(tq1-tq0):.0f} ms | bwd {1e3*(tq2-tq1):.0f} ms | critic {1e3*(time.time()-tq2):.0f} ms", flush=True)
    return (
        loss.detach(), v_loss.detach(), (r_sum / HZ / 0.1).mean(), gn.detach(),
        c.mean().detach(), instanttrack_match.mean().detach(),
        instanttrack_stillness.mean().detach(),
    )


# ------------------------------------------------------------------------------------------------
env = TrackingSim(args.num_envs, motion, mdp, device=dev, gamma=args.gamma, randomization=dr_cfg, reset_config=reset_config)
if args.resume and 'sampler_state' in ck:
    env.load_sampler_state(ck['sampler_state'])
    env.set_curriculum_iteration(ck['iteration'])

torch.save(env.xi.cpu(), os.path.join(args.log_dir, 'initial_context.pt'))
buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev,
                      first_step_fraction=reset_config['first_step_fraction'] if reset_config else 0.,
                      contacts=contact_cfg is not None,
                      validation_worlds=max(1,args.num_envs//8) if contact_cfg else 0,
                      contact_sampling=V31_CONTACT_SAMPLING if v31_enabled else None,
                      stance_anchors=bool(reward_cfg.w_stance_anchor_drift))
obs_hist = torch.zeros(args.num_envs, Hh, OBS_DIM, device=dev)
deterministic_mask = torch.arange(args.num_envs, device=dev) < deterministic_envs
collection_groups = {'det': slice(0, deterministic_envs), 'explore': slice(deterministic_envs, args.num_envs)}

@torch.no_grad()
def collect(n_steps: int, stats: dict):
    global obs_hist, sim_steps
    for _ in range(n_steps):
        S = env.state()
        o = mdp.add_noise(env.observation(S))
        fresh = env.ep_step == 0
        obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(obs_hist), torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1))
        g = motion.goal(env.f, K)
        # Preserve deployment observation statistics throughout this fine-tune.
        # A failed gate must not change the actor indirectly via normalization.
        if not contact_cfg:
            pi.obs_norm.update(o[:buffer.training_worlds])
            pi.goal_norm.update(g[:buffer.training_worlds])
        a = pi(obs_hist, g)
        a = mdp.exploration_action(a, args.action_noise, deterministic_mask)
        out = env.step(a)
        buffer.add(out)
        S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
        wm.in_norm.update(wm.inputs(S0,out['a'],normalize_xi(out['xi']),out.get('contacts'),out.get('contact_valid'))[:buffer.training_worlds])
        wm.out_norm.update(wm.targets(S0, S1)[:buffer.training_worlds])
        if contact_cfg:
            # Contact features already have fixed physical scaling. Preserve old
            # normalizer counts (often frozen), rather than resetting old stats.
            wm.in_norm.mean[-CONTACT_FEATURE_DIM:].zero_();wm.in_norm.var[-CONTACT_FEATURE_DIM:].fill_(1.)
        sim_steps += args.num_envs
        stats["r"].append(out["r"].mean() / 0.1)
        stats["push"].append((out["push_force_world"].norm(dim=-1) > 0).float().mean())
        stats["tracking_entry"].append(out["tracking_entry"].float().mean())
        selected_entry = out["tracking_entry"]
        if selected_entry.any():
            stats["tracking_entry_q_error_rms"].append(
                out["tracking_entry_q_error_rms"][selected_entry].mean()
            )

        if action_contract is not None:
            stats['action_saturation'].append(out['action_saturated'].float().mean())
            stats['qdes_hard_clamp'].append(out['qdes_hard_clamp'].float().mean())
            stats['qdes_rate'].append(out['qdes_rate_rms_rad_s'].mean())
            stats['qdes_error'].append(out['qdes_error_rms_rad'].mean())
            stats['torque_saturation'].append(out['torque_saturated'].float().mean(0))
        if motion.has_foot_contacts or contact_cfg:
            stats['slip_sum'].append(2 * out['terms']['foot_slip_sq'].sum())
            stats['support_count'].append(out['terms']['foot_support_count'].sum())
            stats['spin_sum'].append(2 * out['terms']['foot_spin_sq'].sum())
            stats['slip_penalty'].append(out['terms']['foot_slip_penalty'].mean())
            stats['stance_anchor_cost'].append(out['terms']['stance_anchor_cost'].mean())
            stats['stance_anchor_penalty'].append(out['terms']['stance_anchor_penalty'].mean())
            stats['reference_contact_phase_match'].append(
                out['terms']['reference_contact_phase_match'].mean()
            )
        for label, group in collection_groups.items():
            if group.start < group.stop:
                stats[label + '_r'].append(out['r'][group].mean() / 0.1)
                stats[label + '_term'].append(out['term'][group].float().sum())
                stats[label + '_done'].append(out['done'][group].float().sum())
        if "ep_len" in out:
            stats["ep_len"].append(out["ep_len"].mean())
            stats["ep_ret"].append(out["ep_ret_norm"].mean())
            stats["term"].append(out["term"].float().sum())
            stats["done"].append(out["done"].float().sum())

stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": [], "push": [],
         "tracking_entry": [], "tracking_entry_q_error_rms": []}
if action_contract is not None:
    stats.update(action_saturation=[], qdes_hard_clamp=[], qdes_rate=[], qdes_error=[],
                 torque_saturation=[])
stats.update(slip_sum=[], spin_sum=[], support_count=[], slip_penalty=[],
             stance_anchor_cost=[], stance_anchor_penalty=[], reference_contact_phase_match=[])
stats.update({label + '_' + key: [] for label in collection_groups for key in ('r', 'term', 'done')})
# Replay and simulator state are intentionally rebuilt on resume.
if args.resume and 'rng_state' in ck:
    random.setstate(ck['rng_state']['python'])
    np.random.set_state(ck['rng_state']['numpy'])
    torch.set_rng_state(ck['rng_state']['torch'])
    torch.cuda.set_rng_state_all(ck['rng_state']['cuda'])

collect(max(args.warmup_steps, args.wm_window, 32 if contact_cfg else 0), stats)
if pending_optimizer_states is not None:
    opt_wm.load_state_dict(pending_optimizer_states[0])
    opt_pi.load_state_dict(pending_optimizer_states[1])
    opt_v.load_state_dict(pending_optimizer_states[2])
    del pending_optimizer_states
    torch.cuda.empty_cache()

log_f = open(os.path.join(args.log_dir, "train_log.csv"), "a")
slip_log_f = open(os.path.join(args.log_dir, 'slip_log.csv'), 'a') if motion.has_foot_contacts or contact_cfg else None
if slip_log_f is not None and slip_log_f.tell() == 0:
    metric = ('actual_loaded_contact_rms_m_s' if contact_cfg else
              'reference_support_slip_rms_m_s' if reward_cfg.foot_slip_mode == 'support_reference' else
              'reference_phase_foot_site_speed_rms_m_s' if reward_cfg.foot_slip_mode == 'reference_phase' else
              'support_slip_rms_m_s')
    slip_log_f.write(f'iteration,{metric},mean_slip_penalty\n')
if log_f.tell() == 0:
    log_f.write("iteration,wall_h,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,imag_rew,pi_gradnorm,imag_survival,sim_rew,ep_len,ep_ret_norm,term_frac,it_per_s,lr,push_fraction\n")
# Separate file preserves the schema of existing training histories on resume.
collection_log = open(os.path.join(args.log_dir, 'collection_log.csv'), 'a')
if collection_log.tell() == 0:
    collection_log.write('iteration,policy_updates,deterministic_envs,det_sim_rew,det_term_frac,det_done,exploratory_envs,explore_sim_rew,explore_term_frac,explore_done\n')
spin_log_f = open(os.path.join(args.log_dir, 'spin_log.csv'), 'a') if reward_cfg.foot_slip_mode in ('contact', 'support_reference','actual_contact') else None
v3_contact_log_f = (open(os.path.join(args.log_dir, 'v3_contact_log.csv'), 'a')
                    if reward_cfg.w_stance_anchor_drift or reward_cfg.w_reference_contact_phase else None)
v31_calibration_log_f = (open(os.path.join(args.log_dir, 'v31_calibration_log.csv'), 'a')
                         if v31_enabled else None)
action_log_f = open(os.path.join(args.log_dir, 'action_log.csv'), 'a') if action_contract is not None else None
torque_log_f = open(os.path.join(args.log_dir, 'torque_saturation_log.csv'), 'a') if action_contract is not None else None
family_log_f = open(os.path.join(args.log_dir, 'family_log.csv'), 'a') if motion.bin_group is not None else None
instanttrack_log_f = open(os.path.join(args.log_dir, 'instanttrack_log.csv'), 'a')
curriculum_log_f = open(os.path.join(args.log_dir, 'curriculum_log.csv'), 'a')
tracking_entry_log_f = open(os.path.join(args.log_dir, 'tracking_entry_log.csv'), 'a') if action_contract is not None else None
if action_log_f is not None and action_log_f.tell() == 0:
    action_log_f.write('iteration,saturation_fraction_abs_u_gt_0_98,qdes_hard_clamp_fraction,qdes_rate_rms_rad_s,qdes_error_rms_rad\n')
if torque_log_f is not None and torque_log_f.tell() == 0:
    torque_log_f.write('iteration,overall,' + ','.join(JOINT_NAMES) + '\n')
if family_log_f is not None and family_log_f.tell() == 0:
    family_log_f.write('iteration,family,cumulative_samples,cumulative_episodes,mean_normalized_return\n')
if instanttrack_log_f.tell() == 0:
    instanttrack_log_f.write('iteration,imagined_contact_match,imagined_stance_stillness\n')
if curriculum_log_f.tell() == 0:
    curriculum_log_f.write(
        'iteration,reset_noise_scale,sensor_noise_scale,hard_sampler_mix,'
        + ','.join(f'budget_{name}' for name in motion.group_names) + '\n'
    )
if tracking_entry_log_f is not None and tracking_entry_log_f.tell() == 0:
    tracking_entry_log_f.write(
        'iteration,observed_entry_fraction,entry_joint_error_rms_rad,target_entry_fraction,max_stand_blend\n'
    )
if spin_log_f is not None and spin_log_f.tell() == 0:
    spin_log_f.write('iteration,support_spin_rms_rad_s\n')
if v3_contact_log_f is not None and v3_contact_log_f.tell() == 0:
    v3_contact_log_f.write(
        'iteration,stance_anchor_normalized_cost,stance_anchor_penalty,reference_contact_phase_match\n'
    )
if v31_calibration_log_f is not None and v31_calibration_log_f.tell() == 0:
    v31_calibration_log_f.write('iteration,contact_fit_loss,velocity_state_aux_loss\n')

t_start = time.time() - wall_offset
t_log = time.time()
step_acc = 0.0
agg = {"wm": [], "wm8": [], "contact_fit": [], "velocity_aux": [],
       "pi": [], "v": [], "ir": [], "gn": [], "surv": [],
       "instanttrack_match": [], "instanttrack_stillness": []}
for it in range(start_it, args.iterations):
    if args.runtime_x1 and it >= policy_update_start:
        # Warp CUDA graphs allocate outside PyTorch's caching allocator. Return
        # unused learning workspaces before curriculum recomputation AND sampling.
        report_memory = it == max(start_it + 1, policy_update_start + 1)
        free_before = torch.cuda.mem_get_info()[0] if report_memory else 0
        torch.cuda.empty_cache()
        if report_memory:
            free_after = torch.cuda.mem_get_info()[0]
            print(f'Runtime allocator handoff: free GPU memory {free_before / 2**30:.2f}'
                  f' -> {free_after / 2**30:.2f} GiB before Warp curriculum/collection', flush=True)

    env.set_curriculum_iteration(it)
    if args.lafan_disco_curriculum and it == 10_000:
        env.reset(torch.arange(args.num_envs, device=dev))
        obs_hist.zero_()
        buffer.ptr, buffer.size = 0, 0
        collect(max(args.warmup_steps, args.wm_window + args.hist + 1), stats)
        print('Disco-only phase: reset all worlds and refilled replay; networks/optimizers retained', flush=True)

    lr = lr_at(it)
    for o in (opt_wm, opt_pi, opt_v):
        for gparam in o.param_groups:
            gparam["lr"] = lr
    step_acc += 1.0 / args.utd
    n = int(step_acc)
    step_acc -= n
    prof = PROFILE and it % 20 == 0 and it > args.wm_only_iters + 5
    if prof:
        torch.cuda.synchronize(); tp0 = time.time()
    collect(n, stats)
    if prof:
        torch.cuda.synchronize(); tp1 = time.time()
    for _ in range(args.wm_batches):
        l, e8, contact_fit, velocity_aux = wm_update()
    if prof:
        torch.cuda.synchronize(); tp2 = time.time()
    agg["wm"].append(l), agg["wm8"].append(e8)
    agg['contact_fit'].append(contact_fit), agg['velocity_aux'].append(velocity_aux)
    contact_abort = False
    if contact_cfg:
        contact_iterations += 1
        calibration_ready = contact_iterations >= contact_cfg.calibration_iters
        should_check = calibration_ready and (
            contact_gate is None
            or contact_iterations % contact_cfg.validation_interval == 0
            or it + 1 == args.iterations
        )
        if should_check:
            from src.tasks.supermimic.contact_validation import validate_contacts
            contact_gate = validate_contacts(wm,contact_head,pi,kin,motion,mdp,dr_cfg,buffer,Hh,K,contact_cfg)
            contact_gate.update(iteration=it+1,stage=args.contact_stage,model_updates=contact_updates,policy_updates=contact_policy_updates)
            with open(os.path.join(args.log_dir,f'contact_gate_{it+1:06d}.json'),'w') as gate_file:
                json.dump(contact_gate,gate_file,indent=2,allow_nan=False)
            print(f"Contact validation: passed={contact_gate['passed']} stage={args.contact_stage}; policy_updates={contact_policy_updates}",flush=True)
            if ((args.contact_dynamics_from_scratch or v31_enabled) and args.contact_stage == 'calibrate'
                    and contact_iterations >= contact_cfg.calibration_iters and contact_gate['passed']):
                args.contact_stage = 'adapt'
                contact_gate['stage'] = args.contact_stage
                print(f'Contact calibration gate passed at iteration {it + 1}; actor updates are now enabled.',
                      flush=True)

        contact_abort = args.contact_stage == 'adapt' and not contact_gate['passed']
    if it >= critic_update_start and (not contact_cfg or args.contact_stage == 'adapt' and not contact_abort):
        update_actor = it >= policy_update_start
        pl, vl, ir, gn, surv, instanttrack_match, instanttrack_stillness = policy_update(
            update_actor=update_actor
        )
        if prof:
            torch.cuda.synchronize(); tp3 = time.time()
            print(f"[prof] collect {1e3*(tp1-tp0):.0f} ms ({n} steps) | wm {1e3*(tp2-tp1):.0f} ms | policy+critic {1e3*(tp3-tp2):.0f} ms", flush=True)
        agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)
        agg["instanttrack_match"].append(instanttrack_match)
        agg["instanttrack_stillness"].append(instanttrack_stillness)
    if (it + 1) % args.log_every == 0:
        mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1))  # noqa: E731
        ips = args.log_every / (time.time() - t_log)
        t_log = time.time()
        wall_h = (time.time() - t_start) / 3600
        term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
        row = [it + 1, wall_h, sim_steps, mean(agg["wm"]), mean(agg["wm8"]), mean(agg["pi"]), mean(agg["v"]), mean(agg["ir"]),
               mean(agg["gn"]), mean(agg["surv"]), mean(stats["r"]), mean(stats["ep_len"]), mean(stats["ep_ret"]), term_frac, ips, lr, mean(stats["push"])]  # fmt: skip
        log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n")
        log_f.flush()
        if v31_calibration_log_f is not None:
            v31_calibration_log_f.write(
                f'{it+1},{mean(agg["contact_fit"]):.8g},{mean(agg["velocity_aux"]):.8g}\n'
            )
            v31_calibration_log_f.flush()

        group_row = [it + 1, len(agg['pi'])]
        group_summary = {}
        for label, group in collection_groups.items():
            done_count = sum(float(v) for v in stats[label + '_done'])
            failed_count = sum(float(v) for v in stats[label + '_term'])
            reward, failure_rate = mean(stats[label + '_r']), failed_count / max(done_count, 1.)
            group_row.extend([group.stop - group.start, reward, failure_rate, int(done_count)])
            group_summary[label] = (reward, failure_rate)
        collection_log.write(','.join(str(x) for x in group_row) + '\n')
        collection_log.flush()
        group_text = (f" | det_r {group_summary['det'][0]:.3f} det_term {group_summary['det'][1]:.2f}"
                      f" explore_r {group_summary['explore'][0]:.3f} explore_term {group_summary['explore'][1]:.2f}"
                      if deterministic_envs else '')
        slip_text = ''
        if slip_log_f is not None:
            slip_rms = (torch.stack(stats['slip_sum']).sum() / torch.stack(stats['support_count']).sum().clamp(min=1)).sqrt().item()
            slip_penalty = torch.stack(stats['slip_penalty']).mean().item()
            slip_log_f.write(f'{it+1},{slip_rms:.6g},{slip_penalty:.6g}\n')
            slip_log_f.flush()
            metric_name = 'ref_slip' if reward_cfg.foot_slip_mode == 'support_reference' else 'slip'
            slip_text = f' | {metric_name} {slip_rms:.3f} m/s'
            if spin_log_f is not None:
                spin_rms = (torch.stack(stats['spin_sum']).sum() / torch.stack(stats['support_count']).sum().clamp(min=1)).sqrt().item()
                spin_log_f.write(f'{it+1},{spin_rms:.6g}\n')
                spin_log_f.flush()
                slip_text += f' spin {spin_rms:.3f} rad/s'
            if v3_contact_log_f is not None:
                anchor_cost = mean(stats['stance_anchor_cost'])
                anchor_penalty = mean(stats['stance_anchor_penalty'])
                phase_match = mean(stats['reference_contact_phase_match'])
                v3_contact_log_f.write(
                    f'{it+1},{anchor_cost:.8g},{anchor_penalty:.8g},{phase_match:.8g}\n'
                )
                v3_contact_log_f.flush()
                slip_text += f' anchor {anchor_cost:.3f} phase {phase_match:.3f}'
        print(f"it {it + 1} | {wall_h:.3f} h | wm {row[3]:.4f} e8 {row[4]:.4f} | pi {row[5]:.3f} v {row[6]:.4f} imag_r {row[7]:.3f} surv {row[9]:.3f} "
              f"| sim_r {row[10]:.3f} ep_len {row[11]:.1f} ep_ret {row[12]:.3f} term {term_frac:.2f} | {ips:.2f} it/s push {row[-1]:.3f}{group_text}{slip_text}", flush=True)  # fmt: skip
        if action_log_f is not None:
            action_log_f.write(
                f"{it+1},{mean(stats['action_saturation']):.8g},"
                f"{mean(stats['qdes_hard_clamp']):.8g},{mean(stats['qdes_rate']):.8g},"
                f"{mean(stats['qdes_error']):.8g}\n"
            )
            action_log_f.flush()
            torque_per_joint = torch.stack(stats['torque_saturation']).mean(0)
            torque_values = ','.join(f'{float(value):.8g}' for value in torque_per_joint)
            torque_log_f.write(
                f"{it+1},{float(torque_per_joint.mean()):.8g},{torque_values}\n"
            )
            torque_log_f.flush()
        if family_log_f is not None:
            for family, (samples, episodes, family_return) in env.family_metrics().items():
                family_log_f.write(
                    f"{it+1},{family},{samples},{episodes},{family_return:.8g}\n"
                )

            family_log_f.flush()
        instanttrack_log_f.write(
            f"{it+1},{mean(agg['instanttrack_match']):.8g},"
            f"{mean(agg['instanttrack_stillness']):.8g}\n"
        )
        instanttrack_log_f.flush()
        budgets = env.source_probabilities() if motion.bin_group is not None else torch.empty(0)
        curriculum_log_f.write(
            f"{it+1},{env.reset_noise_scale():.8g},{env.sensor_noise_scale():.8g},"
            f"{env.hard_mix():.8g}"
            + ''.join(f",{float(value):.8g}" for value in budgets) + '\n'
        )
        curriculum_log_f.flush()
        if tracking_entry_log_f is not None:
            entry_fraction, max_blend = env.tracking_entry_curriculum()
            tracking_entry_log_f.write(
                f"{it+1},{mean(stats['tracking_entry']):.8g},"
                f"{mean(stats['tracking_entry_q_error_rms']):.8g},{entry_fraction:.8g},{max_blend:.8g}\n"
            )
            tracking_entry_log_f.flush()
        stats = {k: [] for k in stats}
        agg = {k: [] for k in agg}
    if (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations or contact_abort or (args.runtime_x1 and it == 0) or ((args.resume_runtime_randomization or args.resume_x1_head_reward) and it == start_it):
        ck = {"wm": wm.state_dict(), "pi": pi.state_dict(), "critic": critic.state_dict(), "opt_wm": opt_wm.state_dict(),
              "opt_pi": opt_pi.state_dict(), "opt_v": opt_v.state_dict(), "iteration": it + 1,
              "wall_time": time.time() - t_start, "sim_steps": sim_steps, "args": vars(args),
              "robot": signature, "randomization": dr_cfg.to_dict(), "motion_files": motion.files,
              "motion_groups": motion.groups,
              "artifact_sha256": artifact_sha256,
              "reference_contact_contract": motion.contact_contract,
              "reward_config": asdict(reward_cfg), "task_migration": task_migration, "reset_config": reset_config,
              "motion_migration": motion_migration,
              "action_contract": (action_contract.metadata() if action_contract is not None
                                  else dict(limit=ACTION_LIMIT, version='shared-clip-v1')),
              "collection": collection_cfg,
              "tracking_entry_curriculum": {
                  "version": "stand_blend_v1", "start_iteration": 5_000,
                  "full_iteration": 40_000, "final_episode_fraction": .25,
                  "final_max_stand_blend": .60,
              },
              "sampler_state": env.sampler_state(),
              "pd_migration": pd_migration, "critic_update_start": critic_update_start,
              "policy_update_start": policy_update_start,
              "rng_state": {
                  "python": random.getstate(),
                  "numpy": np.random.get_state(),
                  "torch": torch.get_rng_state(),
                  "cuda": torch.cuda.get_rng_state_all(),
              },
              "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        if contact_cfg:
            ck.update(contact_config=asdict(contact_cfg),contact_stage=args.contact_stage,
                      contact_head=contact_head.state_dict(),opt_contact=opt_contact.state_dict(),
                      contact_updates=contact_updates,contact_iterations=contact_iterations,
                      contact_policy_updates=contact_policy_updates,contact_gate=contact_gate,
                      contact_actor_warm_start=contact_actor_warm_start,
                      contact_calibration=contact_calibration)
        path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
        torch.save(ck, path + ".tmp")
        os.replace(path + ".tmp", path)
        verified = torch.load(path, map_location='cpu', weights_only=False)
        if verified.get('iteration') != it + 1:
            raise RuntimeError('Numbered checkpoint failed schema verification')
        for required_key in ('wm', 'pi', 'critic', 'opt_wm', 'opt_pi', 'opt_v',
                             'sampler_state', 'rng_state', 'artifact_sha256'):
            if required_key not in verified:
                raise RuntimeError(f'Numbered checkpoint missing {required_key}')

        def assert_finite(value, field='checkpoint'):
            if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()):
                if not torch.isfinite(value).all():
                    raise RuntimeError(f'Non-finite tensor in {field}')
            elif isinstance(value, dict):
                for key, item in value.items():
                    assert_finite(item, f'{field}.{key}')
            elif isinstance(value, (tuple, list)):
                for index, item in enumerate(value):
                    assert_finite(item, f'{field}[{index}]')

        assert_finite(verified)
        last = os.path.join(args.log_dir, "last.pt")
        shutil.copyfile(path, last + ".tmp")
        os.replace(last + ".tmp", last)
    if contact_abort:
        print('Contact validation failed. Saved diagnostic checkpoint; no actor update for this iteration.',flush=True)
        break

log_f.close()
if slip_log_f is not None:
    slip_log_f.close()
collection_log.close()
if spin_log_f is not None:
    spin_log_f.close()
if v3_contact_log_f is not None:
    v3_contact_log_f.close()
if v31_calibration_log_f is not None:
    v31_calibration_log_f.close()

if tracking_entry_log_f is not None:
    tracking_entry_log_f.close()
if action_log_f is not None:
    action_log_f.close()
print(f"Peak torch GPU allocation: {torch.cuda.max_memory_allocated(dev) / 2**30:.2f} GiB", flush=True)
if contact_cfg and args.contact_stage == 'adapt' and contact_gate and not contact_gate['passed']:
    raise SystemExit(2)
