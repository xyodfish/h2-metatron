"""On-demand nominal/randomized policy rollout, cached for rewind (no training)."""
import numpy as np
import torch

from .env import TrackingSim
from .kinematics import Kinematics
from .mdp import MDP, OBS_DIM, RewardCfg
from .action_contract import AsymmetricTargetContract
from .motion import MotionLib, GOAL_FRAME_DIM
from src.algorithms.supermimic.networks import Policy
from .randomization import RandomizationCfg
from .robot_contract import EMBODIMENT, default_joint_pos_list, robot_signature
from .rotations import mat_to_quat
from src.algorithms.supermimic import networks


class PolicyReplay:
    def __init__(self, checkpoint, device='cuda:0', randomized=False, seed=0,
                 motion_files=None):
        if checkpoint.get('robot') != robot_signature():
            raise ValueError('Checkpoint robot/control configuration does not match replay model')
        if str(device).startswith('cuda') and not torch.cuda.is_available():
            raise ValueError('Policy replay requires CUDA in the BFM environment')
        torch.manual_seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        self.device = device
        self.randomized, self.seed = randomized, seed
        args = checkpoint['args']
        self.hist_len, self.goal_frames = args['hist'], args['goal_frames']
        networks.AMP_DTYPE = (
            torch.bfloat16
            if args.get('amp') == 'bf16' and str(device).startswith('cuda')
            else None
        )
        kin = Kinematics(device)
        self.motion = MotionLib(motion_files or checkpoint['motion_files'], kin, device,
                                root_z_offset=(0. if EMBODIMENT == 'h2'
                                               else args.get('motion_z_offset', 0.)),
                                infer_foot_contacts=args.get('infer_reference_contacts', False),
                                infer_velocity_aware_foot_contacts=args.get(
                                    'infer_velocity_aware_reference_contacts', False
                                ))
        saved_action = checkpoint.get('action_contract', {})
        action_contract = (
            AsymmetricTargetContract(saved_action['path'], device)
            if saved_action.get('version') == f'{EMBODIMENT}-asymmetric-bounded-target-v2'
            else None
        )
        if action_contract is not None and action_contract.sha256 != saved_action['sha256']:
            raise ValueError('V2 action bounds file differs from the checkpoint')

        mdp = MDP(kin, self.motion, torch.tensor(default_joint_pos_list(), device=device),
                  RewardCfg.from_dict(checkpoint.get('reward_config', {})), action_contract)
        self.mdp = mdp
        self.pi = Policy(OBS_DIM, GOAL_FRAME_DIM*self.goal_frames, hist=self.hist_len).to(device)
        self.pi.load_state_dict(checkpoint['pi'])
        self.pi.eval()
        self.env = TrackingSim(1, self.motion, mdp, device=device, eval_mode=True,
                               randomization=RandomizationCfg(**checkpoint['randomization']),
                               randomized_eval=randomized)
        self.terrain_quat = mat_to_quat(self.env.dr.rotation)[0].cpu().numpy()
        self.ids = torch.zeros(1, dtype=torch.long, device=device)

    @torch.no_grad()
    def reset(self, clip):
        self.env.done_eval[:] = False
        self.env.failed_eval[:] = False
        self.env.reset(self.ids, self.motion.clip_start[clip:clip+1].clone())
        self.history = None
        self.finished = self.failed = False
        self.frames = []
        self.push_forces = []
        self.nframes = int(self.motion.clip_len[clip])
        self._record()

    def _record(self, force=None):
        state = self.env.world_state()
        actual = torch.cat((state[0], mat_to_quat(state[1]), state[4]), -1)[0].cpu().numpy()
        f = self.env.f
        P = self.env.dr.rotation
        reference = torch.cat(((P @ self.motion.root_p[f].unsqueeze(-1)).squeeze(-1),
                               mat_to_quat(P @ self.motion.root_R[f]), self.motion.q[f]), -1)[0].cpu().numpy()
        if not np.isfinite(actual).all():
            raise RuntimeError('Non-finite policy replay pose')
        self.frames.append((actual, reference))
        self.push_forces.append(np.zeros(3) if force is None else force[0].cpu().numpy().copy())

    @torch.no_grad()
    def pose_at(self, frame):
        if not 0 <= frame < self.nframes:
            raise ValueError('Replay frame outside current clip')
        while len(self.frames) <= frame and not self.finished:
            obs = self.env.observation()
            self.history = (obs.unsqueeze(1).repeat(1, self.hist_len, 1) if self.history is None else
                            torch.cat((self.history[:, 1:], obs.unsqueeze(1)), 1))
            action = self.mdp.policy_action(
                self.pi(self.history, self.motion.goal(self.env.f, self.goal_frames))
            )
            out = self.env.step(action)
            if not torch.isfinite(out['r']).all():
                raise RuntimeError('Non-finite policy replay reward')
            self.finished = bool(self.env.done_eval[0])
            self.failed = bool(self.env.failed_eval[0])
            self._record(out['push_force_world'])
        return self.frames[min(frame, len(self.frames)-1)]


class H2TcnPolicyReplay(PolicyReplay):
    """Replay the model-free X1 H2-TCN checkpoint in its training simulator."""

    CONTRACT_VERSION = (
        "x1-h2-tcn-h2mdp-effective281500-v3-contact-warmup-"
        "fromzero-200k"
    )

    def __init__(self, checkpoint, device='cuda:0', randomized=False, seed=0,
                 motion_files=None):
        if checkpoint.get('contract_version') != self.CONTRACT_VERSION:
            raise ValueError('Checkpoint is not an X1 H2-TCN PPO checkpoint')

        if checkpoint.get('robot') != robot_signature():
            raise ValueError('Checkpoint robot/control configuration does not match replay model')

        if not torch.cuda.is_available():
            raise ValueError('Policy replay requires CUDA in the BFM environment')

        from rsl_rl.modules import EmpiricalNormalization
        from src.algorithms.supermimic.h2_tcn import (
            ACTOR_OBS_DIM,
            HISTORY_LENGTH,
            X1H2TcnActor,
            flatten_history_term_major,
        )
        from .action_contract import H2ReferenceResidualTargetContract

        torch.manual_seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        self.device = device
        self.randomized, self.seed = randomized, seed
        args = checkpoint['args']
        networks.AMP_DTYPE = (
            torch.bfloat16 if args.get('amp') == 'bf16' else None
        )
        kin = Kinematics(device)
        self.motion = MotionLib(
            motion_files or checkpoint['motion_files'],
            kin,
            device,
            root_z_offset=args.get('motion_z_offset', 0.),
            infer_foot_contacts=True,
        )
        reward_cfg = RewardCfg.from_dict(checkpoint.get('reward_config', {}))
        self.mdp = MDP(
            kin,
            self.motion,
            torch.tensor(default_joint_pos_list(), device=device),
            reward_cfg,
            None,
        )
        self.mdp.obs_noise[30:60] = 1.5
        randomization = RandomizationCfg(**checkpoint['randomization'])
        self.env = TrackingSim(
            1,
            self.motion,
            self.mdp,
            device=device,
            eval_mode=True,
            randomization=randomization,
            randomized_eval=randomized,
        )
        self.env.enable_h2_reference_target(max_delta=.12)
        self.env.enable_h2_termination(
            height_threshold=.18,
            turn_heading_threshold=1.,
            turn_yaw_rate_eps=.3,
            min_steps=25,
            joint_acc_limit=10_000.,
        )
        self.action_contract = H2ReferenceResidualTargetContract(device)

        def target_override(action, _frame):
            return self.action_contract.target_with_overflow(
                action, self.env.reference_target
            )

        self.env.target_override = target_override
        self.pi = X1H2TcnActor().to(device)
        self.pi.load_state_dict(checkpoint['actor'])
        self.pi.eval()
        self.actor_normalizer = EmpiricalNormalization(
            shape=[ACTOR_OBS_DIM], until=1.0e8
        ).to(device)
        self.actor_normalizer.load_state_dict(checkpoint['actor_normalizer'])
        self.actor_normalizer.eval()
        self.history_length = HISTORY_LENGTH
        self.flatten_history = flatten_history_term_major
        self.filter_alpha = 1. - np.exp(-2. * np.pi * 30. * .02)
        self.filtered_joint_velocity = torch.zeros(1, 30, device=device)
        self.terrain_quat = mat_to_quat(self.env.dr.rotation)[0].cpu().numpy()
        self.ids = torch.zeros(1, dtype=torch.long, device=device)

    @torch.no_grad()
    def reset(self, clip):
        self.env.done_eval[:] = False
        self.env.failed_eval[:] = False
        self.env.reset(self.ids, self.motion.clip_start[clip:clip + 1].clone())
        observation = self.env.observation()
        self.filtered_joint_velocity.copy_(observation[:, 30:60])
        observation[:, 30:60] = self.filtered_joint_velocity
        self.history = observation[:, None].expand(
            -1, self.history_length, -1
        ).clone()
        self.finished = self.failed = False
        self.frames = []
        self.push_forces = []
        self.nframes = int(self.motion.clip_len[clip])
        self._record()

    def _record(self, force=None):
        position, rotation, _, _, _, _ = self.env.world_state(load_side=False)
        physical_joint_pos = self.env.robot.data.joint_pos.clone()
        actual = torch.cat(
            (position, mat_to_quat(rotation), physical_joint_pos), dim=-1
        )[0].cpu().numpy()

        frame = self.env.f
        plane_rotation = self.env.dr.rotation
        reference_joint_pos = torch.zeros_like(physical_joint_pos)
        reference_joint_pos[:, self.env.policy_joint_ids] = self.motion.q[frame]
        reference = torch.cat(
            (
                (
                    plane_rotation
                    @ self.motion.root_p[frame].unsqueeze(-1)
                ).squeeze(-1),
                mat_to_quat(plane_rotation @ self.motion.root_R[frame]),
                reference_joint_pos,
            ),
            dim=-1,
        )[0].cpu().numpy()
        if not np.isfinite(actual).all():
            raise RuntimeError('Non-finite policy replay pose')

        self.frames.append((actual, reference))
        self.push_forces.append(
            np.zeros(3) if force is None else force[0].cpu().numpy().copy()
        )

    @torch.no_grad()
    def pose_at(self, frame):
        if not 0 <= frame < self.nframes:
            raise ValueError('Replay frame outside current clip')

        while len(self.frames) <= frame and not self.finished:
            reference = self.motion.h2_tcn_reference(
                self.env.f,
                self.env.default_q,
                self.env.reference_target,
            )
            actor_observation = torch.cat(
                (
                    self.history[:, -1],
                    reference,
                    self.flatten_history(self.history),
                ),
                dim=-1,
            )
            action = self.pi(self.actor_normalizer(actor_observation))
            out = self.env.step(action)
            self.finished = bool(self.env.done_eval[0])
            self.failed = bool(self.env.failed_eval[0])
            observation = self.env.observation()
            self.filtered_joint_velocity += self.filter_alpha * (
                observation[:, 30:60] - self.filtered_joint_velocity
            )
            observation[:, 30:60] = self.filtered_joint_velocity
            self.history = torch.cat(
                (self.history[:, 1:], observation[:, None]), dim=1
            )
            self._record(out['push_force_world'])

        return self.frames[min(frame, len(self.frames) - 1)]


def make_policy_replay(checkpoint, device='cuda:0', randomized=False, seed=0,
                       motion_files=None):
    """Dispatch checkpoint formats without changing the viewer interface."""
    replay_cls = (
        H2TcnPolicyReplay
        if checkpoint.get('contract_version') == H2TcnPolicyReplay.CONTRACT_VERSION
        else PolicyReplay
    )
    return replay_cls(
        checkpoint,
        device,
        randomized=randomized,
        seed=seed,
        motion_files=motion_files,
    )
