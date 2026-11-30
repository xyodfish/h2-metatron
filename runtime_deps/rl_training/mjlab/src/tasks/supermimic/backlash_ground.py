"""Frozen X1 V3 knee-backlash and explicit ground-contact contract."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import torch

from .randomization import FRICTION, MU
from .robot import (
    BACKLASH_JOINT_NAMES,
    CAPSULE7_FOOT_GEOM_NAMES,
    JOINT_NAMES,
    LOAD_TENDON_NAMES,
    source_model,
)


FOOT_GEOM_NAMES = tuple(
    f'{side}_{kind}_{index}_collision'
    for side in ('left', 'right')
    for kind, count in (('toe', 3), ('sole', 8))
    for index in range(1, count + 1)
)
PAIR_NAMES = tuple(f'ground__{name}' for name in FOOT_GEOM_NAMES)
CAPSULE7_PAIR_NAMES = tuple(
    f'ground__{name}' for name in CAPSULE7_FOOT_GEOM_NAMES
)


@dataclass(frozen=True)
class BacklashGroundCfg:
    enabled: bool = True
    total_width_deg_range: tuple[float, float] = (5., 11.)
    ground_scale_range: tuple[float, float] = (.1, 1.)


def add_explicit_ground_pairs(
    spec: mujoco.MjSpec,
    *,
    ground_geom: str = 'ground',
    robot_prefix: str = 'robot/',
    foot_geom_names: tuple[str, ...] = FOOT_GEOM_NAMES,
) -> None:
    """Add one authoritative ground pair for every toe/sole primitive."""
    for geom_name in foot_geom_names:
        spec.add_pair(
            name=f'ground__{geom_name}',
            geomname1=ground_geom,
            geomname2=f'{robot_prefix}{geom_name}',
            condim=3,
            solref=(.02, 1.),
            solimp=(.9, .95, .001, .5, 2.),
            friction=(1., 1., .005, .0001, .0001),
            margin=0.,
            gap=0.,
        )


def add_x1_manager_ground_pairs(spec: mujoco.MjSpec) -> None:
    """Attach X1 foot pairs to the manager scene's flat terrain geom."""
    add_explicit_ground_pairs(spec, ground_geom='terrain')


def add_x1_manager_capsule7_ground_pairs(spec: mujoco.MjSpec) -> None:
    """Attach the fitted seven-capsule X1 feet to manager flat terrain."""
    add_explicit_ground_pairs(
        spec,
        ground_geom='terrain',
        foot_geom_names=CAPSULE7_FOOT_GEOM_NAMES,
    )


def ground_time_constant(scale: torch.Tensor) -> torch.Tensor:
    return .02 / torch.sqrt(scale)


class BacklashGroundRandomizer:
    """Per-reset gap width/contact softness with startup-lifetime friction."""

    def __init__(self, sim, robot, domain_randomizer, cfg: BacklashGroundCfg):
        self.sim = sim
        self.robot = robot
        self.domain_randomizer = domain_randomizer
        self.cfg = cfg
        self.gap_joint_ids = torch.tensor(
            [sim.mj_model.joint(f'robot/{name}').id for name in BACKLASH_JOINT_NAMES],
            dtype=torch.long,
            device=sim.device,
        )
        self.pair_ids = torch.tensor(
            [sim.mj_model.pair(name).id for name in PAIR_NAMES],
            dtype=torch.long,
            device=sim.device,
        )
        self.tendon_ids = torch.tensor(
            [sim.mj_model.tendon(f'robot/{name}').id for name in LOAD_TENDON_NAMES],
            dtype=torch.long,
            device=sim.device,
        )
        self.knee_policy_indices = torch.tensor(
            [JOINT_NAMES.index('left_knee'), JOINT_NAMES.index('right_knee')],
            dtype=torch.long,
            device=sim.device,
        )
        sim.expand_model_fields((
            'jnt_range',
            'pair_solref',
            'pair_friction',
            'tendon_damping',
            'tendon_frictionloss',
        ))
        self.width_deg = torch.full((sim.num_envs, 2), 5., device=sim.device)
        self.ground_scale = torch.ones(sim.num_envs, device=sim.device)
        self._sample(torch.arange(sim.num_envs, device=sim.device))
        self.sync(torch.arange(sim.num_envs, device=sim.device))

    @property
    def context(self) -> torch.Tensor:
        return torch.cat((self.width_deg, self.ground_scale[:, None]), dim=-1)

    def _sample(self, env_ids: torch.Tensor) -> None:
        if not self.cfg.enabled:
            self.width_deg[env_ids] = 5.
            self.ground_scale[env_ids] = 1.
            return

        self.width_deg[env_ids] = torch.empty(
            len(env_ids), 2, device=self.sim.device
        ).uniform_(*self.cfg.total_width_deg_range)
        self.ground_scale[env_ids] = torch.empty(
            len(env_ids), device=self.sim.device
        ).uniform_(*self.cfg.ground_scale_range)

    def reset(self, env_ids: torch.Tensor) -> None:
        self._sample(env_ids)
        self.sync(env_ids)

    def sync(self, env_ids: torch.Tensor) -> None:
        model = self.sim.model
        half_width = self.width_deg[env_ids] * (math.pi / 360.)
        model.jnt_range[env_ids[:, None], self.gap_joint_ids] = torch.stack(
            (-half_width, half_width), dim=-1
        )
        time_constant = ground_time_constant(self.ground_scale[env_ids])
        solref = torch.stack((time_constant, torch.ones_like(time_constant)), dim=-1)
        model.pair_solref[env_ids[:, None], self.pair_ids] = solref[:, None, :]
        mu = self.domain_randomizer.xi[env_ids, MU]
        friction = model.pair_friction[env_ids[:, None], self.pair_ids]
        friction[..., :2] = mu[:, None, None]
        model.pair_friction[env_ids[:, None], self.pair_ids] = friction

        source = source_model()
        base_damping = torch.tensor(
            [source.dof_damping[source.joint(name).dofadr[0]]
             for name in ('left_knee', 'right_knee')],
            device=self.sim.device,
            dtype=model.tendon_damping.dtype,
        )
        base_friction = torch.tensor(
            [source.dof_frictionloss[source.joint(name).dofadr[0]]
             for name in ('left_knee', 'right_knee')],
            device=self.sim.device,
            dtype=model.tendon_frictionloss.dtype,
        )
        factors = self.domain_randomizer.xi[env_ids][:, FRICTION][:, self.knee_policy_indices]
        model.tendon_damping[env_ids[:, None], self.tendon_ids] = base_damping * factors
        model.tendon_frictionloss[env_ids[:, None], self.tendon_ids] = base_friction * factors
