"""Restore V5 randomization on Runtime geometry without explicit contact pairs."""

import math

import torch

from .randomization import MU, ALIGNED_DR, GROUND_SCALE


class RuntimeGroundRandomizer:
    def __init__(self, domain):
        self.domain = domain
        self.sim = domain.sim
        self.gap_ids = torch.tensor([
            self.sim.mj_model.joint(f'robot/{side}_knee__backlash_gap').id
            for side in ('left', 'right')
        ], device=self.sim.device)
        self.contact_ids = torch.cat((domain.foot_geom_ids, torch.tensor(
            [domain.ground_id], device=self.sim.device)))
        self.width_deg = torch.empty((self.sim.num_envs, 2), device=self.sim.device)
        self.ground_scale = torch.empty(self.sim.num_envs, device=self.sim.device)
        self.reset(torch.arange(self.sim.num_envs, device=self.sim.device))

    def reset(self, ids):
        if ALIGNED_DR:
            self.width_deg[ids] = 2.
            self.domain.xi[ids, GROUND_SCALE] = torch.empty(len(ids), device=self.sim.device).uniform_(.6, 1.)
            self.ground_scale[ids] = self.domain.xi[ids, GROUND_SCALE]
            self.sync(ids)
            return
        self.width_deg[ids] = torch.empty((len(ids), 2), device=self.sim.device).uniform_(5., 11.)
        self.ground_scale[ids] = torch.empty(len(ids), device=self.sim.device).uniform_(.1, 1.)
        self.sync(ids)

    def sync(self, ids):
        model = self.sim.model
        if ALIGNED_DR:
            self.ground_scale[ids] = self.domain.xi[ids, GROUND_SCALE]
        half = self.width_deg[ids] * (math.pi / 360.)
        model.jnt_range[ids[:, None], self.gap_ids] = torch.stack((-half, half), -1)
        solref = torch.stack((.02 / self.ground_scale[ids].sqrt(),
                              torch.ones_like(self.ground_scale[ids])), -1)
        model.geom_solref[ids[:, None], self.contact_ids] = solref[:, None, :]
        # Both sides get the same draw: max(foot_mu, ground_mu) must not erase low mu.
        # Restore V5's all-geometry sliding-friction scope, including body contacts.
        model.geom_friction[ids, :, 0] = self.domain.xi[ids, MU, None]
