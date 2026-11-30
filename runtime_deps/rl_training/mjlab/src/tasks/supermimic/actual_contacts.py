# Physical label reader shared by actual-contact training and independent evaluation.
"""Solved foot-ground contacts, independent of reference contact labels.

Velocity is J_contact(q_at_solve) @ qvel_after_integration. This uses the
contact configuration and integrated velocity of the same physics substep;
it does not use stale cvel or mix current FK positions with old contact points.
Call after EACH 5ms step to retain brief contacts inside a 20ms control period.
"""
from __future__ import annotations

import re

import torch


def normal_forces(force, world, addresses, dimensions, *, pyramidal):
    """Decode normal force using MuJoCo's cone convention, not positive tangents."""
    first = addresses[:, 0].long()
    if pyramidal:
        offset = torch.arange(addresses.shape[1], device=force.device)
        count = torch.where(dimensions == 1, 1, 2 * (dimensions - 1))
        adr = first[:, None] + offset
        valid = (first[:, None] >= 0) & (offset < count[:, None]) & (adr < force.shape[1])
        values = force[world.long()[:, None], adr.clamp(0, force.shape[1] - 1)]
        normal = torch.where(valid, values, 0.).sum(-1)
    else:
        normal = torch.where(first >= 0, force[world.long(), first.clamp(0, force.shape[1] - 1)], 0.)
    return normal.clamp(min=0.)


def aggregate_support(normal, group, *, num_envs, threshold=1.):
    """Threshold the TOTAL foot load, so several small contacts are not dropped."""
    load = normal.new_zeros(num_envs * 2).scatter_add_(0, group.long(), normal.clamp(min=0.))
    load = load.reshape(num_envs, 2)
    return {'normal_load': load, 'support': load > threshold}


def point_velocity(spatial, point, root_com):
    return spatial[..., 3:] + torch.cross(spatial[..., :3], point - root_com, dim=-1)


class ActualFootContacts:
    """GPU-only reader for fixed-ground H2/X1 foot contact geoms.

    Returned arrays have contact-capacity size; ``valid`` masks unused entries.
    No .numpy(), .item(), or CPU contact-count synchronization in the hot path.
    """
    def __init__(self, sim, ground_id, terrain_rotation):
        import warp as wp
        import mujoco

        self.sim, self.rotation = sim, terrain_rotation
        model = sim.mj_model
        self.ground = ground_id
        if model.geom_type[ground_id] != mujoco.mjtGeom.mjGEOM_PLANE:
            raise ValueError('ActualFootContacts requires the fixed ground plane')

        foot_geoms = []
        for side in ('left', 'right'):
            pattern = re.compile(
                rf'{side}_(?:foot_merged|foot\d+|sole_\d+|toe_\d+)_collision$'
            )
            ids = [g for g in range(model.ngeom)
                   if pattern.fullmatch(model.geom(g).name.rsplit('/', 1)[-1])]
            if not ids:
                raise ValueError(f'No {side} foot contact geoms in the compiled robot model')

            foot_geoms.append(ids)

        self.geom_ids = [ids[0] for ids in foot_geoms]
        geom_to_foot = torch.full((model.ngeom,), -1, device=sim.device, dtype=torch.long)
        for foot, ids in enumerate(foot_geoms):
            geom_to_foot[torch.tensor(ids, device=sim.device)] = foot

        contact_body_ids = sorted({int(model.geom_bodyid[g]) for ids in foot_geoms for g in ids})
        body_slot = {body_id: slot for slot, body_id in enumerate(contact_body_ids)}
        geom_to_body_slot = torch.zeros(model.ngeom, device=sim.device, dtype=torch.long)
        for ids in foot_geoms:
            for geom_id in ids:
                geom_to_body_slot[geom_id] = body_slot[int(model.geom_bodyid[geom_id])]

        self.geom_to_foot = geom_to_foot
        self.geom_body = torch.tensor(model.geom_bodyid.copy(), device=sim.device, dtype=torch.long)
        self.geom_to_body_slot = geom_to_body_slot
        body_ids = contact_body_ids
        self.body_ids = torch.tensor(body_ids, device=sim.device, dtype=torch.long)
        self.root_ids = torch.tensor(model.body_rootid[body_ids].copy(), device=sim.device, dtype=torch.long)
        # MJWarp pads the ancestor mask to nv_pad, but cdof/qvel use nv.
        self.ancestor = wp.to_torch(sim.wp_model.body_isdofancestor)[body_ids, :model.nv].float()
        self.pyramidal = int(model.opt.cone) == int(mujoco.mjtCone.mjCONE_PYRAMIDAL)
        d = sim.wp_data
        self.geom = wp.to_torch(d.contact.geom)
        self.world = wp.to_torch(d.contact.worldid)
        self.pos = wp.to_torch(d.contact.pos)
        self.addresses = wp.to_torch(d.contact.efc_address)
        self.dimensions = wp.to_torch(d.contact.dim)
        self.count = wp.to_torch(d.nacon)
        self.force = wp.to_torch(d.efc.force)
        self.cdof = wp.to_torch(d.cdof)
        self.qvel = wp.to_torch(d.qvel)
        self.com = wp.to_torch(d.subtree_com)
        self.body_pos = wp.to_torch(d.xpos)
        self.body_rot = wp.to_torch(d.xmat)
        self.slots = torch.arange(self.geom.shape[0], device=sim.device)

    @torch.no_grad()
    def read(self):
        g0, g1 = self.geom.unbind(-1)
        other = torch.where(g0 == self.ground, g1, g0)
        safe_other = other.clamp(0, len(self.geom_to_foot) - 1).long()
        mapped_foot = self.geom_to_foot[safe_other]
        slot_valid = self.slots < self.count[0]
        world = torch.where(slot_valid, self.world, 0).long().clamp(0, self.sim.num_envs - 1)
        normal_all = torch.where(
            slot_valid,
            normal_forces(
                self.force,
                world,
                self.addresses,
                self.dimensions,
                pyramidal=self.pyramidal,
            ),
            0.,
        )
        ground_contact = (g0 == self.ground) | (g1 == self.ground)
        valid = slot_valid & ground_contact & (mapped_foot >= 0)
        foot = torch.where(valid, mapped_foot, 0).long()
        body_slot = torch.where(valid, self.geom_to_body_slot[safe_other], 0)
        group = 2 * world + foot
        normal = torch.where(valid, normal_all, 0.)
        # Same Jacobian decomposition as mujoco_warp.support.jac_dof.
        spatial = torch.einsum('ndk,nd,bd->nbk', self.cdof, self.qvel, self.ancestor)
        centres = self.com[:, self.root_ids]
        velocity = point_velocity(spatial[world, body_slot], self.pos, centres[world, body_slot])
        Pt = self.rotation[world].transpose(-1, -2)
        velocity_plane = (Pt @ velocity.unsqueeze(-1)).squeeze(-1)
        pos_plane = (Pt @ self.pos.unsqueeze(-1)).squeeze(-1)
        angular_plane = (Pt @ spatial[world, body_slot, :3].unsqueeze(-1)).squeeze(-1)
        bid = self.body_ids[body_slot]
        local_point = (self.body_rot[world, bid].transpose(-1, -2)
                       @ (self.pos - self.body_pos[world, bid]).unsqueeze(-1)).squeeze(-1)
        support = aggregate_support(normal, group, num_envs=self.sim.num_envs)
        valid = valid & support['support'].flatten()[group] & (normal > 0.)
        safe_g0 = g0.clamp(0, len(self.geom_body) - 1).long()
        safe_g1 = g1.clamp(0, len(self.geom_body) - 1).long()
        body0 = self.geom_body[safe_g0]
        body1 = self.geom_body[safe_g1]
        self_collision = slot_valid & ~ground_contact & (body0 > 0) & (body1 > 0) & (body0 != body1)
        nonfoot_ground = slot_valid & ground_contact & (mapped_foot < 0) & (self.geom_body[safe_other] > 0)

        def threshold_hit(mask, threshold):
            counts = normal_all.new_zeros(self.sim.num_envs)
            counts.scatter_add_(0, world, (mask & (normal_all > threshold)).to(normal_all.dtype))
            return counts > 0

        return dict(world=world, foot=foot, group=group, valid=valid,
                    local_point=torch.where(valid[:, None], local_point, 0.),
                    normal_force=torch.where(valid, normal, 0.),
                    position_plane=torch.where(valid[:, None], pos_plane, 0.),
                    velocity_plane=torch.where(valid[:, None], velocity_plane, 0.),
                    angular_plane=torch.where(valid[:, None], angular_plane, 0.),
                    self_collision_40=threshold_hit(self_collision, 40.),
                    nonfoot_ground_10=threshold_hit(nonfoot_ground, 10.),
                    nonfoot_ground_40=threshold_hit(nonfoot_ground, 40.),
                    **support)
