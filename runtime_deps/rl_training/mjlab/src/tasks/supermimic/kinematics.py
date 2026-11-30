"""Differentiable X1 link poses/velocities from MJCF, including fixed links."""
import mujoco
import numpy as np
import torch
from .robot_contract import JOINT_NAMES, MJCF_PATH, TRACKED_BODIES
from .rotations import axis_angle_to_mat, quat_to_mat


class Kinematics:
    def __init__(self, device, tracked=TRACKED_BODIES):
        m = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
        self.device = device
        self.body_names = [m.body(b).name for b in range(1, m.nbody)]
        self.parent = [int(m.body_parentid[b]) - 1 for b in range(1, m.nbody)]
        self.joint_idx, axes = [], []
        for b in range(1, m.nbody):
            if not m.body_jntnum[b]:
                self.joint_idx.append(-1); axes.append(np.zeros(3)); continue
            jid = m.body_jntadr[b]
            if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                self.joint_idx.append(-1)
            else:
                if m.body_jntnum[b] != 1 or np.any(m.jnt_pos[jid]):
                    raise ValueError('SuperMimic FK expects one origin-centered hinge per moving link')
                self.joint_idx.append(JOINT_NAMES.index(m.joint(jid).name))
            axes.append(m.jnt_axis[jid].copy())
        self.axes = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        self.off_p = torch.tensor(m.body_pos[1:].copy(), dtype=torch.float32, device=device)
        self.off_R = quat_to_mat(torch.tensor(m.body_quat[1:].copy(), dtype=torch.float32, device=device))
        self.tracked_idx = [self.body_names.index(n) for n in tracked]
        self.num_bodies = len(self.body_names)
        limits = np.array([m.joint(n).range for n in JOINT_NAMES])
        self.q_lo = torch.tensor(limits[:, 0], dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(limits[:, 1], dtype=torch.float32, device=device)

    def forward(self, p, R, v, w, q, qd, all_bodies=False):
        P, Rs, V, W = [], [], [], []
        for i, par in enumerate(self.parent):
            if par < 0:
                P.append(p); Rs.append(R); V.append(v); W.append(w); continue
            j = self.joint_idx[i]
            Rp = Rs[par]
            pi = P[par] + (Rp @ self.off_p[i].to(p.dtype).unsqueeze(-1)).squeeze(-1)
            Roff = Rp @ self.off_R[i].to(R.dtype)
            vi = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
            if j >= 0:
                Ri = Roff @ axis_angle_to_mat(self.axes[i], q[..., j])
                axis = (Roff @ self.axes[i].to(R.dtype).unsqueeze(-1)).squeeze(-1)
                wi = W[par] + axis * qd[..., j:j+1]
            else:
                Ri, wi = Roff, W[par]
            P.append(pi); Rs.append(Ri); V.append(vi); W.append(wi)
        idx = range(self.num_bodies) if all_bodies else self.tracked_idx
        return (torch.stack([P[i] for i in idx], -2), torch.stack([Rs[i] for i in idx], -3),
                torch.stack([V[i] for i in idx], -2), torch.stack([W[i] for i in idx], -2))

    def rotation_chain(self, body_name):
        chain = []
        index = self.body_names.index(body_name)
        while self.parent[index] >= 0:
            chain.append(index)
            index = self.parent[index]

        return tuple(reversed(chain))

    def body_rotation(self, root_rotation, q, chain):
        rotation = root_rotation
        for index in chain:
            rotation = rotation @ self.off_R[index].to(root_rotation.dtype)
            joint = self.joint_idx[index]
            if joint >= 0:
                rotation = rotation @ axis_angle_to_mat(self.axes[index], q[..., joint])

        return rotation
