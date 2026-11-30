"""Reachable hand commands with matched whole-body references for the H2 teacher."""
import torch


STANCE = "field_mocap/stand_drink002_chr01_gmr_online_qp/s0_c0"


def append_held_hand_clips(motion, kin, joint_names, angles):
    """Append standing reaches, retaining the original motion and its alignment."""
    source, = [i for i, name in enumerate(motion.names) if name.endswith(STANCE)]
    frame = motion.clip_start[source]
    device = motion.q.device
    duration = 180
    time = torch.arange(duration, device=device) * .02
    u = ((time - .20) / .8).clamp(0, 1)
    phase = u.square() * (3 - 2 * u)
    rate = 6 * u * (1-u) / .8
    variations = [(side, angle) for side in ("left", "right") for angle in angles]
    count = len(variations)
    q = motion.q[frame].expand(count, duration, -1).clone()
    qd = torch.zeros_like(q)
    names = []
    for i, (side, angle) in enumerate(variations):
        joint = joint_names.index(f"{side}_shoulder_pitch_joint")
        q[i, :, joint] += angle * phase
        qd[i, :, joint] = angle * rate
        names.append(f"metatron_hold/{side}_{angle:+.2f}")
    q, qd = q.flatten(0, 1), qd.flatten(0, 1)
    length = len(q)
    p = motion.root_p[frame].expand(length, -1)
    rotation = motion.root_R[frame].expand(length, -1, -1)
    zero = torch.zeros_like(p)
    bp, br, bv, bw = kin.forward(p, rotation, zero, zero, q, qd)
    lengths = motion.clip_len.new_full((count,), duration)
    indices = torch.arange(count, device=device) + len(motion.names)
    starts = torch.arange(count, device=device) * duration + motion.num_frames
    # The curriculum owns a separate bin for each supplemental clip. Original
    # bin indices remain stable for the frozen teacher's sampler checkpoint.
    bins = torch.arange(count, device=device) + motion.num_bins
    append = dict(root_p=p, root_R=rotation, root_v=zero, root_w=zero, q=q, qd=qd,
                  body_p=bp, body_R=br, body_v=bv, body_w=bw, root_gz=rotation[:, 2, 2],
                  foot_contacts=motion.foot_contacts[frame].expand(length, -1),
                  root_v_local=zero, root_w_local=zero, clip_len=lengths,
                  clip_start=starts, clip_end=starts+duration-1,
                  clip_id=indices.repeat_interleave(duration), frame_bin=bins.repeat_interleave(duration),
                  bin_clip=indices, bin_start=starts)
    if motion.bin_group is not None:
        append["bin_group"] = motion.bin_group[motion.frame_bin[frame]].expand(count)
        motion.groups.extend([motion.groups[source]] * count)
    if motion.root_z_offsets is not None:
        append["root_z_offsets"] = motion.root_z_offsets[source].expand(count)
    motion.num_bins += count
    for key, values in append.items():
        setattr(motion, key, torch.cat((getattr(motion, key), values)))
    motion.names = list(motion.names) + names
    motion.num_frames += length
    return indices


def correct_held_wrists(runtime, state, raw, indices):
    """Privileged wrist position feedback on the two arm chains of standing reaches."""
    kin = runtime.kinematics
    bounds = runtime.action_contract
    subset = tuple(value[indices] for value in state[:6])
    pos, rot, _, _ = kin.forward(*subset, all_bodies=True)
    frames = runtime.env.f[indices]
    goal = runtime.motion.body_p[frames][:, runtime.conditionable_indices[1:3]]
    eye = torch.eye(3, device=raw.device)
    for side, name in enumerate(("left_wrist_yaw_link", "right_wrist_yaw_link")):
        tip = kin.body_names.index(name)
        chain = kin.rotation_chain(name)
        shoulder = kin.body_names.index(name.replace("wrist_yaw", "shoulder_pitch"))
        links = list(chain[chain.index(shoulder):])
        links = [link for link in links if kin.joint_idx[link] >= 0 and link != tip]
        joints = [kin.joint_idx[link] for link in links]
        axis = (rot[:, links] @ kin.axes[links, :, None]).squeeze(-1)
        jacobian = torch.cross(axis, pos[:, tip, None] - pos[:, links], dim=-1).mT
        error = goal[:, side] - pos[:, tip]
        delta = jacobian.mT @ torch.linalg.solve(jacobian @ jacobian.mT + .005 * eye, error.unsqueeze(-1))
        calibration = runtime.env.xi[indices, runtime.calibration_index][:, joints]
        command = subset[4][:, joints] + delta.squeeze(-1).clamp(-.25, .25) - calibration - bounds.default[joints]
        span = torch.where(command >= 0, bounds.positive_span[joints], bounds.negative_span[joints])
        raw[indices[:, None], joints] = bounds.temperature * (command / span.clamp_min(1e-6)).clamp(-.98, .98).atanh()
    return raw
