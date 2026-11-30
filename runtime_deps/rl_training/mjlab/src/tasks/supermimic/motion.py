"""Reference motion library: X1 NPZ references resampled to 50 Hz, with FK of tracked bodies."""

from __future__ import annotations

from pathlib import Path
import json
import os

import numpy as np
import torch

from .kinematics import Kinematics
from .paths import resolve_motion_path
from .robot_contract import JOINT_NAMES, NUM_J
from .rotations import mat_to_6d, quat_slerp, quat_to_mat, so3_log, yaw_mat

CONTROL_DT = 0.02
GOAL_FRAME_DIM = 15 + 2 * NUM_J
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling


class MotionLib:
    def __init__(self, files: list[str], kin: Kinematics, device: str, src_fps: float = 30.0,
                 root_z_offset: float = 0., groups: list[str] | None = None,
                 infer_foot_contacts: bool = False,
                 infer_velocity_aware_foot_contacts: bool = False,
                 root_z_offsets: np.ndarray | None = None):
        if infer_foot_contacts and infer_velocity_aware_foot_contacts:
            raise ValueError("Reference contact inference modes are mutually exclusive")

        if not np.isfinite(root_z_offset):
            raise ValueError('root_z_offset must be finite')
        if not files:
            raise ValueError("No matching X1 motion NPZ files")
        files = [resolve_motion_path(f) for f in files]
        missing = [path for path in files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Motion file missing: {missing[0]}; set XEE_SUPERMIMIC_DATASET_ROOT "
                "when xee-motion is mounted elsewhere"
            )
        packed = len(files) == 1 and _is_packed_motion(files[0])
        self.files = [str(path) for path in files]
        if not packed and groups is not None and len(groups) != len(files):
            raise ValueError("Motion group metadata must match the file list")

        if packed:
            with np.load(files[0], allow_pickle=False) as data:
                packed_count = len(data["lengths"])
            if groups is not None and len(groups) != packed_count:
                raise ValueError("Packed motion group metadata must match clip count")
        self.groups = list(groups) if groups is not None else None
        self.device = device
        self.names = [os.path.splitext(os.path.basename(f))[0] for f in files]
        ps, qs, js = [], [], []
        lens, contacts, contact_available = [], [], []
        packed_contact_contract = None
        if packed:
            with np.load(files[0], allow_pickle=False) as data:
                names = tuple(str(value) for value in data["joint_names"].tolist())
                if names != JOINT_NAMES:
                    raise ValueError("Packed joint_names do not match the selected robot")
                if float(data["fps"]) != 1.0 / CONTROL_DT:
                    raise ValueError("Packed motion must be 50 Hz")
                lengths = np.asarray(data["lengths"], dtype=np.int64)
                if np.any(lengths < 2) or np.any(lengths > data["q"].shape[1]):
                    raise ValueError("Packed lengths contain invalid or padding frames")
                self.names = [str(value) for value in data["clip_names"].tolist()]
                packed_root_pos = np.asarray(data["root_pos"])
                packed_root_quat = np.asarray(data["root_quat"])
                packed_joint_pos = np.asarray(data["q"])
                packed_contacts = None
                if "foot_contacts" in data:
                    packed_contacts = np.asarray(data["foot_contacts"])
                    expected_shape = (*packed_joint_pos.shape[:2], 2)
                    if packed_contacts.shape != expected_shape:
                        raise ValueError(
                            "Packed foot_contacts must have shape "
                            f"{expected_shape}, got {packed_contacts.shape}"
                        )
                    if not np.isin(packed_contacts, [0, 1]).all():
                        raise ValueError("Packed foot_contacts must be binary")

                    if "foot_contact_contract_json" in data:
                        packed_contact_contract = json.loads(
                            str(data["foot_contact_contract_json"].item())
                        )

                for clip, length in enumerate(lengths):
                    length = int(length)
                    ps.append(torch.tensor(packed_root_pos[clip, :length], dtype=torch.float32))
                    qs.append(torch.tensor(packed_root_quat[clip, :length], dtype=torch.float32))
                    js.append(torch.tensor(packed_joint_pos[clip, :length], dtype=torch.float32))
                    lens.append(length)
                    contacts.append(
                        torch.tensor(
                            packed_contacts[clip, :length], dtype=torch.bool
                        )
                        if packed_contacts is not None
                        else torch.zeros(length, 2, dtype=torch.bool)
                    )
                    contact_available.append(packed_contacts is not None)
        for f in [] if packed else files:
            with np.load(f, allow_pickle=False) as data:
                names = data['qpos_names'].tolist()
                expected = ['root_tx', 'root_ty', 'root_tz', 'root_qw', 'root_qx', 'root_qy', 'root_qz'] + list(JOINT_NAMES)
                if len(names) != len(set(names)) or set(names) != set(expected):
                    raise ValueError(f'{f}: qpos_names must match the selected robot contract')
                raw = torch.tensor(data['qpos'][:, [names.index(n) for n in expected]], dtype=torch.float32)
                src_fps = float(data['fps'])
                keys = ('left_foot_contact', 'right_foot_contact')
                present = all(k in data for k in keys)
                if any(k in data for k in keys) and not present:
                    raise ValueError(f'{f}: both foot contact arrays are required')
                raw_contacts = None
                if present:
                    values = [data[k] for k in keys]
                    if any(v.shape != (len(raw),) or not np.isin(v, [0, 1]).all() for v in values):
                        raise ValueError(f'{f}: invalid foot contact array')
                    raw_contacts = torch.tensor(np.stack(values, -1), dtype=torch.bool)
            if raw.ndim != 2 or len(raw) < 2 or not torch.isfinite(raw).all() or not np.isfinite(src_fps) or src_fps <= 0:
                raise ValueError(f'{f}: invalid qpos or fps')
            p, quat, j = raw[:, :3], raw[:, 3:7], raw[:, 7:]
            if torch.any(quat.norm(dim=-1) < 1e-6):
                raise ValueError(f'{f}: zero reference quaternion')
            # resample to 50 Hz
            T_src = raw.shape[0]
            dur = (T_src - 1) / src_fps
            n = int(np.floor(dur / CONTROL_DT)) + 1
            t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * src_fps
            contacts.append(raw_contacts[t.round().long().clamp(max=T_src - 1)] if present
                            else torch.zeros(n, 2, dtype=torch.bool))
            contact_available.append(present)
            i0 = torch.clamp(t.floor().long(), max=T_src - 2)
            a = (t - i0.float()).clamp(0, 1)
            p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
            j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
            quat = quat_slerp(quat[i0], quat[i0 + 1], a)
            ps.append(p), qs.append(quat), js.append(j)
            lens.append(n)
        self.clip_len = torch.tensor(lens, device=device)
        self.clip_start = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), torch.tensor(lens[:-1], dtype=torch.long))), 0).to(device)  # dtype: one clip gives an empty (float) tensor
        self.clip_end = self.clip_start + self.clip_len - 1  # last valid frame (inclusive)
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]).to(device)

        root_p, root_R, root_v, root_w, jq, jqd = [], [], [], [], [], []
        for p, quat, j in zip(ps, qs, js):
            R = quat_to_mat(quat)
            v = _gradient(p, CONTROL_DT)
            qd = _gradient(j, CONTROL_DT)
            # angular velocity (world) by central differences of rotations
            w = torch.zeros_like(p)
            w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
            w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
            w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
            root_p.append(p), root_R.append(R), root_v.append(v), root_w.append(w), jq.append(j), jqd.append(qd)
        cat = lambda xs: torch.cat(xs).to(device)  # noqa: E731
        self.root_p, self.root_R, self.root_v, self.root_w = cat(root_p), cat(root_R), cat(root_v), cat(root_w)
        # Constant translation preserves all recorded velocities and jump shapes.
        if root_z_offsets is not None:
            offsets = torch.as_tensor(root_z_offsets, dtype=self.root_p.dtype, device=device)
            if offsets.shape != (len(lens),) or not torch.isfinite(offsets).all():
                raise ValueError("root_z_offsets must contain one finite value per clip")
            self.root_p[:, 2] += offsets[self.clip_id]
            self.root_z_offset = None
            self.root_z_offsets = offsets
        else:
            self.root_p[:, 2] += root_z_offset
            self.root_z_offset = root_z_offset
            self.root_z_offsets = None
        self.q, self.qd = cat(jq), cat(jqd)
        self.foot_contacts = torch.cat(contacts).to(device)
        self.has_foot_contacts = all(contact_available)
        with torch.no_grad():
            bp, bR, bv, bw = [], [], [], []
            for s in range(0, self.num_frames, 65536):
                e = min(s + 65536, self.num_frames)
                out = kin.forward(self.root_p[s:e], self.root_R[s:e], self.root_v[s:e], self.root_w[s:e], self.q[s:e], self.qd[s:e])
                bp.append(out[0]), bR.append(out[1]), bv.append(out[2]), bw.append(out[3])
            self.body_p, self.body_R, self.body_v, self.body_w = torch.cat(bp), torch.cat(bR), torch.cat(bv), torch.cat(bw)
        if infer_velocity_aware_foot_contacts:
            self.foot_contacts = _infer_velocity_aware_foot_contacts(self, kin)
            self.has_foot_contacts = True
            self.contact_contract = {
                'source': 'packed-velocity-aware-foot-sites-v1',
                'foot_sites': ['left_foot', 'right_foot'],
                'fps': 50.,
                'floor': 'per-clip p05 of both foot-site heights',
                'causal_velocity_window_frames': 3,
                'on_height_above_floor_m': .025,
                'off_height_above_floor_m': .050,
                'on_speed_m_s': .20,
                'off_speed_m_s': .35,
                'liftoff_height_m': .025,
                'liftoff_vertical_speed_m_s': .03,
                'forced_support': False,
            }
        elif infer_foot_contacts:
            self.foot_contacts = _infer_foot_contacts(self, kin)
            self.has_foot_contacts = True
            self.contact_contract = {
                'source': 'reference-fk-adaptive-height-v1',
                'foot_site': ['left_foot', 'right_foot'],
                'floor_percentile': .05,
                'margin_m': .02,
                'smooth_width_frames': 5,
                'fps': 50.,
            }
        elif self.has_foot_contacts:
            self.contact_contract = packed_contact_contract or {
                'source': 'npz-binary-labels'
            }
        else:
            self.contact_contract = {'source': 'unavailable'}
        # per-frame static goal parts: q, qd, root velocities in the root frame
        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local = (Rt @ self.root_v.unsqueeze(-1)).squeeze(-1)
        self.root_w_local = (Rt @ self.root_w.unsqueeze(-1)).squeeze(-1)
        self.root_gz = self.root_R[:, 2, 2]  # -(projected gravity z) of the reference root: g_b = R^T (0,0,-1)
        # 1 s bins
        bin_clip, bin_start = [], []
        for c in range(len(lens)):
            nb = int(np.ceil(lens[c] / BIN_FRAMES))
            for b in range(nb):
                bin_clip.append(c)
                bin_start.append(int(self.clip_start[c]) + b * BIN_FRAMES)
        self.bin_clip = torch.tensor(bin_clip, device=device)
        self.bin_start = torch.tensor(bin_start, device=device)
        self.num_bins = len(bin_start)
        if self.groups is not None:
            names = tuple(dict.fromkeys(self.groups))
            self.group_names = names
            group_index = torch.tensor([names.index(group) for group in self.groups], device=device)
            self.bin_group = group_index[self.bin_clip]
        else:
            self.group_names = ()
            self.bin_group = None

        self.frame_bin = torch.zeros(self.num_frames, dtype=torch.long, device=device)
        for b in range(self.num_bins):
            c = bin_clip[b]
            s = bin_start[b]
            e = min(s + BIN_FRAMES, int(self.clip_end[c]) + 1)
            self.frame_bin[s:e] = b

    @staticmethod
    def from_dir(path: str, kin: Kinematics, device: str, pattern='*.npz', max_clips=0,
                 root_z_offset=0., infer_foot_contacts=False) -> MotionLib:
        path = resolve_motion_path(path)
        if (path / 'motions').is_dir():
            path = path / 'motions'
        files = sorted(str(p) for p in path.glob(pattern) if p.suffix == '.npz')
        if max_clips:
            files = files[:max_clips]
        return MotionLib(files, kin, device, root_z_offset=root_z_offset,
                         infer_foot_contacts=infer_foot_contacts)

    @staticmethod
    def from_packed(path: str, family_map: str, alignment: str, kin: Kinematics,
                    device: str, infer_foot_contacts: bool = True, clip_suffixes=None) -> MotionLib:
        path = Path(path).resolve()
        family_payload = json.loads(Path(family_map).read_text())
        alignment_payload = json.loads(Path(alignment).read_text())
        groups = [str(value) for value in family_payload["clip_family"]]
        offsets = np.asarray(alignment_payload["delta_z_clip"], dtype=np.float32)
        if alignment_payload["motion_sha256"] != _sha256(path):
            raise ValueError("Alignment artifact does not match the packed motion SHA256")

        if clip_suffixes:
            import tempfile
            with tempfile.TemporaryDirectory() as directory, np.load(path) as packed:
                names = packed["clip_names"].astype(str).tolist()
                selected = []
                for suffix in clip_suffixes:
                    index, = [i for i, name in enumerate(names) if name.endswith(suffix)]
                    selected.append(index)
                subset = {key: packed[key][selected] for key in
                          ("clip_names", "lengths", "q", "root_pos", "root_quat", "foot_contacts")}
                for key in ("fps", "joint_names", "foot_contact_contract_json"):
                    if key in packed:
                        subset[key] = packed[key]
                subset_path = Path(directory) / "selected.npz"
                np.savez(subset_path, **subset)
                return MotionLib([str(subset_path)], kin, device, root_z_offsets=offsets[selected],
                                 infer_foot_contacts=infer_foot_contacts)

        return MotionLib(
            [str(path)], kin, device, groups=groups,
            infer_foot_contacts=infer_foot_contacts, root_z_offsets=offsets,
        )

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Goal features from the reference only: K future frames relative to the current reference frame."""
        fut = self.future_frames(f, K)  # (B,K)
        H = yaw_mat(self.root_R[f])  # (B,3,3)
        Ht = H.transpose(-1, -2).unsqueeze(1)
        dp = (Ht @ (self.root_p[fut] - self.root_p[f].unsqueeze(1)).unsqueeze(-1)).squeeze(-1)
        rot = mat_to_6d(Ht @ self.root_R[fut])
        feats = torch.cat(
            (dp, rot, self.root_v_local[fut], self.root_w_local[fut], self.q[fut], self.qd[fut] * 0.1), -1
        )  # (B,K,GOAL_FRAME_DIM)
        return feats.reshape(f.shape[0], -1)

    def h2_tcn_reference(
        self,
        f: torch.Tensor,
        default_q: torch.Tensor,
        current_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """129-D deployable X1 reference used by the H2-TCN transfer contract."""
        offsets = f[:, None] + f.new_tensor((0, 5, 10, 20))[None, :]
        end = self.clip_end[self.clip_id[f]]
        frames = torch.minimum(offsets, end[:, None])
        q_frames = self.q[frames]
        if current_q is not None:
            q_frames = q_frames.clone()
            q_frames[:, 0] = current_q

        q_reference = (q_frames - default_q).flatten(1)
        gravity_body = -self.root_R[f].transpose(-1, -2)[..., 2]
        clip_first = self.clip_start[self.clip_id[f]]
        height_delta = self.root_p[f, 2] - self.root_p[clip_first, 2]
        return torch.cat((
            q_reference,
            self.root_v_local[f, :2],
            self.root_w_local[f],
            self.root_v[f, 2:3],
            gravity_body[:, :2],
            height_delta[:, None],
        ), dim=-1)

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]


def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g


def _is_packed_motion(path: Path) -> bool:
    with np.load(path, allow_pickle=False) as data:
        return "lengths" in data and "joint_names" in data and "q" in data


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _infer_foot_contacts(motion: MotionLib, kin: Kinematics) -> torch.Tensor:
    """Match the mature GMT adaptive reference-contact rule without rewriting NPZs."""
    from .robot_contract import source_model

    model = source_model()
    foot_z = []
    for side in ('left', 'right'):
        site_id = model.site(f'{side}_foot').id
        body_name = model.body(int(model.site_bodyid[site_id])).name
        tracked_index = kin.tracked_idx.index(kin.body_names.index(body_name))
        local = motion.body_p.new_tensor(model.site_pos[site_id].copy())
        world = motion.body_p[:, tracked_index] + (
            motion.body_R[:, tracked_index] @ local.unsqueeze(-1)
        ).squeeze(-1)
        foot_z.append(world[:, 2])

    foot_z = torch.stack(foot_z, -1)
    contact = torch.zeros_like(foot_z, dtype=torch.bool)
    width = 5
    kernel = torch.ones(1, 1, width, device=foot_z.device, dtype=foot_z.dtype)
    starts = motion.clip_start.tolist()
    for start, length in zip(starts, motion.clip_len.tolist()):
        end = start + int(length)
        values = foot_z[start:end]
        floor = torch.quantile(values.flatten(), .05)
        raw = values < floor + .02
        if length >= width:
            for side in range(2):
                votes = torch.nn.functional.conv1d(
                    raw[:, side].to(foot_z.dtype)[None, None], kernel, padding=width // 2
                )[0, 0]
                raw[:, side] = votes >= width // 2 + 1

        contact[start:end] = raw

    return contact


def _infer_velocity_aware_foot_contacts(
    motion: MotionLib, kin: Kinematics
) -> torch.Tensor:
    """Reproduce the frozen H2/X1 velocity-aware support-label contract."""
    from .robot_contract import source_model

    model = source_model()
    foot_positions = []
    for side in ('left', 'right'):
        site_id = model.site(f'{side}_foot').id
        body_name = model.body(int(model.site_bodyid[site_id])).name
        tracked_index = kin.tracked_idx.index(kin.body_names.index(body_name))
        local = motion.body_p.new_tensor(model.site_pos[site_id].copy())
        world = motion.body_p[:, tracked_index] + (
            motion.body_R[:, tracked_index] @ local.unsqueeze(-1)
        ).squeeze(-1)
        foot_positions.append(world)

    positions = torch.stack(foot_positions, 1)
    contacts = torch.zeros(
        positions.shape[:2], dtype=torch.bool, device=positions.device
    )
    for start, length in zip(motion.clip_start.tolist(), motion.clip_len.tolist()):
        end = start + int(length)
        clip = positions[start:end]
        floor = torch.quantile(clip[..., 2].flatten(), .05)
        velocity = torch.zeros_like(clip)
        velocity[1] = (clip[1] - clip[0]) / CONTROL_DT
        velocity[2:] = (clip[2:] - clip[:-2]) / (2. * CONTROL_DT)
        speed = velocity.norm(dim=-1)
        previous = torch.zeros(2, dtype=torch.bool, device=positions.device)
        for frame in range(len(clip)):
            height_limit = torch.where(previous, floor + .050, floor + .025)
            speed_limit = torch.where(
                previous,
                speed.new_full((2,), .35),
                speed.new_full((2,), .20),
            )
            lifting = (
                previous
                & (clip[frame, :, 2] > floor + .025)
                & (velocity[frame, :, 2] > .03)
            )
            current = (
                (clip[frame, :, 2] <= height_limit)
                & (speed[frame] <= speed_limit)
                & ~lifting
            )
            contacts[start + frame] = current
            previous = current

    return contacts
