import torch
from h2_metatron.mjlab_runtime import H2MetatronMJLabRuntime
from h2_metatron.evaluate import CASES
from h2_metatron.sensor_contract import heading_matrix

torch.manual_seed(43)
with torch.inference_mode():
    dirs = torch.tensor(
        [[1, 0], [-1, 0], [0, 1], [0, -1], [0, 0]], device="cuda"
    ).float()
    gains = torch.tensor([0.0, 1.0, 3.0, 6.0], device="cuda")
    n = len(dirs) * len(gains) * 2
    rt = H2MetatronMJLabRuntime(
        None,
        num_envs=n,
        evaluation_actor="teacher",
        evaluation_clips=(
            "field_mocap/stand_drink002_chr01_gmr_online_qp/s0_c0",
            CASES["straight"],
        ),
    )
    ids = torch.arange(n, device="cuda")
    offs = dirs.repeat(2 * len(gains), 1) * 0.10
    gain = gains.repeat_interleave(len(dirs)).repeat(2)
    print(rt.motion.names, flush=True)
    frames = rt.motion.clip_start[ids // (len(dirs) * len(gains))]
    rt.env.reset(ids, frames)
    offset = torch.zeros(n, 3, device="cuda")
    offset[:, :2] = offs
    offset = (heading_matrix(rt.motion.root_R[frames]) @ offset[:, :, None]).squeeze(-1)
    from src.tasks.supermimic.rotations import mat_to_quat

    p, R, *_ = rt.env.world_state()
    rt.env.robot.write_root_link_pose_to_sim(
        torch.cat([p - offset, mat_to_quat(R)], 1), env_ids=ids
    )
    rt.env.sim.forward()
    alive = torch.ones(n, dtype=torch.bool, device="cuda")
    for step in range(150):
        state = rt.env.state()
        obs = rt.env.observation(state)
        hist = (
            obs[:, None].repeat(1, 10, 1)
            if step == 0
            else torch.cat([hist[:, 1:], obs[:, None]], 1)
        )
        f = rt.env.f
        goal = rt.motion.goal(f, 10).view(n, 10, -1)
        delta = rt.motion.root_p[f] - state[0]
        v = delta * gain[:, None]
        v[:, 2] = 0
        v = v / v.norm(dim=-1, keepdim=True).clamp_min(0.6) * 0.6
        local = (heading_matrix(rt.motion.root_R[f]).mT @ v[:, :, None]).squeeze(-1)
        goal[:, :, :3] += (
            local[:, None] * torch.arange(1, 11, device="cuda")[None, :, None] * 0.02
        )
        goal[:, :, 9:12] += (
            rt.motion.root_R[rt.motion.future_frames(f, 10)].mT @ v[:, None, :, None]
        ).squeeze(-1)
        action = rt.teacher(hist, goal.flatten(1))
        tr = rt.env.step(rt.mdp.policy_action(action))
        alive &= ~tr["term"]
        if step in (49, 149):
            err = (rt.motion.root_p[rt.env.f] - rt.env.state()[0])[:, :2].norm(dim=-1)
            print(
                "step",
                step + 1,
                "cm",
                torch.round(err.reshape(2, 4, 5) * 100).tolist(),
                "alive",
                alive.reshape(2, 4, 5).tolist(),
                flush=True,
            )
