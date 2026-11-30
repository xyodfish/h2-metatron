import torch, json
from pathlib import Path
from h2_metatron.mjlab_runtime import H2MetatronMJLabRuntime
from h2_metatron.model import MetatronStudent
from h2_metatron.general_validation import PANEL, STANCE

p = Path("runs/h2_metatron_p5_initial_pelvis_seed42")
out = Path("runs/reproduction")
out.mkdir(parents=True, exist_ok=True)
names = {
    "直线行走": PANEL["straight_70_4"],
    "直行起步": PANEL["straight"],
    "弧线行走": PANEL["turn"],
    "向左转步": PANEL["turn_left"],
    "侧向行走": PANEL["sidewalk"],
    "侧向迈步": "ACCAD/Female1Walking_c3d/B22_-_side_step_left_stageii.npz",
    "右转步行": "ACCAD/Male2Walking_c3d/B13_-__Walk_turn_right_90_stageii.npz",
    "站立饮水": STANCE,
    "拍手": "SOMA/soma_subject1/clap_003_stageii.npz",
    "手势表达": "HumanEva/S2/Gestures_1_stageii.npz",
    "环顾": "ACCAD/Female1General_c3d/A4_-_look_stageii.npz",
    "手指示意": "TCDHands/ExperimentDatabase/pointing_1_stageii.npz",
    "伸展": "MoSh/50027/stretches_stageii.npz",
    "舞步": "DanceDB/20120807_VasoAristeidou/Vasso_Salsa_Shines_01_stageii.npz",
    "晃动手臂": "field_mocap/shake_hulu002_chr01_gmr_online_qp/s0_c0",
    "摇头": "field_mocap/shakehead_chr01_gmr_online_qp/s0_c0",
    "踢腿收势": "Transitions/mazen_c3d/kick_stand_stageii.npz",
    "站姿恢复": PANEL["stand_recovery"],
}
sources = tuple(names.values())
names.update(
    {
        "左手伸出并保持": "metatron_hold/left_+0.18",
        "右手伸出并保持": "metatron_hold/right_-0.18",
    }
)
with torch.inference_mode():
    m = MetatronStudent().cuda().eval()
    m.load_state_dict(
        torch.load(
            p / "model_009000.pt", map_location="cpu", mmap=True, weights_only=False
        )["model"]
    )
    n = len(names)
    rt = H2MetatronMJLabRuntime(
        m,
        num_envs=n * 2,
        evaluation_actor="prior",
        initial_pelvis=True,
        evaluation_clips=sources,
    )
    from src.tasks.supermimic.mdp import unflatten_state
    from src.tasks.supermimic.rotations import mat_to_quat

    def physical_end(state, f, steps):
        fallen = (state[0][:, 2] < 0.45) | (state[1][:, 2, 2] < 0.38)
        return fallen, {
            "track_lost_termination": fallen,
            "metatron_tracking_failure": torch.zeros_like(fallen),
        }

    rt.env.termination = physical_end
    ids = torch.arange(2 * n, device="cuda")
    clips = [
        next(i for i, name in enumerate(rt.motion.names) if name.endswith(s))
        for s in names.values()
    ]
    starts = rt.motion.clip_start[clips].tolist()
    second = []
    for i, (name, c) in enumerate(zip(names, clips)):
        lo = starts[i]
        hi = int(rt.motion.clip_end[c])
        L = min(150, hi - lo)
        bp = rt.motion.body_p[lo : hi + 1, rt.conditionable_indices]
        dist = (bp[1:] - bp[:-1]).norm(dim=-1).mean(-1)
        second.append(lo + int(dist.unfold(0, L, 1).sum(-1).argmax()))
    second[0] = starts[0] + 27
    ff = torch.tensor(starts + second, device="cuda")
    rt.evaluation_body_indices = list(range(5))
    torch.manual_seed(43)
    rt.generator.manual_seed(43)
    rt.env.reset(ids, ff)
    rows = [[] for _ in ids]
    reasons = [""] * len(ids)
    for k in range(210):
        _, _, tr = rt.collect_step_with_transition()
        st = unflatten_state(tr["s1"])
        f = tr["f"] + 1
        ref = rt.motion.ref_state(f)

        def pose(s):
            return torch.cat([s[0], mat_to_quat(s[1]), s[4]], -1).tolist()

        a, b = pose(st), pose(ref)
        xyz = rt.kinematics.forward(*st[:6])[0][:, rt.conditionable_indices].tolist()
        goal = rt.motion.body_p[f][:, rt.conditionable_indices].tolist()
        for j in range(len(ids)):
            if reasons[j]:
                continue
            rows[j].append(
                dict(
                    t=(k + 1) / 50,
                    robot=a[j],
                    reference=b[j],
                    actual_xyz=xyz[j],
                    reference_xyz=goal[j],
                )
            )
            if tr["done"][j] or k == 209:
                reasons[j] = (
                    "nonfoot_ground"
                    if tr["nonfoot_ground"][j]
                    else "fall"
                    if tr["plant_failure"][j]
                    else "physical_stop"
                    if tr["term"][j]
                    else "clip_end"
                    if f[j] >= rt.motion.clip_end[clips[j % n]]
                    else "window_end"
                )
        if all(reasons):
            break
        ii = ids[tr["done"]]
        rt.env.reset(ii, ff[ii])
    data = [
        dict(
            title=list(names)[j % n],
            clip=list(names.values())[j % n],
            start=int(ff[j]) - starts[j % n],
            end=reasons[j],
            frames=r,
        )
        for j, r in enumerate(rows)
    ]
    Path("runs/reproduction/h2_final_candidates.json").write_text(
        json.dumps(data, ensure_ascii=False)
    )
