from pathlib import Path
import json, torch, os
from h2_metatron.general_validation import PANEL, STANCE
from h2_metatron.mjlab_runtime import H2MetatronMJLabRuntime
from h2_metatron.model import MetatronStudent
from h2_metatron import render_review

p = Path("runs/h2_metatron_p5_initial_pelvis_seed42")
out = p / "tracking_video"
(out / "traces").mkdir(parents=True, exist_ok=True)
panel = dict(PANEL)
for side in ("left", "right"):
    for angle in (-0.18, 0.18):
        name = f"metatron_hold/{side}_{angle:+.2f}"
        panel[name] = name
cases = [
    ("metatron_hold/left_+0.18", "站立伸左手"),
    ("straight", "直行 · 练过的起步"),
    ("straight_69_2", "直行 · 留出动作"),
    ("turn", "转向"),
    ("sidewalk", "横移"),
]
with torch.inference_mode():
    model = MetatronStudent().cuda().eval()
    rt = H2MetatronMJLabRuntime(
        model,
        num_envs=len(panel),
        evaluation_actor="teacher",
        evaluation_clips=(*PANEL.values(), STANCE),
        initial_pelvis=True,
    )
    from src.tasks.supermimic.mdp import unflatten_state
    from src.tasks.supermimic.rotations import mat_to_quat

    ids = torch.arange(len(panel), device="cuda")
    starts = rt.motion.clip_start[
        [
            next(i for i, n in enumerate(rt.motion.names) if n.endswith(s))
            for s in panel.values()
        ]
    ]
    for epoch, actor, label in [
        (9000, "teacher", "teacher"),
        (9000, "prior", "9000"),
        (12820, "prior", "12820"),
    ]:
        model.load_state_dict(
            torch.load(
                p / f"model_{epoch:06d}.pt",
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )["model"]
        )
        rt.evaluation_actor = actor
        rt.evaluation_body_indices = list(range(5))
        torch.manual_seed(43)
        rt.generator.manual_seed(43)
        rt.env.reset(ids, starts)
        traces = {k: [] for k, _ in cases}
        ended = {}
        for step in range(150):
            _, _, t = rt.collect_step_with_transition()
            st = unflatten_state(t["s1"])
            f = t["f"] + 1
            ref = rt.motion.ref_state(f)

            def pose(s):
                return torch.cat((s[0], mat_to_quat(s[1]), s[4]), -1).tolist()

            actual, ghost = pose(st), pose(ref)
            xyz = rt.kinematics.forward(*st[:6])[0][
                :, rt.conditionable_indices
            ].tolist()
            rxyz = rt.motion.body_p[f][:, rt.conditionable_indices].tolist()
            for k in traces:
                if k in ended:
                    continue
                i = list(panel).index(k)
                traces[k].append(
                    dict(
                        robot=actual[i],
                        reference=ghost[i],
                        actual_xyz=xyz[i],
                        reference_xyz=rxyz[i],
                        t=(step + 1) / 50,
                    )
                )
                if t["done"][i] or step == 149:
                    ended[k] = (
                        (step + 1) / 50
                        if t["term"][i] or (t["done"][i] and step < 149)
                        else None
                    )
            if len(ended) == len(traces):
                break
            ii = ids[t["done"]]
            rt.env.reset(ii, starts[ii])
        for k, frames in traces.items():
            (out / "traces" / f"{k.split('/')[-1]}_{label}.json").write_text(
                json.dumps(
                    dict(
                        frames=frames,
                        five=list(range(5)),
                        result=dict(first_failure_s=ended[k]),
                    )
                )
            )
# Reuse repository's three-column renderer and same-frame Cartesian traces.
src = Path(render_review.__file__).read_text()
a = src.index("        cases = [")
b = src.index("        source =", a)
src = (
    src[:a]
    + "        cases = "
    + repr([(k.split("/")[-1], v) for k, v in cases])
    + '\n        actors=("teacher","9000","12820")\n        labels=("教师","五点学生 · 9,000 轮","五点学生 · 12,820 轮")\n'
    + src[b:]
)
src = (
    src.replace('"p6_cartesian.mp4"', '"five_point_tracking.mp4"')
    .replace("失败定格", "提前结束")
    .replace("from .", "from h2_metatron.")
)
scope = {"__name__": "render_weekend"}
exec(compile(src, "render_weekend", "exec"), scope)
scope["render"](out, p6=True)
