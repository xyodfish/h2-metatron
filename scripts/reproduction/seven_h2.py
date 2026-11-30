import torch, json
from pathlib import Path
from h2_metatron.mjlab_runtime import H2MetatronMJLabRuntime
from h2_metatron.model import MetatronStudent
from h2_metatron.general_validation import PANEL
from h2_metatron.evaluate import CASES

p = Path("runs/h2_metatron_p5_initial_pelvis_seed42")
out = p / "tracking_video" / "seven_straights"
out.mkdir(exist_ok=True)
with torch.inference_mode():
    m = MetatronStudent().cuda().eval()
    clips = tuple(v for k, v in PANEL.items() if k.startswith("straight"))
    rt = H2MetatronMJLabRuntime(
        m,
        num_envs=len(clips),
        evaluation_actor="prior",
        initial_pelvis=True,
        evaluation_clips=clips,
    )
    from src.tasks.supermimic.mdp import unflatten_state
    from src.tasks.supermimic.rotations import mat_to_quat

    ids = torch.arange(len(clips), device="cuda")
    starts = []
    for lo, hi in zip(rt.motion.clip_start.tolist(), rt.motion.clip_end.tolist()):
        n = min(150, hi - lo)
        i = torch.arange(lo, hi - n + 1, device="cuda")
        d = rt.motion.root_p[i + n, :2] - rt.motion.root_p[i, :2]
        heading = torch.nn.functional.normalize(rt.motion.root_R[i, :2, 0], dim=-1)
        score = (d * heading).sum(-1)
        starts.append(int(i[score.argmax()]))
    starts = torch.tensor(starts, device="cuda")
    allrows = {}
    for label, actor, epoch in [
        ("9000", "prior", 9000),
        ("teacher", "teacher", 9000),
        ("12820", "prior", 12820),
    ]:
        m.load_state_dict(
            torch.load(
                p / f"model_{epoch:06}.pt",
                map_location="cpu",
                mmap=True,
                weights_only=False,
            )["model"]
        )
        rt.evaluation_actor = actor
        rt.evaluation_body_indices = list(range(5))
        torch.manual_seed(43)
        rt.generator.manual_seed(43)
        rt.env.reset(ids, starts)
        initial = torch.cat(
            [
                rt.env.state()[0],
                rt.env.state()[1].flatten(1),
                rt.env.state()[4],
                rt.env.state()[5],
            ],
            1,
        )
        if label == "9000":
            base = initial.clone()
        else:
            torch.testing.assert_close(initial, base, rtol=0, atol=1e-6)
        rows = [[] for _ in clips]
        done = {}
        for t in range(150):
            _, _, tr = rt.collect_step_with_transition()
            st = unflatten_state(tr["s1"])
            f = tr["f"] + 1
            ref = rt.motion.ref_state(f)

            def pose(s):
                return torch.cat([s[0], mat_to_quat(s[1]), s[4]], -1).tolist()

            a, b = pose(st), pose(ref)
            xyz = rt.kinematics.forward(*st[:6])[0][
                :, rt.conditionable_indices
            ].tolist()
            rxyz = rt.motion.body_p[f][:, rt.conditionable_indices].tolist()
            for j, trace in enumerate(rows):
                if j in done:
                    continue
                trace.append(
                    dict(
                        t=(t + 1) / 50,
                        robot=a[j],
                        reference=b[j],
                        actual_xyz=xyz[j],
                        reference_xyz=rxyz[j],
                    )
                )
                if tr["done"][j] or t == 149:
                    done[j] = (t + 1) / 50 if tr["term"][j] or t < 149 else None
            if len(done) == len(rows):
                break
            ii = ids[tr["done"]]
            rt.env.reset(ii, starts[ii])
        allrows[label] = [
            dict(five=list(range(5)), frames=r, result=dict(first_failure_s=done[j]))
            for j, r in enumerate(rows)
        ]

    for j, name in enumerate(rt.motion.names):
        clip = Path(name)
        key = clip.parent.name + "-" + clip.stem.split("(")[1][0]
        start = int(starts[j])
        rec = dict(
            case=key,
            start_frame=int(starts[j] - rt.motion.clip_start[j]),
            reference_contacts=rt.motion.foot_contacts[start : start + 151].tolist(),
            actors={a: rows[j] for a, rows in allrows.items()},
        )
        (out / f"{key}.json").write_text(json.dumps(rec))
