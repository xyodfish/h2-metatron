import json
from pathlib import Path
import torch
from h2_metatron.asset_audit import resolve_asset_root
from h2_metatron.model import MetatronStudent
from h2_metatron.p6_validate import CLIPS
from h2_metatron.mjlab_runtime import H2MetatronMJLabRuntime
import numpy as np

run = Path("runs/h2_metatron_p5_initial_pelvis_seed42")
data = resolve_asset_root(None) / "experiments/h2_supermimic_v1/derived"
pack = data / "h2_supermimic_heldout_contact_repair_v1.npz"
with (
    np.load(pack) as h,
    np.load(data / "h2_supermimic_train_contact_repair_v1.npz") as t,
):
    assert set(h["clip_names"]).isdisjoint(t["clip_names"])
panel = CLIPS["heldout"]
with torch.inference_mode():
    model = MetatronStudent().cuda().eval()
    rt = H2MetatronMJLabRuntime(
        model,
        num_envs=len(panel),
        evaluation_actor="teacher",
        evaluation_clips=tuple(panel.values()),
        initial_pelvis=True,
        evaluation_motion=(
            pack,
            data / "h2_supermimic_heldout_contact_repair_alignment_v1.json",
        ),
    )
    from src.tasks.supermimic.mdp import unflatten_state

    ids = torch.arange(len(panel), device="cuda")
    starts = rt.motion.clip_start[
        [
            next(i for i, c in enumerate(rt.motion.names) if c.endswith(s))
            for s in panel.values()
        ]
    ]
    results = []
    import sys

    historical = "--historical-comparison" in sys.argv
    actors = (
        [(12820, "teacher"), (12820, "posterior"), (12820, "prior"), (9000, "prior")]
        if historical
        else [(9000, a) for a in ("teacher", "posterior", "prior")]
    )
    for epoch, actor in actors:
        model.load_state_dict(
            torch.load(
                run / f"model_{epoch:06}.pt",
                map_location="cpu",
                mmap=True,
                weights_only=False,
            )["model"]
        )
        rt.evaluation_actor = actor
        torch.manual_seed(43)
        rt.generator.manual_seed(43)
        rt.env.reset(ids, starts)
        active = torch.ones_like(ids, dtype=torch.bool)
        length = torch.zeros_like(ids)
        err = torch.zeros(len(ids), 5, device="cuda")
        for k in range(150):
            _, _, tr = rt.collect_step_with_transition()
            xyz = rt.kinematics.forward(*unflatten_state(tr["s1"])[:6])[0]
            err += (xyz - rt.motion.body_p[tr["f"] + 1])[
                :, rt.conditionable_indices
            ].norm(dim=-1) * active[:, None]
            length += active
            success = active & ~tr["term"] & (k == 149)
            active &= ~tr["done"]
            if not active.any():
                break
            ended = ids[tr["done"]]
            rt.env.reset(ended, starts[ended])
        results.append(
            dict(
                epoch=epoch,
                actor=actor,
                cases={
                    name: dict(
                        seconds=int(length[i]) / 50,
                        completed=bool(success[i]),
                        errors_cm=(100 * err[i] / length[i]).tolist(),
                    )
                    for i, name in enumerate(panel)
                },
            )
        )
    output = Path("runs/reproduction")
    output.mkdir(parents=True, exist_ok=True)
    (
        output / ("heldout_historical.json" if historical else "heldout_9k.json")
    ).write_text(json.dumps(results, indent=2))
