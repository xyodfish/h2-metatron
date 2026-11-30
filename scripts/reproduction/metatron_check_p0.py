import torch
from h2_metatron.mjlab_runtime import H2MetatronMJLabRuntime
from h2_metatron.model import MetatronStudent
from h2_metatron.general_validation import PANEL

torch.manual_seed(42)
with torch.inference_mode():
    rt = H2MetatronMJLabRuntime(
        MetatronStudent().cuda().eval(),
        num_envs=3,
        evaluation_actor="teacher",
        evaluation_clips=tuple(
            PANEL[k] for k in ("stand_recovery", "straight", "turn")
        ),
        initial_pelvis=True,
    )
    ids = torch.arange(3, device="cuda")
    rt.env.reset(ids, rt.motion.clip_start[ids])
    for step in range(75):
        _, m, tr = rt.collect_step_with_transition()
        if step in (0, 24, 49, 74):
            print(
                "P0",
                step,
                m["five_point_estimation_error_cm"],
                m["estimated_five_point_tracking_error_cm"],
                flush=True,
            )
        ended = ids[tr["done"]]
        if len(ended):
            rt.env.reset(ended, rt.motion.clip_start[ended])
