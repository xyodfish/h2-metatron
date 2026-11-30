import torch
from h2_metatron.held_hand import STANCE
from h2_metatron.mjlab_runtime import H2MetatronMJLabRuntime
from h2_metatron.model import MetatronStudent

torch.manual_seed(42)
with torch.inference_mode():
    rt = H2MetatronMJLabRuntime(
        MetatronStudent().cuda().eval(),
        num_envs=4,
        evaluation_actor="teacher",
        evaluation_clips=(STANCE,),
        initial_pelvis=True,
    )
    ids = torch.arange(4, device="cuda")
    frames = rt.motion.clip_start[rt.hand_clips]
    rt.env.reset(ids, frames)
    alive = torch.ones_like(ids, dtype=torch.bool)
    wrist = rt.conditionable_indices[torch.tensor([1, 1, 2, 2], device="cuda")]
    dp = rt.motion.body_p[frames + 100, wrist] - rt.motion.body_p[frames, wrist]
    print("command displacement cm", (100 * dp.norm(dim=-1)).tolist(), flush=True)
    for step in range(150):
        _, m, tr = rt.collect_step_with_transition()
        alive &= ~tr["term"]
        if step in (49, 99, 149):
            p = rt.kinematics.forward(*rt.env.state()[:6])[0][ids, wrist]
            target = rt.motion.body_p[frames + step + 1, wrist]
            print(
                step + 1,
                "alive",
                alive.tolist(),
                "hand error cm",
                ((p - target).norm(dim=-1) * 100).tolist(),
                flush=True,
            )
