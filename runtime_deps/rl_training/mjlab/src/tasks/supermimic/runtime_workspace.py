"""Use the simulator's exact mechanism validity predicate in imagined states."""
import torch
import warp as wp

from .runtime_x1 import configuration, model_spec
from .runtime_x1_physics import Chain, Mechanism, evaluate_geometry, mechanisms


class RuntimeWorkspace:
    def __init__(self, joint_names, device):
        model = model_spec().compile()
        ms, cs = mechanisms(model)
        self.device = str(device)
        hardware = configuration()['hardware']
        sections = [hardware['ankles']['left'], hardware['ankles']['right'],
                    hardware['waist'], hardware['neck']]
        self.ids = torch.tensor([[joint_names.index(n) for n in section['joint_names']]
                                 for section in sections], device=device)
        self.mechanisms = wp.array(ms, dtype=Mechanism, device=self.device)
        self.chains = wp.array([c for pair in cs for c in pair], dtype=Chain,
                               device=self.device).reshape((4, 2))

    @torch.compiler.disable
    @torch.no_grad()
    def invalid(self, q_load, gap):
        shape = q_load.shape[:-1]
        q = q_load.reshape(-1, q_load.shape[-1])
        gap = gap.reshape_as(q)
        positions = torch.cat(((q-gap)[:, self.ids], q[:, self.ids]), 0).float().contiguous()
        n = q.shape[0]
        # Warp and Torch must use the same stream: this predicate consumes WM
        # outputs and its bool result is consumed immediately by Torch.
        stream = (wp.stream_from_torch(torch.cuda.current_stream(q.device))
                  if q.is_cuda else None)
        with wp.ScopedDevice(self.device), wp.ScopedStream(stream):
            vel = wp.zeros((2*n, 4), dtype=wp.vec2, device=self.device)
            jac = wp.zeros((2*n, 4), dtype=wp.mat22, device=self.device)
            bias = wp.zeros_like(vel)
            valid = wp.zeros((2*n, 4), dtype=bool, device=self.device)
            wp.launch(evaluate_geometry, dim=(2*n, 4), inputs=[
                self.mechanisms, self.chains, wp.from_torch(positions, dtype=wp.vec2),
                vel, jac, bias, valid,
            ], device=self.device)
            ok = wp.to_torch(valid)
            # Simulator evaluates load-side geometry for ankles/waist only;
            # neck limits use drive-side geometry.
            return (~ok[:n].all(-1) | ~ok[n:, :3].all(-1)).reshape(shape)
