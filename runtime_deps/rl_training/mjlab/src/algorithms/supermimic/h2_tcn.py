"""From-zero X1 actor/critic matching the mature H2 causal-TCN topology."""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.temporal_conv_actor_critic import CausalTemporalHistoryEncoder
from .networks import mlp, run_mlp


RAW_OBS_DIM = 102
REFERENCE_DIM = 129
HISTORY_LENGTH = 10
HISTORY_TERM_DIMS = (30, 30, 3, 3, 30, 6)
CURRENT_OBS_DIM = RAW_OBS_DIM + REFERENCE_DIM
ACTOR_OBS_DIM = CURRENT_OBS_DIM + HISTORY_LENGTH * RAW_OBS_DIM


def flatten_history_term_major(history: torch.Tensor) -> torch.Tensor:
    """Pack oldest-to-newest feedback with H2's term-major layout."""
    if history.ndim != 3 or history.shape[1:] != (HISTORY_LENGTH, RAW_OBS_DIM):
        raise ValueError(
            "H2-TCN history must have shape "
            f"[batch, {HISTORY_LENGTH}, {RAW_OBS_DIM}], got {tuple(history.shape)}"
        )

    return torch.cat(
        [term.flatten(1) for term in history.split(HISTORY_TERM_DIMS, dim=-1)],
        dim=-1,
    )


def unflatten_history_term_major(history_flat: torch.Tensor) -> torch.Tensor:
    """Recover a chronological sequence from H2's term-major layout."""
    expected = HISTORY_LENGTH * RAW_OBS_DIM
    if history_flat.ndim != 2 or history_flat.shape[-1] != expected:
        raise ValueError(
            f"H2-TCN flat history must have shape [batch, {expected}], "
            f"got {tuple(history_flat.shape)}"
        )

    sequences = []
    offset = 0
    for term_dim in HISTORY_TERM_DIMS:
        block_size = HISTORY_LENGTH * term_dim
        sequences.append(
            history_flat[:, offset : offset + block_size].reshape(
                -1, HISTORY_LENGTH, term_dim
            )
        )
        offset += block_size

    return torch.cat(sequences, dim=-1)


class X1H2TcnActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.history_encoder = CausalTemporalHistoryEncoder(
            input_dim=RAW_OBS_DIM,
            latent_dim=128,
            kernel_size=3,
            dilations=(1, 2, 4),
        )
        self.actor = mlp(RAW_OBS_DIM + REFERENCE_DIM + 128, [512, 256, 128], 30)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != ACTOR_OBS_DIM:
            raise ValueError(
                f"H2-TCN actor expected {ACTOR_OBS_DIM} inputs, "
                f"got {observation.shape[-1]}"
            )

        current = observation[:, :CURRENT_OBS_DIM]
        history = unflatten_history_term_major(observation[:, CURRENT_OBS_DIM:])
        latent = self.history_encoder(history)
        actor_input = torch.cat((current, latent), dim=-1)
        return run_mlp(self.actor, actor_input)


def tanh_gaussian_log_prob(
    raw_action: torch.Tensor,
    mean: torch.Tensor,
    log_std: torch.Tensor,
) -> torch.Tensor:
    variance = torch.exp(2. * log_std)
    gaussian = -0.5 * (
        (raw_action - mean).square() / variance
        + 2. * log_std
        + 1.8378770664093453
    )
    action = torch.tanh(raw_action)
    correction = torch.log1p(-action.square() + 1.0e-6)
    return (gaussian - correction).sum(-1)
