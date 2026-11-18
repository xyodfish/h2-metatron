from __future__ import annotations

import torch

from h2_metatron.training_batch import (
    TrainingBatch,
    concatenate_batches,
    index_batch,
)

from test_model_and_losses import fake_inputs


def make_batch(offset: float) -> TrainingBatch:
    prior, posterior = fake_inputs(batch=2)
    return TrainingBatch(
        prior=prior,
        posterior=posterior,
        episode_noise=torch.full((2, 8), offset),
        expert_raw_action=torch.full((2, 31), offset),
        previous_privileged_action=torch.full((2, 31), offset),
        previous_solution_features=torch.full((2, 8), offset),
        previous_valid=torch.tensor((False, True)),
    )


def test_rollout_batches_concatenate_and_index_without_field_drift() -> None:
    combined = concatenate_batches([make_batch(1.0), make_batch(2.0)])
    assert combined.prior.current.concatenated.shape == (4, 144)
    assert combined.posterior.concatenated.shape == (4, 2560)
    selected = index_batch(combined, torch.tensor((3, 0)))
    torch.testing.assert_close(
        selected.expert_raw_action[:, 0], torch.tensor((2.0, 1.0))
    )
    assert selected.previous_valid.tolist() == [True, False]
