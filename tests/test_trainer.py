from __future__ import annotations

import torch

from h2_metatron.model import MetatronStudent
from h2_metatron.trainer import supervised_update
from h2_metatron.training_batch import TrainingBatch

from test_model_and_losses import fake_inputs, small_config


def test_supervised_update_runs_two_mini_epochs() -> None:
    torch.manual_seed(13)
    model = MetatronStudent(small_config())
    optimizer = torch.optim.Adam(model.parameters(), lr=2.0e-5)
    prior, posterior = fake_inputs(batch=4)
    model.update_normalizers(prior, posterior)
    batch = TrainingBatch(
        prior=prior,
        posterior=posterior,
        episode_noise=torch.randn(4, 8),
        expert_raw_action=torch.randn(4, 31),
        previous_privileged_action=torch.randn(4, 31),
        previous_solution_features=torch.randn(4, 8),
        previous_valid=torch.tensor((False, True, True, True)),
    )
    metrics = supervised_update(
        model,
        optimizer,
        batch,
        epoch=0,
        mini_epochs=2,
        minibatch_size=2,
    )
    assert metrics.optimizer_steps == 4
    assert metrics.total_loss > 0
    assert metrics.gradient_norm > 0
    assert metrics.forward_seconds == 0
    assert metrics.backward_seconds == 0
    assert metrics.optimizer_seconds == 0
