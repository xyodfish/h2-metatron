from __future__ import annotations

import torch

from h2_metatron.input_builder import PriorInputs
from h2_metatron.losses import (
    cyclical_kl_coefficient,
    metatron_loss,
    residual_posterior_kl,
)
from h2_metatron.model import MetatronModelConfig, MetatronStudent
from h2_metatron.privileged_contract import PrivilegedPosteriorInputs
from h2_metatron.sensor_contract import CurrentSensorInputs
from h2_metatron.style_contract import StyleFeatures


def small_config() -> MetatronModelConfig:
    return MetatronModelConfig(
        token_dim=32,
        latent_dim=8,
        transformer_layers=2,
        transformer_heads=4,
        transformer_ff_dim=64,
    )


def fake_inputs(batch: int = 3) -> tuple[PriorInputs, PrivilegedPosteriorInputs]:
    current = CurrentSensorInputs(
        fk_max_coords_obs=torch.randn(batch, 45),
        reduced_coords_obs=torch.randn(batch, 68),
        last_action=torch.randn(batch, 31),
    )
    style_masks = torch.ones(batch, 5, 11, dtype=torch.bool)
    prior = PriorInputs(
        current=current,
        history=torch.randn(batch, 5, 145),
        global_target_poses=torch.randn(batch, 5, 60),
        global_target_masks=torch.ones(batch, 5, 14, dtype=torch.bool),
        global_target_times=torch.rand(batch, 5),
        global_target_frame_masks=torch.ones(batch, 5, dtype=torch.bool),
        local_target_poses=torch.randn(batch, 5, 45),
        local_target_masks=torch.ones(batch, 5, 10, dtype=torch.bool),
        local_target_times=torch.rand(batch, 5),
        local_target_frame_masks=torch.ones(batch, 5, dtype=torch.bool),
        style=StyleFeatures(
            poses=torch.randn(batch, 5, 45),
            velocities=torch.randn(batch, 5, 30),
            condition_masks=style_masks,
            frame_masks=torch.ones(batch, 5, dtype=torch.bool),
        ),
        velocity_command=torch.randn(batch, 2),
        velocity_command_mask=torch.ones(batch, 1, dtype=torch.bool),
    )
    posterior = PrivilegedPosteriorInputs(
        max_coords_obs=torch.randn(batch, 208),
        mimic_target_poses=torch.randn(batch, 2352),
    )
    return prior, posterior


def test_official_model_shape_contract_is_fixed() -> None:
    config = MetatronModelConfig()
    assert config.token_dim == 1024
    assert config.latent_dim == 64
    assert config.transformer_layers == 6
    assert config.transformer_heads == 4
    assert config.transformer_ff_dim == 4096
    assert config.posterior_input_dim == 2560
    assert config.action_dim == 31


def test_spherical_latent_has_deterministic_origin_fallback() -> None:
    latent = MetatronStudent.sample_spherical_latent(
        torch.zeros(2, 8), torch.zeros(2, 8), torch.zeros(2, 8)
    )
    torch.testing.assert_close(latent[:, 0], torch.ones(2))
    torch.testing.assert_close(latent[:, 1:], torch.zeros(2, 7))
    torch.testing.assert_close(latent.norm(dim=-1), torch.ones(2))


def test_prior_only_and_posterior_share_decoder_and_use_residual_mean() -> None:
    torch.manual_seed(1)
    model = MetatronStudent(small_config())
    prior, posterior = fake_inputs()
    noise = torch.randn(3, 8)
    deployable = model(prior, noise)
    training = model(prior, noise, posterior)
    assert deployable.action.shape == (3, 31)
    assert deployable.privileged_action is None
    assert training.privileged_action.shape == (3, 31)
    torch.testing.assert_close(
        training.privileged_mu, training.prior_mu + training.encoder_mu
    )
    assert model.action_decoder is model.action_decoder


def test_normalizers_update_once_from_prior_and_posterior() -> None:
    model = MetatronStudent(small_config())
    prior, posterior = fake_inputs(batch=3)
    model.update_normalizers(prior, posterior)
    assert model.current_normalizer.count.item() == 3
    assert model.decoder_state_normalizer.count.item() == 3
    assert model.history_normalizer.count.item() == 15
    assert model.global_pose_normalizer.count.item() == 15
    assert model.local_pose_normalizer.count.item() == 15
    assert model.style_pose_normalizer.count.item() == 15
    assert model.style_velocity_normalizer.count.item() == 15
    assert model.posterior_normalizer.count.item() == 3


def test_kl_schedule_matches_official_inclusive_cycle() -> None:
    assert cyclical_kl_coefficient(499) == 1.0e-4
    assert cyclical_kl_coefficient(500) == 1.0e-4
    assert cyclical_kl_coefficient(2000) == 1.0e-2
    assert cyclical_kl_coefficient(2001) == 1.0e-4


def test_full_loss_has_finite_gradients_on_every_trainable_path() -> None:
    torch.manual_seed(2)
    model = MetatronStudent(small_config())
    prior, posterior = fake_inputs(batch=2)
    outputs = model(prior, torch.randn(2, 8), posterior)
    losses = metatron_loss(
        outputs,
        torch.randn(2, 31),
        epoch=700,
        previous_privileged_action=torch.randn(2, 31),
        previous_solution_features=torch.randn(2, 8),
        previous_valid=torch.ones(2, dtype=torch.bool),
    )
    losses.total.backward()
    groups = (
        model.current_encoder,
        model.transformer,
        model.prior_mu_head,
        model.posterior_encoder,
        model.encoder_mu_head,
        model.solution_encoder,
        model.action_decoder,
    )
    for group in groups:
        gradients = [parameter.grad for parameter in group.parameters()]
        assert any(gradient is not None for gradient in gradients)
        assert all(
            gradient is None or torch.isfinite(gradient).all()
            for gradient in gradients
        )

    assert torch.isfinite(residual_posterior_kl(outputs)).all()
