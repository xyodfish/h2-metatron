"""H2 implementation of the official Metatron spherical conditional VAE."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from .input_builder import PriorInputs
from .privileged_contract import PrivilegedPosteriorInputs


@dataclass(frozen=True)
class MetatronModelConfig:
    current_state_dim: int = 144
    history_token_dim: int = 145
    global_pose_dim: int = 60
    global_mask_dim: int = 14
    local_pose_dim: int = 45
    local_mask_dim: int = 10
    style_pose_dim: int = 45
    style_velocity_dim: int = 30
    style_mask_dim: int = 11
    posterior_input_dim: int = 2560
    action_dim: int = 31
    token_dim: int = 1024
    latent_dim: int = 64
    transformer_layers: int = 6
    transformer_heads: int = 4
    transformer_ff_dim: int = 4096
    dropout: float = 0.0


@dataclass(frozen=True)
class MetatronOutputs:
    action: Tensor
    prior_mu: Tensor
    prior_logvar: Tensor
    prior_latent: Tensor
    solution_features: Tensor
    privileged_action: Tensor | None = None
    encoder_mu: Tensor | None = None
    encoder_logvar: Tensor | None = None
    privileged_mu: Tensor | None = None
    privileged_latent: Tensor | None = None
    privileged_solution_features: Tensor | None = None


class RunningNormalizer(nn.Module):
    def __init__(self, width: int, clamp_value: float = 5.0) -> None:
        super().__init__()
        self.clamp_value = float(clamp_value)
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("variance", torch.ones(width))
        self.register_buffer("count", torch.tensor(0.0))

    @torch.no_grad()
    def update(self, value: Tensor) -> None:
        flat = value.reshape(-1, value.shape[-1])
        if flat.numel() == 0:
            return

        batch_count = value.new_tensor(float(flat.shape[0]))
        batch_mean = flat.mean(0)
        batch_variance = flat.var(0, unbiased=False)
        if self.count == 0:
            self.mean.copy_(batch_mean)
            self.variance.copy_(batch_variance.clamp_min(1.0e-8))
            self.count.copy_(batch_count)
            return

        total = self.count + batch_count
        delta = batch_mean - self.mean
        new_mean = self.mean + delta * batch_count / total
        first_moment = self.variance * self.count
        second_moment = batch_variance * batch_count
        correction = delta.square() * self.count * batch_count / total
        self.mean.copy_(new_mean)
        self.variance.copy_(((first_moment + second_moment + correction) / total).clamp_min(1.0e-8))
        self.count.copy_(total)

    def forward(self, value: Tensor) -> Tensor:
        normalized = (value - self.mean) * torch.rsqrt(self.variance + 1.0e-8)
        return normalized.clamp(-self.clamp_value, self.clamp_value)


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, widths: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = input_dim
        for next_width in widths:
            layers.extend((nn.Linear(width, next_width), nn.SiLU()))
            width = next_width

        layers.append(nn.Linear(width, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, value: Tensor) -> Tensor:
        return self.network(value)


class MetatronStudent(nn.Module):
    """Deployable prior, residual privileged posterior, and one shared decoder."""

    def __init__(self, config: MetatronModelConfig = MetatronModelConfig()) -> None:
        super().__init__()
        self.config = config
        token_widths = (config.token_dim,) * 3
        head_widths = (512, 256, 128)

        self.current_normalizer = RunningNormalizer(config.current_state_dim)
        self.history_normalizer = RunningNormalizer(config.history_token_dim)
        self.global_pose_normalizer = RunningNormalizer(config.global_pose_dim)
        self.local_pose_normalizer = RunningNormalizer(config.local_pose_dim)
        self.style_pose_normalizer = RunningNormalizer(config.style_pose_dim)
        self.style_velocity_normalizer = RunningNormalizer(config.style_velocity_dim)
        self.posterior_normalizer = RunningNormalizer(config.posterior_input_dim)
        self.decoder_state_normalizer = RunningNormalizer(config.current_state_dim)

        self.current_encoder = MLP(
            config.current_state_dim, config.token_dim, token_widths
        )
        self.history_encoder = MLP(
            config.history_token_dim, config.token_dim, token_widths
        )
        self.global_encoder = MLP(
            config.global_pose_dim + config.global_mask_dim + 1,
            config.token_dim,
            token_widths,
        )
        self.local_encoder = MLP(
            config.local_pose_dim + config.local_mask_dim + 1,
            config.token_dim,
            token_widths,
        )
        self.style_encoder = MLP(
            config.style_pose_dim + config.style_mask_dim + config.style_velocity_dim,
            config.token_dim,
            token_widths,
        )
        self.velocity_encoder = MLP(3, config.token_dim, token_widths)
        layer = nn.TransformerEncoderLayer(
            d_model=config.token_dim,
            nhead=config.transformer_heads,
            dim_feedforward=config.transformer_ff_dim,
            dropout=config.dropout,
            activation=functional.silu,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=config.transformer_layers
        )
        self.prior_mu_head = MLP(
            config.token_dim, config.latent_dim, head_widths
        )
        self.prior_logvar_head = MLP(
            config.token_dim, config.latent_dim, head_widths
        )

        self.posterior_encoder = MLP(
            config.posterior_input_dim, config.token_dim, token_widths
        )
        self.encoder_mu_head = MLP(
            config.token_dim, config.latent_dim, head_widths
        )
        self.encoder_logvar_head = MLP(
            config.token_dim, config.latent_dim, head_widths
        )

        self.solution_encoder = MLP(
            config.latent_dim, config.latent_dim, head_widths
        )
        self.action_decoder = MLP(
            config.current_state_dim + config.latent_dim,
            config.action_dim,
            token_widths,
        )

    @torch.no_grad()
    def update_normalizers(
        self,
        prior: PriorInputs,
        posterior: PrivilegedPosteriorInputs | None = None,
    ) -> None:
        """Update every train-time normalizer once from an observed batch."""
        current_state = prior.current.concatenated
        self.current_normalizer.update(current_state)
        self.decoder_state_normalizer.update(current_state)
        self.history_normalizer.update(prior.history)
        self.global_pose_normalizer.update(prior.global_target_poses)
        self.local_pose_normalizer.update(prior.local_target_poses)
        self.style_pose_normalizer.update(prior.style.poses)
        self.style_velocity_normalizer.update(prior.style.velocities)
        if posterior is not None:
            self.posterior_normalizer.update(posterior.concatenated)

    @staticmethod
    def sample_spherical_latent(mean: Tensor, logvar: Tensor, noise: Tensor) -> Tensor:
        latent = mean + torch.exp(0.5 * logvar) * noise
        fallback = torch.zeros_like(latent)
        fallback[..., 0] = 1.0
        return torch.where(
            latent.norm(dim=-1, keepdim=True) <= 1.0e-8,
            fallback,
            functional.normalize(latent, dim=-1),
        )

    @staticmethod
    def _masked_mean(values: Tensor, masks: Tensor) -> Tensor:
        visible = masks.bool().unsqueeze(-1)
        total = values.masked_fill(~visible, 0).sum(1)
        return total / visible.sum(1).clamp_min(1)

    def _prior_distribution(self, inputs: PriorInputs) -> tuple[Tensor, Tensor]:
        current_state = inputs.current.concatenated
        current_token = self.current_encoder(self.current_normalizer(current_state))
        history_tokens = self.history_encoder(
            self.history_normalizer(inputs.history)
        )
        global_tokens = self.global_encoder(
            torch.cat(
                (
                    self.global_pose_normalizer(inputs.global_target_poses),
                    inputs.global_target_masks.to(current_state.dtype),
                    inputs.global_target_times.unsqueeze(-1),
                ),
                dim=-1,
            )
        )
        local_tokens = self.local_encoder(
            torch.cat(
                (
                    self.local_pose_normalizer(inputs.local_target_poses),
                    inputs.local_target_masks.to(current_state.dtype),
                    inputs.local_target_times.unsqueeze(-1),
                ),
                dim=-1,
            )
        )
        style_tokens = self.style_encoder(
            torch.cat(
                (
                    self.style_pose_normalizer(inputs.style.poses),
                    inputs.style.condition_masks.to(current_state.dtype),
                    self.style_velocity_normalizer(inputs.style.velocities),
                ),
                dim=-1,
            )
        )
        style_token = self._masked_mean(style_tokens, inputs.style.frame_masks)
        velocity_token = self.velocity_encoder(
            torch.cat(
                (
                    inputs.velocity_command,
                    inputs.velocity_command_mask.to(current_state.dtype),
                ),
                dim=-1,
            )
        )
        tokens = torch.cat(
            (
                current_token[:, None],
                history_tokens,
                global_tokens,
                local_tokens,
                style_token[:, None],
                velocity_token[:, None],
            ),
            dim=1,
        )
        always_valid = torch.ones(
            current_state.shape[0],
            1 + history_tokens.shape[1],
            dtype=torch.bool,
            device=current_state.device,
        )
        valid = torch.cat(
            (
                always_valid,
                inputs.global_target_frame_masks,
                inputs.local_target_frame_masks,
                inputs.style.frame_masks.any(-1, keepdim=True),
                inputs.velocity_command_mask.bool(),
            ),
            dim=1,
        )
        goal_features = functional.silu(
            self.transformer(tokens, src_key_padding_mask=~valid)[:, 0]
        )
        return self.prior_mu_head(goal_features), self.prior_logvar_head(goal_features)

    def _decode(self, current_state: Tensor, latent: Tensor) -> tuple[Tensor, Tensor]:
        solution_features = self.solution_encoder(latent)
        action = self.action_decoder(
            torch.cat(
                (self.decoder_state_normalizer(current_state), solution_features),
                dim=-1,
            )
        )
        return action, solution_features

    def forward(
        self,
        prior: PriorInputs,
        vae_noise: Tensor,
        posterior: PrivilegedPosteriorInputs | None = None,
    ) -> MetatronOutputs:
        prior_mu, prior_logvar = self._prior_distribution(prior)
        prior_latent = self.sample_spherical_latent(
            prior_mu, prior_logvar, vae_noise
        )
        current_state = prior.current.concatenated
        action, solution_features = self._decode(current_state, prior_latent)
        if posterior is None:
            return MetatronOutputs(
                action=action,
                prior_mu=prior_mu,
                prior_logvar=prior_logvar,
                prior_latent=prior_latent,
                solution_features=solution_features,
            )

        privileged = self.posterior_normalizer(posterior.concatenated)
        privileged_features = self.posterior_encoder(privileged)
        encoder_mu = self.encoder_mu_head(privileged_features)
        encoder_logvar = self.encoder_logvar_head(privileged_features)
        privileged_mu = prior_mu + encoder_mu
        privileged_latent = self.sample_spherical_latent(
            privileged_mu, encoder_logvar, vae_noise
        )
        privileged_action, privileged_solution_features = self._decode(
            current_state, privileged_latent
        )
        return MetatronOutputs(
            action=action,
            prior_mu=prior_mu,
            prior_logvar=prior_logvar,
            prior_latent=prior_latent,
            solution_features=solution_features,
            privileged_action=privileged_action,
            encoder_mu=encoder_mu,
            encoder_logvar=encoder_logvar,
            privileged_mu=privileged_mu,
            privileged_latent=privileged_latent,
            privileged_solution_features=privileged_solution_features,
        )
