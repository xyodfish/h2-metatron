"""Low-rank adapters for a frozen SuperMimic MLP policy."""

from __future__ import annotations

import copy
import hashlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable low-rank weight delta."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 8.0) -> None:
        super().__init__()
        if rank <= 0 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("LoRA rank and alpha must be positive")

        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.base.requires_grad_(False)
        self.lora_a = nn.Parameter(
            torch.empty(
                self.rank,
                base.in_features,
                device=base.weight.device,
                dtype=base.weight.dtype,
            )
        )
        self.lora_b = nn.Parameter(
            torch.zeros(
                base.out_features,
                self.rank,
                device=base.weight.device,
                dtype=base.weight.dtype,
            )
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base = self.base(inputs)
        update = F.linear(F.linear(inputs, self.lora_a), self.lora_b)
        return base + self.scale * update

    def delta_weight(self) -> torch.Tensor:
        return self.scale * (self.lora_b @ self.lora_a)


def inject_decoder_lora(policy: nn.Module, rank: int = 8, alpha: float = 8.0) -> list[LoRALinear]:
    """Freeze a policy and adapt every linear layer in its decoder."""
    if not isinstance(policy.dec, nn.Sequential):
        raise TypeError("SuperMimic policy decoder must be nn.Sequential")

    policy.requires_grad_(False)
    adapters = []
    for index, module in enumerate(policy.dec):
        if isinstance(module, nn.Linear):
            adapter = LoRALinear(module, rank=rank, alpha=alpha)
            policy.dec[index] = adapter
            adapters.append(adapter)

    if not adapters:
        raise ValueError("SuperMimic policy decoder has no linear layers")

    return adapters


def adapter_parameters(policy: nn.Module) -> list[nn.Parameter]:
    parameters = []
    for module in policy.modules():
        if isinstance(module, LoRALinear):
            parameters.extend((module.lora_a, module.lora_b))

    if not parameters:
        raise ValueError("Policy has no LoRA adapters")

    return parameters


def adapter_state_dict(policy: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor
        for name, tensor in policy.state_dict().items()
        if name.endswith("lora_a") or name.endswith("lora_b")
    }


def load_adapter_state_dict(policy: nn.Module, state: dict[str, torch.Tensor]) -> None:
    expected = set(adapter_state_dict(policy))
    if set(state) != expected:
        missing = sorted(expected - set(state))
        extra = sorted(set(state) - expected)
        raise ValueError(f"LoRA state mismatch: missing={missing}, extra={extra}")

    current = policy.state_dict()
    current.update(state)
    policy.load_state_dict(current)


def merged_policy(policy: nn.Module) -> nn.Module:
    """Return a standard Policy copy with every LoRA delta folded into its base."""
    merged = copy.deepcopy(policy)
    for index, module in enumerate(merged.dec):
        if not isinstance(module, LoRALinear):
            continue

        linear = nn.Linear(
            module.base.in_features,
            module.base.out_features,
            bias=module.base.bias is not None,
            device=module.base.weight.device,
            dtype=module.base.weight.dtype,
        )
        with torch.no_grad():
            linear.weight.copy_(module.base.weight + module.delta_weight())
            if module.base.bias is not None:
                linear.bias.copy_(module.base.bias)

        linear.requires_grad_(False)
        merged.dec[index] = linear

    return merged


def frozen_policy_forward(
    policy: nn.Module,
    obs_hist: torch.Tensor,
    goal: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the exact frozen actor embedded below the LoRA adapters."""
    from src.algorithms.supermimic.networks import AMP_DTYPE, run_mlp

    latent = torch.tanh(run_mlp(policy.enc, policy.goal_norm(goal)))
    features = torch.cat((latent, policy.obs_norm(obs_hist).flatten(-2)), -1)
    if AMP_DTYPE is None:
        for module in policy.dec:
            features = module.base(features) if isinstance(module, LoRALinear) else module(features)

        return features

    with torch.autocast("cuda", dtype=AMP_DTYPE):
        for module in policy.dec:
            features = module.base(features) if isinstance(module, LoRALinear) else module(features)

    return features.float()


def frozen_base_state_dict(policy: nn.Module) -> dict[str, torch.Tensor]:
    """Recover the original Policy state dict without any LoRA delta."""
    base = copy.deepcopy(policy)
    for index, module in enumerate(base.dec):
        if not isinstance(module, LoRALinear):
            continue

        linear = nn.Linear(
            module.base.in_features,
            module.base.out_features,
            bias=module.base.bias is not None,
            device=module.base.weight.device,
            dtype=module.base.weight.dtype,
        )
        with torch.no_grad():
            linear.weight.copy_(module.base.weight)
            if module.base.bias is not None:
                linear.bias.copy_(module.base.bias)

        base.dec[index] = linear

    return base.state_dict()


def state_dict_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())

    return digest.hexdigest()
