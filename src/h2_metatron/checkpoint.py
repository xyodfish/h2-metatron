"""Atomic Metatron checkpoints with fail-closed contract validation."""

from __future__ import annotations

import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch import nn


CHECKPOINT_SCHEMA = "xee.h2-metatron.student.v1"


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()

    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint contains CUDA RNG state but CUDA is unavailable")

        torch.cuda.set_rng_state_all(state["torch_cuda"])


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())

        os.replace(temporary, target)
        directory_fd = os.open(target.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def save_training_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    completed_updates: int,
    contract: dict[str, Any],
    runtime_state: dict[str, Any],
) -> None:
    if completed_updates < 0:
        raise ValueError("completed_updates must be nonnegative")

    atomic_torch_save(
        {
            "schema": CHECKPOINT_SCHEMA,
            "completed_updates": int(completed_updates),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "contract": contract,
            "runtime_state": runtime_state,
            "rng_state": capture_rng_state(),
        },
        path,
    )


def load_training_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    expected_contract: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    if checkpoint.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("checkpoint schema does not match H2 Metatron")

    if checkpoint.get("contract") != expected_contract:
        raise ValueError("checkpoint training contract differs from the active run")

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    restore_rng_state(checkpoint["rng_state"])
    return int(checkpoint["completed_updates"]), checkpoint["runtime_state"]
