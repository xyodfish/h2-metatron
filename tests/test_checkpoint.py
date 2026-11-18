from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from h2_metatron.checkpoint import (
    load_training_checkpoint,
    save_training_checkpoint,
)


def test_checkpoint_round_trip_restores_model_optimizer_and_update(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = nn.Linear(3, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=2.0e-5)
    loss = model(torch.ones(4, 3)).square().mean()
    loss.backward()
    optimizer.step()
    saved_parameters = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    path = tmp_path / "model_000001.pt"
    contract = {"teacher_sha256": "fixed", "action": "31d"}
    save_training_checkpoint(
        path,
        model,
        optimizer,
        completed_updates=1,
        contract=contract,
        runtime_state={"episode_noise": torch.ones(2, 4)},
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

    completed, runtime = load_training_checkpoint(
        path,
        model,
        optimizer,
        expected_contract=contract,
    )
    assert completed == 1
    torch.testing.assert_close(runtime["episode_noise"], torch.ones(2, 4))
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, saved_parameters[name])


def test_checkpoint_rejects_contract_drift(tmp_path: Path) -> None:
    model = nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters())
    path = tmp_path / "model.pt"
    save_training_checkpoint(
        path,
        model,
        optimizer,
        completed_updates=0,
        contract={"action": "31d"},
        runtime_state={},
    )
    try:
        load_training_checkpoint(
            path,
            model,
            optimizer,
            expected_contract={"action": "29d"},
        )
    except ValueError as error:
        assert "contract" in str(error)
    else:
        raise AssertionError("contract drift must fail closed")
