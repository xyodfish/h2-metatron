import torch
from h2_metatron.initial_pelvis import (
    InitialPelvisFrame,
    encode_initial_pelvis_goals,
    position_metrics,
)
from h2_metatron.goal_contract import sample_target_plan


def test_drag_stays_fixed_while_pelvis_moves_and_turns():
    yaw90 = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    frame = InitialPelvisFrame.capture(torch.tensor([2.0, 3.0, 1.0]), yaw90)
    target = frame.positions(torch.tensor([2.0, 3.5, 1.1]))
    moved = frame.positions(torch.tensor([2.0, 3.2, 1.0]))
    torch.testing.assert_close(target - moved, torch.tensor([0.3, 0.0, 0.1]))
    pos = moved.expand(1, 5, 3)
    rot = frame.rotations(torch.eye(3)).expand(1, 5, 3, 3)
    plan = sample_target_plan(
        1, "cpu", profile_probabilities=(1, 0, 0), stream_probability=1
    )
    goals = target.expand(1, 5, 5, 3)
    encoded, _ = encode_initial_pelvis_goals(
        pos, rot, goals, rot[:, None].expand(1, 5, 5, 3, 3), plan
    )
    torch.testing.assert_close(
        encoded[0, 0, :3], torch.tensor([0.0, 0.3, 0.1]), atol=1e-6, rtol=0
    )


def test_only_visible_positions_contribute():
    actual = torch.zeros(2, 5, 3)
    target = actual.clone()
    target[0, 1, 2] = 0.1
    target[1, 0, 1] = 0.2
    mask = torch.zeros(2, 5, dtype=torch.bool)
    mask[0, 1] = mask[1, 0] = True
    result = position_metrics(actual, target, mask)
    assert result["mean_cm"] == 15 and result["active_point_frames"] == 2
    assert result["by_point_mean_cm"] == [20, 10, None, None, None]
    assert position_metrics(actual, target, ~torch.ones_like(mask))["mean_cm"] is None
