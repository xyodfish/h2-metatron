from __future__ import annotations

import torch

from h2_metatron.goal_contract import (
    NUM_FUTURE_SLOTS,
    TargetPlan,
    build_global_goal_features,
    build_local_goal_features,
    rebase_target_frames,
    sample_target_plan,
)


BODY_IDS = torch.tensor((0, 1, 2, 3, 4))


def identity_rotations(*leading: int) -> torch.Tensor:
    return torch.eye(3).expand(*leading, 3, 3).clone()


def test_dense_and_sparse_profiles_match_official_visibility_rules() -> None:
    dense = sample_target_plan(
        32,
        "cpu",
        torch.Generator().manual_seed(1),
        profile_probabilities=(1.0, 0.0, 0.0),
        stream_probability=1.0,
    )
    assert dense.body_masks.all()
    assert dense.frame_masks.all()
    assert dense.anchor_translation_masks.all()
    assert dense.anchor_rotation_masks[..., 0].all()
    assert not dense.anchor_rotation_masks[..., 1].any()

    sparse = sample_target_plan(
        64,
        "cpu",
        torch.Generator().manual_seed(2),
        profile_probabilities=(0.0, 0.0, 1.0),
        stream_probability=1.0,
    )
    assert torch.equal(sparse.frame_masks.sum(-1), torch.ones(64, dtype=torch.long))
    property_counts = sparse.body_masks.flatten(1).sum(-1)
    assert ((property_counts == 1) | (property_counts == 2)).all()


def test_rebase_quantizes_and_clamps_at_clip_end() -> None:
    plan = sample_target_plan(
        2,
        "cpu",
        torch.Generator().manual_seed(3),
        profile_probabilities=(1.0, 0.0, 0.0),
        stream_probability=1.0,
    )
    timed = rebase_target_frames(torch.tensor((10, 98)), torch.tensor((200, 100)), plan)
    assert (timed.frames[0] > 10).all()
    assert (timed.frames[1] <= 100).all()
    assert torch.allclose(
        timed.time_offsets, (timed.frames - torch.tensor((10, 98))[:, None]) * 0.02
    )


def test_hidden_first_deadline_controls_countdown_and_rebase():
    plan = sample_target_plan(1, "cpu", stream_probability=0)
    plan.offsets_seconds[0] = torch.arange(1, 6) * 0.2
    for step, deadline in ((0, 110), (1, 110), (9, 110), (10, 120)):
        timed = rebase_target_frames(torch.tensor([100+step]), torch.tensor([200]),
                                     plan, episode_step=torch.tensor([step]))
        assert timed.frames[0, 0] == deadline
        assert torch.isclose(timed.time_offsets[0, 0], torch.tensor((deadline-100-step)*0.02))


def test_hidden_global_targets_cannot_change_features() -> None:
    batch, bodies = 2, 5
    current_position = torch.zeros(batch, bodies, 3)
    current_rotation = identity_rotations(batch, bodies)
    target_position = torch.randn(batch, NUM_FUTURE_SLOTS, bodies, 3)
    target_rotation = identity_rotations(batch, NUM_FUTURE_SLOTS, bodies)
    masks = torch.zeros(batch, NUM_FUTURE_SLOTS, 5, 2, dtype=torch.bool)
    masks[..., 0, :] = True
    plan = TargetPlan(
        offsets_seconds=torch.ones(batch, NUM_FUTURE_SLOTS),
        body_masks=masks,
        frame_masks=masks.flatten(2).any(-1),
        profile_ids=torch.ones(batch, dtype=torch.long),
        anchor_translation_masks=torch.ones(batch, NUM_FUTURE_SLOTS, 2, dtype=torch.bool),
        anchor_rotation_masks=torch.tensor((True, False)).expand(batch, NUM_FUTURE_SLOTS, -1),
    )
    first, _ = build_global_goal_features(
        current_position,
        current_rotation,
        target_position,
        target_rotation,
        BODY_IDS,
        plan,
    )
    modified = target_position.clone()
    modified[..., 1:, :2] += 1000.0
    second, _ = build_global_goal_features(
        current_position,
        current_rotation,
        modified,
        target_rotation,
        BODY_IDS,
        plan,
    )
    torch.testing.assert_close(first, second)


def test_global_grounding_intentionally_uses_hidden_body_height() -> None:
    batch, bodies = 1, 5
    current_position = torch.zeros(batch, bodies, 3)
    current_rotation = identity_rotations(batch, bodies)
    target_position = torch.zeros(batch, NUM_FUTURE_SLOTS, bodies, 3)
    target_position[..., 0, 2] = 1.0
    target_rotation = identity_rotations(batch, NUM_FUTURE_SLOTS, bodies)
    masks = torch.zeros(batch, NUM_FUTURE_SLOTS, 5, 2, dtype=torch.bool)
    masks[..., 0, 0] = True
    plan = TargetPlan(
        offsets_seconds=torch.ones(batch, NUM_FUTURE_SLOTS),
        body_masks=masks,
        frame_masks=masks.flatten(2).any(-1),
        profile_ids=torch.ones(batch, dtype=torch.long),
        anchor_translation_masks=torch.tensor((False, True)).expand(
            batch, NUM_FUTURE_SLOTS, -1
        ),
        anchor_rotation_masks=torch.zeros(
            batch, NUM_FUTURE_SLOTS, 2, dtype=torch.bool
        ),
    )
    first, _ = build_global_goal_features(
        current_position,
        current_rotation,
        target_position,
        target_rotation,
        BODY_IDS,
        plan,
    )
    changed = target_position.clone()
    changed[..., 1, 2] = -2.0
    second, _ = build_global_goal_features(
        current_position,
        current_rotation,
        changed,
        target_rotation,
        BODY_IDS,
        plan,
    )
    assert not torch.equal(first, second)


def test_local_targets_ignore_world_translation() -> None:
    batch, bodies = 2, 5
    target_position = torch.randn(batch, NUM_FUTURE_SLOTS, bodies, 3)
    target_rotation = identity_rotations(batch, NUM_FUTURE_SLOTS, bodies)
    plan = sample_target_plan(
        batch,
        "cpu",
        torch.Generator().manual_seed(4),
        profile_probabilities=(1.0, 0.0, 0.0),
        stream_probability=1.0,
    )
    first, masks = build_local_goal_features(
        target_position, target_rotation, BODY_IDS, plan
    )
    second, _ = build_local_goal_features(
        target_position + torch.tensor((20.0, -7.0, 3.0)),
        target_rotation,
        BODY_IDS,
        plan,
    )
    assert masks.shape == (batch, NUM_FUTURE_SLOTS, 10)
    torch.testing.assert_close(first, second, atol=2.0e-6, rtol=0)
