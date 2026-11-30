from types import SimpleNamespace

import torch

from h2_metatron.mjlab_runtime import H2MetatronMJLabRuntime


def test_centered_encoder_at_rest_recovers_physical_angles_and_imu_tilt():
    neutral = torch.linspace(-0.5, 0.5, 31)
    runtime = SimpleNamespace(mdp=SimpleNamespace(default_q=neutral))
    obs = torch.zeros(1, 105)
    obs[:, 65:68] = torch.tensor([0.0, -0.6, -0.8])
    snapshot = H2MetatronMJLabRuntime._sensor_snapshot(runtime, (), obs)
    torch.testing.assert_close(snapshot["joint_position"][0], neutral)
    torch.testing.assert_close(snapshot["root_rotation"][0, 2], -obs[0, 65:68])


def test_tracking_failure_handles_horizontal_drift_and_low_pose_foot_xy():
    reference = torch.zeros(2, 5, 3)
    root = torch.tensor([[0., 0., 1.], [0., 0., 0.3]])
    indices = torch.arange(2)
    motion = SimpleNamespace(body_p=reference, root_p=root, clip_id=indices, clip_start=indices)
    runtime = SimpleNamespace(metatron_motion=motion, conditionable_indices=torch.arange(5))
    actual = reference.clone()
    actual[:, 3, 0] = 0.4
    failed = H2MetatronMJLabRuntime.tracking_failure(runtime, actual, indices, torch.tensor([6, 6]))
    assert failed.tolist() == [True, False]
