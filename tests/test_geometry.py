"""Alignment of a local inference frame, depth ratios and pointmap fusion."""

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from kv_slam.geometry import (
    Sim3Pose,
    compute_depth_scale_ratio,
    estimate_local_to_world_sim3,
    fuse_pointmap_in_place,
    umeyama_alignment,
)

T_WG = Sim3Pose(Rotation.from_euler("xyz", [0.2, -0.4, 0.3]).as_matrix(), np.array([1.0, -2.0, 0.5]), 1.4)


def local_poses(centers: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(1)
    poses = np.repeat(np.eye(4)[None], len(centers), axis=0)
    poses[:, :3, :3] = Rotation.from_rotvec(rng.normal(0, 0.3, size=(len(centers), 3))).as_matrix()
    poses[:, :3, 3] = centers
    return poses


def test_umeyama_recovers_a_sim3():
    src = np.random.default_rng(0).normal(size=(20, 3))
    R, t, s = umeyama_alignment(src, T_WG.s * src @ T_WG.R.T + T_WG.t)
    np.testing.assert_allclose(R, T_WG.R, atol=1e-9)
    np.testing.assert_allclose(t, T_WG.t, atol=1e-9)
    assert s == pytest.approx(T_WG.s)


@pytest.mark.parametrize(
    "centers",
    [
        np.random.default_rng(2).normal(size=(8, 3)),  # well spread
        np.linspace(0, 1, 8)[:, None] * np.array([[1.0, 0.5, 0.0]]),  # on a line
        np.zeros((8, 3)),  # rotation only
        np.array([[0.3, 0.1, 0.2]]),  # a single keyframe
    ],
)
def test_local_to_world_alignment(centers):
    local = local_poses(centers)
    world = [T_WG.compose_se3(T) for T in local]
    est = estimate_local_to_world_sim3(local, world, ref_scale=T_WG.s)
    np.testing.assert_allclose(est.R, T_WG.R, atol=1e-8)
    np.testing.assert_allclose(est.t, T_WG.t, atol=1e-8)
    assert est.s == pytest.approx(T_WG.s)


def plane(depth: float) -> torch.Tensor:
    v, u = torch.meshgrid(torch.linspace(-0.5, 0.5, 24), torch.linspace(-0.5, 0.5, 32), indexing="ij")
    return torch.stack((u, v, torch.ones_like(u)), dim=-1) * depth


def test_depth_scale_ratio_ignores_unconfident_pixels():
    stored, new = plane(3.0), plane(2.0)
    conf = torch.ones(24, 32)
    new[:10] *= 5.0
    conf_new = conf.clone()
    conf_new[:10] = 0.01
    assert compute_depth_scale_ratio(stored, conf, new, conf_new) == pytest.approx(1.5)


def test_fusion_averages_agreeing_pixels_only():
    stored, conf = plane(2.0), torch.full((24, 32), 0.5)
    weight, count = conf.clone(), torch.ones(24, 32, dtype=torch.int32)
    new = plane(1.1)  # 2.2 after scaling by two, within 20 % of the stored depth
    new[0] *= 2.0  # disagrees, must be left alone
    fuse_pointmap_in_place(stored, weight, count, conf, new, torch.full((24, 32), 0.5), scale_s=2.0)
    torch.testing.assert_close(stored[1:, :, 2], torch.full((23, 32), 2.1))
    torch.testing.assert_close(stored[0, :, 2], torch.full((32,), 2.0))
    assert (count[1:] == 2).all() and (count[0] == 1).all()
    torch.testing.assert_close(conf, torch.full((24, 32), 0.5))
