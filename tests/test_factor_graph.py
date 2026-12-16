"""Sim(3) pose graph: analytic Jacobians of Eq. 6 and a synthetic loop closure."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

gtsam = pytest.importorskip("gtsam")

from kv_slam.config import KVSLAMConfig  # noqa: E402
from kv_slam.factor_graph import (  # noqa: E402
    Sim3FactorGraph,
    _kv_slam_between_error,
    gtsam_to_sim3_pose,
    sim3_pose_to_gtsam,
)
from kv_slam.geometry import Sim3Pose  # noqa: E402


def random_sim3(rng: np.random.Generator) -> Sim3Pose:
    return Sim3Pose(
        R=Rotation.random(random_state=rng).as_matrix(),
        t=rng.normal(0, 3.0, size=3),
        s=float(np.exp(rng.uniform(-0.5, 0.5))),
    )


def test_gtsam_conversion_keeps_the_action_on_points():
    rng = np.random.default_rng(0)
    pose, p = random_sim3(rng), rng.normal(size=3)
    converted = sim3_pose_to_gtsam(pose)
    np.testing.assert_allclose(converted.transformFrom(p), pose.s * pose.R @ p + pose.t, atol=1e-10)
    back = gtsam_to_sim3_pose(converted)
    np.testing.assert_allclose(back.R, pose.R, atol=1e-10)
    np.testing.assert_allclose(back.t, pose.t, atol=1e-10)
    assert back.s == pytest.approx(pose.s)


# The residual Jacobian uses a series for small residuals and differences for large ones.
@pytest.mark.parametrize("residual_sigma", [0.02, 0.15, 0.6])
@pytest.mark.parametrize("seed", range(3))
def test_jacobians_match_finite_differences(seed, residual_sigma):
    rng = np.random.default_rng(seed)
    S_i, S_j = (sim3_pose_to_gtsam(random_sim3(rng)) for _ in range(2))
    gamma_i, gamma_j = np.exp(rng.uniform(-0.3, 0.3, size=2))
    b = float(rng.uniform(-0.2, 0.2))

    def scaled(S, gamma):
        return S.compose(gtsam.Similarity3(gtsam.Rot3(), np.zeros(3), gamma * np.exp(b)))

    noise_free = scaled(S_i, gamma_i).between(scaled(S_j, gamma_j))
    Z = noise_free.compose(gtsam.Similarity3.Expmap(rng.normal(0, residual_sigma, size=7)))

    keys = [gtsam.symbol("x", 0), gtsam.symbol("x", 1), gtsam.symbol("b", 0)]
    factor = gtsam.CustomFactor(
        gtsam.noiseModel.Isotropic.Sigma(7, 1.0), keys, lambda this, values, jacobians: np.zeros(7)
    )

    def residual(d_i=np.zeros(7), d_j=np.zeros(7), d_b=0.0, jacobians=None):
        values = gtsam.Values()
        values.insert(keys[0], S_i.retract(d_i))
        values.insert(keys[1], S_j.retract(d_j))
        values.insert(keys[2], np.array([b + d_b]))
        return _kv_slam_between_error(Z.inverse(), gamma_i, gamma_j, factor, values, jacobians)

    analytic = [None, None, None]
    residual(jacobians=analytic)

    eps = 1e-6
    basis = np.eye(7) * eps
    fd_i = np.stack([(residual(d_i=e) - residual(d_i=-e)) / (2 * eps) for e in basis], axis=1)
    fd_j = np.stack([(residual(d_j=e) - residual(d_j=-e)) / (2 * eps) for e in basis], axis=1)
    fd_b = ((residual(d_b=eps) - residual(d_b=-eps)) / (2 * eps)).reshape(7, 1)
    for J, J_fd in zip(analytic, (fd_i, fd_j, fd_b)):
        np.testing.assert_allclose(J, J_fd, atol=1e-5)


def test_loop_closure_removes_drift():
    """A circle of 40 keyframes with 1.5 % scale and 0.015 rad yaw drift per step."""
    n = 40
    truth = []
    for i in range(n):
        a = 2.0 * np.pi * i / n
        center = np.array([5.0 * np.sin(a), 0.0, 5.0 * (1.0 - np.cos(a))])
        truth.append(Sim3Pose(Rotation.from_euler("y", -a).as_matrix(), center, 1.0))

    R_drift = Rotation.from_euler("y", 0.015).as_matrix()
    drifted = [Sim3Pose.identity()]
    for i in range(1, n):
        rel = truth[i - 1].inv().compose(truth[i])
        drifted.append(drifted[-1].compose(Sim3Pose(rel.R @ R_drift, rel.t * 1.015, 1.015)))

    graph = Sim3FactorGraph(KVSLAMConfig())
    graph.add_initial_keyframes(list(range(6)), drifted[:6], np.stack([p.to_se3_matrix() for p in drifted[:6]]))
    for i in range(6, n):
        rel = drifted[i - 1].inv().compose(drifted[i])
        graph.add_mapping_inference(
            new_kf_id=i,
            new_kf_init_pose=drifted[i],
            support_kf_ids=[i - 1],
            local_poses_support=np.eye(4)[None],
            local_pose_new=rel.to_se3_matrix(),
            gammas_support=[rel.s],
        )
    loop = truth[0].inv().compose(truth[-1])
    graph.add_loop_closure(0, n - 1, np.eye(4), loop.to_se3_matrix(), gamma_i=1.0, gamma_j=1.0)
    optimized = graph.optimize()

    def rmse(poses):
        return np.sqrt(np.mean([np.sum((poses[i].t - truth[i].t) ** 2) for i in range(n)]))

    assert not graph.has_pending_updates()
    assert rmse(optimized) < 0.5 * rmse(drifted)
