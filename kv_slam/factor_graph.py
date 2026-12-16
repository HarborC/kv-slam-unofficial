import math
from functools import partial
from typing import Dict, List, Optional

import gtsam
import numpy as np

from .config import KVSLAMConfig
from .geometry import Sim3Pose


# Symbol helpers: X(i) for keyframe Sim(3) pose S_i, B(w) for inference log-scale log(beta_w)
def _pose_key(kf_id: int) -> int:
    return gtsam.symbol("x", kf_id)


def _beta_key(inf_id: int) -> int:
    return gtsam.symbol("b", inf_id)


def sim3_pose_to_gtsam(pose: Sim3Pose) -> gtsam.Similarity3:
    """Convert Sim3Pose (p -> s*R*p + t_world) to gtsam.Similarity3 (p -> s*(R*p + t_g)).
    In GTSAM, Similarity3(R, t_g, s) has t_g = t_world / s.
    """
    s = float(pose.s)
    t_g = np.asarray(pose.t, dtype=np.float64) / s
    return gtsam.Similarity3(gtsam.Rot3(pose.R), t_g, s)


def gtsam_to_sim3_pose(S: gtsam.Similarity3) -> Sim3Pose:
    """Convert gtsam.Similarity3 back to Sim3Pose (p -> s*R*p + t_world)."""
    s = float(S.scale())
    R = np.asarray(S.rotation().matrix(), dtype=np.float64)
    t_world = s * np.asarray(S.translation(), dtype=np.float64)
    return Sim3Pose(R=R, t=t_world, s=s)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def _sim3_ad_matrix(xi: np.ndarray) -> np.ndarray:
    """7x7 adjoint representation matrix ad(xi) in GTSAM's sim(3) tangent order [w(3), v(3), sigma(1)].
    Verified against GTSAM's Similarity3.Hat / Similarity3.Vee Lie bracket:
        [Hat(xi1), Hat(xi2)] = Hat(ad(xi1) @ xi2).
    """
    w = xi[0:3]
    v = xi[3:6]
    sig = float(xi[6])
    W = _skew(w)
    V = _skew(v)
    ad = np.zeros((7, 7), dtype=np.float64)
    # In GTSAM Similarity3::Hat([w, v, sig]) = [[W, v], [0, -sig]]:
    # [Hat(a), Hat(b)] = [[W_a W_b - W_b W_a, W_a v_b - W_b v_a - sig_b v_a + sig_a v_b], [0, 0]]
    # => w_out = w_a x w_b = W_a w_b
    # => v_out = W_a v_b + V_a w_b + sig_a v_b - v_a sig_b
    # => sig_out = 0
    ad[0:3, 0:3] = W
    ad[3:6, 0:3] = V
    ad[3:6, 3:6] = W + sig * np.eye(3, dtype=np.float64)
    ad[3:6, 6] = -v
    return ad


def _sim3_inv_right_jacobian(r: np.ndarray) -> np.ndarray:
    """Inverse right Jacobian J_r^{-1}(r) of GTSAM Similarity3.Logmap.
    Uses the series I + 1/2 ad(r) + 1/12 ad(r)^2 - 1/720 ad(r)^4 for small and moderate residuals,
    and central differences of Logmap(Exp(r) Exp(eps)) for large ones.
    """
    norm_r = float(np.linalg.norm(r))
    if norm_r < 1e-8:
        return np.eye(7, dtype=np.float64)
    if norm_r < 0.8:
        ad = _sim3_ad_matrix(r)
        ad2 = ad @ ad
        ad4 = ad2 @ ad2
        return np.eye(7, dtype=np.float64) + 0.5 * ad + (1.0 / 12.0) * ad2 - (1.0 / 720.0) * ad4
    E = gtsam.Similarity3.Expmap(r)
    J = np.zeros((7, 7), dtype=np.float64)
    eps = 1e-6
    for k in range(7):
        d = np.zeros(7, dtype=np.float64)
        d[k] = eps
        rp = gtsam.Similarity3.Logmap(E.compose(gtsam.Similarity3.Expmap(d)))
        rm = gtsam.Similarity3.Logmap(E.compose(gtsam.Similarity3.Expmap(-d)))
        J[:, k] = (rp - rm) / (2.0 * eps)
    return J


_E7 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
_ROT_ID = gtsam.Rot3()
_ZERO_3 = np.zeros(3, dtype=np.float64)


def _kv_slam_between_error(
    Z_inv: gtsam.Similarity3,
    gamma_i: float,
    gamma_j: float,
    this: gtsam.CustomFactor,
    values: gtsam.Values,
    jacobians: Optional[List[np.ndarray]],
) -> np.ndarray:
    """Equation (6) of KV-SLAM:
        r_{ij}^w = Log[ (Z_{ij}^w)^{-1} (S_i D(gamma_wi * beta_w))^{-1} (S_j D(gamma_wj * beta_w)) ]
    Variables:
        keys[0]: S_i (gtsam.Similarity3)
        keys[1]: S_j (gtsam.Similarity3)
        keys[2]: b_w = log(beta_w) (1D numpy Vector)
    """
    keys = this.keys()
    S_i = values.atSimilarity3(keys[0])
    S_j = values.atSimilarity3(keys[1])
    b_w = float(values.atVector(keys[2])[0])
    beta_w = math.exp(max(-5.0, min(5.0, b_w)))

    D_i = gtsam.Similarity3(_ROT_ID, _ZERO_3, gamma_i * beta_w)
    D_j = gtsam.Similarity3(_ROT_ID, _ZERO_3, gamma_j * beta_w)

    S_i_tilde = S_i.compose(D_i)
    S_j_tilde = S_j.compose(D_j)
    M = S_i_tilde.between(S_j_tilde)  # S_i_tilde^{-1} * S_j_tilde
    E = Z_inv.compose(M)
    r = np.asarray(gtsam.Similarity3.Logmap(E), dtype=np.float64)

    if jacobians is not None:
        J_r_inv = _sim3_inv_right_jacobian(r)
        Ad_Dj_inv = np.asarray(D_j.inverse().AdjointMap(), dtype=np.float64)
        Ad_Di_inv = np.asarray(D_i.inverse().AdjointMap(), dtype=np.float64)
        Ad_M_inv = np.asarray(M.inverse().AdjointMap(), dtype=np.float64)

        jacobians[0] = -J_r_inv @ (Ad_M_inv @ Ad_Di_inv)
        jacobians[1] = J_r_inv @ Ad_Dj_inv
        jacobians[2] = (J_r_inv @ (_E7 - Ad_M_inv @ _E7)).reshape(7, 1)

    return r


class Sim3FactorGraph:
    """Global Sim(3) pose graph with per-inference scale variable log(beta_w) in GTSAM (Sec. 3.6)."""

    def __init__(self, cfg: KVSLAMConfig):
        self.cfg = cfg
        self.graph = gtsam.NonlinearFactorGraph()
        self.values = gtsam.Values()
        self.kf_ids: List[int] = []
        self.next_inf_id: int = 0
        self._dirty: bool = False

        # Prebuild reusable noise models
        self.prior_pose_noise = gtsam.noiseModel.Isotropic.Sigma(7, cfg.prior_pose_sigma)
        self.prior_beta_noise = gtsam.noiseModel.Isotropic.Sigma(1, cfg.prior_beta_sigma)

        map_sigmas = np.array(
            [
                cfg.mapping_rot_sigma,
                cfg.mapping_rot_sigma,
                cfg.mapping_rot_sigma,
                cfg.mapping_trans_sigma,
                cfg.mapping_trans_sigma,
                cfg.mapping_trans_sigma,
                cfg.mapping_scale_sigma,
            ],
            dtype=np.float64,
        )
        loop_sigmas = np.array(
            [
                cfg.loop_rot_sigma,
                cfg.loop_rot_sigma,
                cfg.loop_rot_sigma,
                cfg.loop_trans_sigma,
                cfg.loop_trans_sigma,
                cfg.loop_trans_sigma,
                cfg.loop_scale_sigma,
            ],
            dtype=np.float64,
        )
        self.mapping_noise = gtsam.noiseModel.Robust.Create(
            gtsam.noiseModel.mEstimator.Huber.Create(cfg.huber_k),
            gtsam.noiseModel.Diagonal.Sigmas(map_sigmas),
        )
        self.loop_noise = gtsam.noiseModel.Robust.Create(
            gtsam.noiseModel.mEstimator.Huber.Create(cfg.huber_k),
            gtsam.noiseModel.Diagonal.Sigmas(loop_sigmas),
        )

    def _add_beta_node(self) -> int:
        inf_id = self.next_inf_id
        self.next_inf_id += 1
        bkey = _beta_key(inf_id)
        self.values.insert(bkey, np.array([0.0], dtype=np.float64))
        self.graph.push_back(gtsam.PriorFactorVector(bkey, np.array([0.0], dtype=np.float64), self.prior_beta_noise))
        return bkey

    def _add_relative_factor(
        self,
        kf_i: int,
        kf_j: int,
        bkey: int,
        T_GC_i: np.ndarray,
        T_GC_j: np.ndarray,
        gamma_i: float,
        gamma_j: float,
        is_loop: bool = False,
    ) -> None:
        # Z_{ij}^w = (T_{GC_i}^w)^{-1} T_{GC_j}^w in SE(3) (scale = 1)
        Z_se3 = Sim3Pose.from_se3(T_GC_i).inv().compose_se3(T_GC_j)
        Z_inv = sim3_pose_to_gtsam(Z_se3).inverse()
        noise = self.loop_noise if is_loop else self.mapping_noise
        cb = partial(_kv_slam_between_error, Z_inv, float(gamma_i), float(gamma_j))
        factor = gtsam.CustomFactor(noise, [_pose_key(kf_i), _pose_key(kf_j), bkey], cb)
        self.graph.push_back(factor)
        self._dirty = True

    def add_initial_keyframes(
        self,
        kf_ids: List[int],
        initial_poses: List[Sim3Pose],
        local_poses: np.ndarray,
    ) -> None:
        """Add the initial keyframes with a prior on S_0 and consecutive relative pose constraints (Suppl. Sec. A)."""
        for kid, pose in zip(kf_ids, initial_poses):
            self.kf_ids.append(kid)
            self.values.insert(_pose_key(kid), sim3_pose_to_gtsam(pose))

        # Prior constraining the first keyframe to its initial pose
        self.graph.push_back(
            gtsam.PriorFactorSimilarity3(
                _pose_key(kf_ids[0]),
                sim3_pose_to_gtsam(initial_poses[0]),
                self.prior_pose_noise,
            )
        )

        bkey = self._add_beta_node()
        for idx in range(len(kf_ids) - 1):
            self._add_relative_factor(
                kf_i=kf_ids[idx],
                kf_j=kf_ids[idx + 1],
                bkey=bkey,
                T_GC_i=local_poses[idx],
                T_GC_j=local_poses[idx + 1],
                gamma_i=1.0,
                gamma_j=1.0,
                is_loop=False,
            )

    def add_mapping_inference(
        self,
        new_kf_id: int,
        new_kf_init_pose: Sim3Pose,
        support_kf_ids: List[int],
        local_poses_support: np.ndarray,
        local_pose_new: np.ndarray,
        gammas_support: List[float],
        gamma_new: float = 1.0,
    ) -> None:
        """Add new keyframe node and Sim(3) factors to all selected historical support views (Sec. 3.6)."""
        self.kf_ids.append(new_kf_id)
        self.values.insert(_pose_key(new_kf_id), sim3_pose_to_gtsam(new_kf_init_pose))
        bkey = self._add_beta_node()

        for idx, sup_id in enumerate(support_kf_ids):
            self._add_relative_factor(
                kf_i=sup_id,
                kf_j=new_kf_id,
                bkey=bkey,
                T_GC_i=local_poses_support[idx],
                T_GC_j=local_pose_new,
                gamma_i=gammas_support[idx],
                gamma_j=gamma_new,
                is_loop=False,
            )

    def add_loop_closure(
        self,
        kf_i: int,
        kf_j: int,
        T_GC_i: np.ndarray,
        T_GC_j: np.ndarray,
        gamma_i: float,
        gamma_j: float,
    ) -> None:
        """Add verified loop closure factor between existing keyframes kf_i and kf_j (Sec. 3.6)."""
        bkey = self._add_beta_node()
        self._add_relative_factor(
            kf_i=kf_i,
            kf_j=kf_j,
            bkey=bkey,
            T_GC_i=T_GC_i,
            T_GC_j=T_GC_j,
            gamma_i=gamma_i,
            gamma_j=gamma_j,
            is_loop=True,
        )

    def has_pending_updates(self) -> bool:
        return self._dirty

    def optimize(self) -> Dict[int, Sim3Pose]:
        """Run Levenberg-Marquardt optimisation in GTSAM and return updated Sim(3) poses."""
        params = gtsam.LevenbergMarquardtParams()
        params.setMaxIterations(self.cfg.lm_max_iterations)
        params.setRelativeErrorTol(self.cfg.lm_rel_err_tol)
        params.setAbsoluteErrorTol(self.cfg.lm_abs_err_tol)

        optimizer = gtsam.LevenbergMarquardtOptimizer(self.graph, self.values, params)
        self.values = optimizer.optimize()
        self._dirty = False

        out: Dict[int, Sim3Pose] = {}
        for kid in self.kf_ids:
            out[kid] = gtsam_to_sim3_pose(self.values.atSimilarity3(_pose_key(kid)))
        return out
