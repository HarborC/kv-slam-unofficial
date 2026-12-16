import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class Sim3Pose:
    """Camera-to-world similarity transform S = (R, t, s) acting as S(p) = s * R @ p + t."""

    R: np.ndarray  # (3, 3) float64 SO(3)
    t: np.ndarray  # (3,) float64 camera centre in world frame
    s: float = 1.0  # positive scale factor

    @staticmethod
    def identity() -> "Sim3Pose":
        return Sim3Pose(R=np.eye(3, dtype=np.float64), t=np.zeros(3, dtype=np.float64), s=1.0)

    @staticmethod
    def from_se3(T: np.ndarray, s: float = 1.0) -> "Sim3Pose":
        T = np.asarray(T, dtype=np.float64)
        return Sim3Pose(R=T[:3, :3].copy(), t=T[:3, 3].copy(), s=float(s))

    def copy(self) -> "Sim3Pose":
        return Sim3Pose(R=self.R.copy(), t=self.t.copy(), s=float(self.s))

    def inv(self) -> "Sim3Pose":
        s_inv = 1.0 / self.s
        R_inv = self.R.T
        t_inv = -s_inv * (R_inv @ self.t)
        return Sim3Pose(R=R_inv, t=t_inv, s=s_inv)

    def compose(self, other: "Sim3Pose") -> "Sim3Pose":
        R = self.R @ other.R
        t = self.s * (self.R @ other.t) + self.t
        s = self.s * other.s
        return Sim3Pose(R=R, t=t, s=s)

    def compose_se3(self, T_se3: np.ndarray) -> "Sim3Pose":
        T = np.asarray(T_se3, dtype=np.float64)
        R = self.R @ T[:3, :3]
        t = self.s * (self.R @ T[:3, 3]) + self.t
        return Sim3Pose(R=R, t=t, s=self.s)

    def to_se3_matrix(self) -> np.ndarray:
        """Return 4x4 SE(3) camera-to-world pose [[R, t], [0, 1]]."""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.R
        T[:3, 3] = self.t
        return T

    def to_sim3_matrix(self) -> np.ndarray:
        """Return 4x4 homogeneous Sim(3) action matrix [[s*R, t], [0, 1]]."""
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = self.s * self.R
        M[:3, 3] = self.t
        return M


def umeyama_alignment(
    src: np.ndarray,
    tgt: np.ndarray,
    weights: Optional[np.ndarray] = None,
    with_scale: bool = True,
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Weighted Umeyama Sim(3) alignment finding (R, t, s) minimizing sum_i w_i ||s R src_i + t - tgt_i||^2.
    Args:
        src: (N, 3) source points
        tgt: (N, 3) target points
        weights: optional (N,) positive weights
    Returns:
        (R, t, s) or None if degenerate
    """
    src = np.asarray(src, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)
    n = src.shape[0]
    if n < 3 or src.shape != tgt.shape:
        return None

    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = np.clip(w, 0.0, None)
        w_sum = w.sum()
        if not np.isfinite(w_sum) or w_sum <= 1e-12:
            return None
        w = w / w_sum

    mean_src = (w[:, None] * src).sum(axis=0)
    mean_tgt = (w[:, None] * tgt).sum(axis=0)

    src_c = src - mean_src[None, :]
    tgt_c = tgt - mean_tgt[None, :]

    sigma_src = float((w * (src_c * src_c).sum(axis=1)).sum())
    if not np.isfinite(sigma_src) or sigma_src < 1e-12:
        return None

    # Covariance (3, 3): sum_i w_i tgt_c_i src_c_i^T
    cov = (tgt_c * w[:, None]).T @ src_c
    if not np.isfinite(cov).all():
        return None

    U, d, Vt = np.linalg.svd(cov)
    if np.count_nonzero(d > 1e-10 * max(1.0, d[0])) < 2:
        return None

    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        S[2, 2] = -1.0

    R = U @ S @ Vt
    if with_scale:
        s = float(np.sum(d * np.diag(S)) / sigma_src)
        if not np.isfinite(s) or s <= 1e-8:
            return None
    else:
        s = 1.0

    t = mean_tgt - s * (R @ mean_src)
    if not (np.isfinite(R).all() and np.isfinite(t).all()):
        return None
    return R, t, s


def are_centers_nearly_collinear(centers: np.ndarray, ratio_thresh: float = 0.08) -> bool:
    """Check if (M, 3) camera centres are nearly collinear via SVD ratio sigma_2 / sigma_1."""
    if centers.shape[0] < 3:
        return True
    centered = centers - centers.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(centered, compute_uv=False)
    if sv[0] < 1e-5:
        return True
    return bool((sv[1] / sv[0]) < ratio_thresh)


def estimate_local_to_world_sim3(
    local_poses: np.ndarray,
    global_poses: List[Sim3Pose],
    ref_scale: float,
    collinear_ratio_thresh: float = 0.08,
) -> Sim3Pose:
    """Sim(3) from a local inference frame G to the world, using its M keyframes (Sec. 3.2).

    Umeyama on the camera centres is ill-conditioned for short, straight or rotation-only
    windows. The rotation is therefore taken from the camera orientations, and the scale from
    the centres only if it stays within a factor of two of `ref_scale`, the scale implied by
    the stored and new depths. The plain centre-based fit is used when the centres are well
    spread and the two solutions agree.

    Args:
        local_poses: (M, 4, 4) camera-to-G poses
        global_poses: M keyframe poses in the world
        ref_scale: scale of G in the world according to the depth ratios
    """
    M = len(global_poses)
    if not (np.isfinite(ref_scale) and ref_scale > 1e-6):
        ref_scale = float(np.median([g.s for g in global_poses]))
    if M == 1:
        T = global_poses[0].compose(Sim3Pose.from_se3(local_poses[0]).inv())
        T.s = float(ref_scale)
        T.t = global_poses[0].t - T.s * (T.R @ local_poses[0, :3, 3].astype(np.float64))
        return T

    c_local = np.asarray(local_poses[:M, :3, 3], dtype=np.float64)
    c_world = np.stack([g.t for g in global_poses], axis=0).astype(np.float64)

    # Rotation: orthogonal Procrustes over the camera orientations
    M_rot = np.zeros((3, 3), dtype=np.float64)
    for i in range(M):
        M_rot += global_poses[i].R @ local_poses[i, :3, :3].astype(np.float64).T
    U, _, Vt = np.linalg.svd(M_rot)
    D = np.eye(3, dtype=np.float64)
    if np.linalg.det(U @ Vt) < 0.0:
        D[2, 2] = -1.0
    R = U @ D @ Vt

    # Scale and translation: least squares on the centres for this rotation
    mean_l, mean_w = c_local.mean(axis=0), c_world.mean(axis=0)
    dl, dw = c_local - mean_l[None, :], c_world - mean_w[None, :]
    var_l = float(np.sum(dl**2))
    rms_l = math.sqrt(var_l / M)
    s = float(ref_scale)
    if rms_l > 0.03:
        s_centres = float(np.sum(dw * (dl @ R.T)) / var_l)
        if np.isfinite(s_centres) and 0.5 * ref_scale <= s_centres <= 2.0 * ref_scale:
            s = s_centres
    t = mean_w - s * (R @ mean_l)

    if (
        M >= 3
        and rms_l > 0.15
        and not are_centers_nearly_collinear(c_local, collinear_ratio_thresh)
        and not are_centers_nearly_collinear(c_world, collinear_ratio_thresh)
    ):
        res = umeyama_alignment(c_local, c_world, with_scale=True)
        if res is not None:
            R_u, t_u, s_u = res
            cos_diff = np.clip((np.trace(R_u.T @ R) - 1.0) * 0.5, -1.0, 1.0)
            if math.degrees(math.acos(cos_diff)) < 3.0 and 0.85 * s <= s_u <= 1.15 * s:
                return Sim3Pose(R=R_u, t=t_u, s=s_u)
    return Sim3Pose(R=R, t=t, s=s)


@torch.inference_mode()
def weighted_median_gpu(values: torch.Tensor, weights: torch.Tensor) -> float:
    """Compute weighted median of 1D positive GPU tensors."""
    if values.numel() == 0:
        return 1.0
    valid = torch.isfinite(values) & torch.isfinite(weights) & (values > 0.0) & (weights > 0.0)
    vals = values[valid]
    wts = weights[valid]
    if vals.numel() == 0:
        return 1.0
    if vals.numel() == 1:
        return float(vals[0].item())

    sorted_vals, order = torch.sort(vals)
    sorted_wts = wts[order]
    cdf = torch.cumsum(sorted_wts, dim=0)
    total = cdf[-1]
    if total <= 0:
        return float(sorted_vals[sorted_vals.numel() // 2].item())
    half = 0.5 * total
    idx = int(torch.searchsorted(cdf, half).clamp(0, sorted_vals.numel() - 1).item())
    return float(sorted_vals[idx].item())


@torch.inference_mode()
def compute_depth_scale_ratio(
    P_stored: torch.Tensor,
    w_stored: torch.Tensor,
    P_new: torch.Tensor,
    w_new: torch.Tensor,
    tau_conf: float = 0.10,
) -> float:
    """Compute gamma_{wi} = weighted median of (P_stored.z / P_new.z) with weights sqrt(w_stored * w_new)."""
    z_s = P_stored[..., 2].float()
    z_n = P_new[..., 2].float()
    w_s = w_stored.float()
    w_n = w_new.float()

    mask = (
        torch.isfinite(z_s)
        & torch.isfinite(z_n)
        & (z_s > 1e-4)
        & (z_n > 1e-4)
        & torch.isfinite(w_s)
        & torch.isfinite(w_n)
        & (w_s >= tau_conf)
        & (w_n >= tau_conf)
    )
    if mask.sum() < 16:
        # Relax confidence threshold if too few confident pixels
        mask = torch.isfinite(z_s) & torch.isfinite(z_n) & (z_s > 1e-4) & (z_n > 1e-4) & (w_s > 0.0) & (w_n > 0.0)
    if mask.sum() == 0:
        return 1.0

    ratios = z_s[mask] / z_n[mask]
    weights = torch.sqrt(w_s[mask] * w_n[mask])
    return weighted_median_gpu(ratios, weights)


@torch.inference_mode()
def fuse_pointmap_in_place(
    P_stored: torch.Tensor,
    W_acc: torch.Tensor,
    N_obs: torch.Tensor,
    w_mean: torch.Tensor,
    P_new: torch.Tensor,
    w_new: torch.Tensor,
    scale_s: float,
    depth_rel_thresh: float = 0.20,
    ray_angle_deg: float = 5.0,
) -> None:
    """Fuse newly predicted pointmap into stored pointmap (Sec. 3.5 Eq. 5 & Suppl. B.2)."""
    cos_thresh = math.cos(math.radians(ray_angle_deg))
    P_scaled = P_new.float() * float(scale_s)
    w_n = w_new.float()

    z_s = P_stored[..., 2]
    z_n = P_scaled[..., 2]

    ray_s = F.normalize(P_stored, dim=-1, eps=1e-8)
    ray_n = F.normalize(P_scaled, dim=-1, eps=1e-8)
    cos_ang = (ray_s * ray_n).sum(dim=-1)

    agree = (
        torch.isfinite(P_stored).all(dim=-1)
        & torch.isfinite(P_scaled).all(dim=-1)
        & torch.isfinite(w_n)
        & (z_s > 1e-4)
        & (z_n > 1e-4)
        & (w_n > 0.0)
        & ((z_n - z_s).abs() <= depth_rel_thresh * z_s)
        & (cos_ang >= cos_thresh)
    )

    if agree.any():
        W_old = W_acc[agree]
        w_cur = w_n[agree]
        W_new = W_old + w_cur
        P_stored[agree] = (
            W_old.unsqueeze(-1) * P_stored[agree] + w_cur.unsqueeze(-1) * P_scaled[agree]
        ) / W_new.unsqueeze(-1)
        W_acc[agree] = W_new
        N_obs[agree] += 1
        w_mean[agree] = W_new / N_obs[agree].float()


def transform_pointmaps_sim3_batch(
    P_sources: torch.Tensor,
    rel_sim3_list: List[Sim3Pose],
) -> torch.Tensor:
    """Transform M source camera-frame pointmaps (M, H, W, 3) into target camera frame via Sim(3)."""
    device = P_sources.device
    sR = torch.tensor(
        np.stack([T.s * T.R for T in rel_sim3_list], axis=0),
        device=device,
        dtype=torch.float32,
    )  # (M, 3, 3)
    t = torch.tensor(
        np.stack([T.t for T in rel_sim3_list], axis=0),
        device=device,
        dtype=torch.float32,
    )  # (M, 3)
    # P_out[m, h, w] = P_sources[m, h, w] @ sR[m].T + t[m]
    return torch.einsum("mhwj,mij->mhwi", P_sources.float(), sR) + t[:, None, None, :]
