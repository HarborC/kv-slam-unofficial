from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .image_utils import scharr_img_gradient

try:
    from . import _iter_proj_cuda

    HAS_CUDA_ITER_PROJ = True
except ImportError:
    _iter_proj_cuda = None
    HAS_CUDA_ITER_PROJ = False


@dataclass
class MatchBatchResult:
    p_matched: torch.Tensor  # (M,) fraction of confident source pixels with valid matches
    q_reached: torch.Tensor  # (M,) fraction of target pixels reached by valid matches
    a_conf: torch.Tensor  # (M, H*W) highest positive confidence w_i reaching each target pixel u (0 if unmatched)
    joint_coverage: float  # c_t(B)
    best_pair: float  # b_t(B) = max_i min(p_i, q_i)
    best_idx: int  # argmax_i min(p_i, q_i)


def precompute_target_rays_and_grad(P_target: torch.Tensor) -> torch.Tensor:
    """Precompute target ray image + Scharr gradients for iter_proj.
    Args:
        P_target: (H, W, 3) float32 CUDA tensor
    Returns:
        rays_with_grad: (1, H, W, 9) contiguous float32 CUDA tensor
    """
    rays = F.normalize(P_target.float(), dim=-1, eps=1e-8)  # (H, W, 3)
    rays_bchw = rays.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    gx, gy = scharr_img_gradient(rays_bchw)
    rays_with_grad = torch.cat((rays_bchw, gx, gy), dim=1)  # (1, 9, H, W)
    return rays_with_grad.permute(0, 2, 3, 1).contiguous()  # (1, H, W, 9)


def _iter_proj_pytorch_fallback(
    rays_img: torch.Tensor,
    pts_3d_norm: torch.Tensor,
    p_init: torch.Tensor,
    max_iter: int,
    lambda_init: float,
    cost_thresh: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """PyTorch version of the iter_proj CUDA kernel (slower, same result)."""
    B, N, _ = pts_3d_norm.shape
    _, H, W, _ = rays_img.shape
    device = rays_img.device

    u = p_init[..., 0].clamp(1.0, float(W - 2))
    v = p_init[..., 1].clamp(1.0, float(H - 2))
    lam = torch.full((B, N), lambda_init, device=device, dtype=torch.float32)
    conv = torch.zeros((B, N), device=device, dtype=torch.bool)

    b_idx = (
        torch.zeros((B, N), device=device, dtype=torch.long)
        if rays_img.size(0) == 1
        else (torch.arange(B, device=device).unsqueeze(1).expand(B, N))
    )

    def sample(uu, vv):
        u11 = torch.floor(uu).long()
        v11 = torch.floor(vv).long()
        du = (uu - u11.float()).unsqueeze(-1)
        dv = (vv - v11.float()).unsqueeze(-1)
        w11 = du * dv
        w12 = (1.0 - du) * dv
        w21 = du * (1.0 - dv)
        w22 = (1.0 - du) * (1.0 - dv)
        val = (
            w11 * rays_img[b_idx, v11 + 1, u11 + 1]
            + w12 * rays_img[b_idx, v11 + 1, u11]
            + w21 * rays_img[b_idx, v11, u11 + 1]
            + w22 * rays_img[b_idx, v11, u11]
        )
        return val

    for _ in range(max_iter):
        val = sample(u, v)
        r = F.normalize(val[..., :3], dim=-1, eps=1e-8)
        gx = val[..., 3:6]
        gy = val[..., 6:9]
        err = r - pts_3d_norm
        cost = (err * err).sum(dim=-1)

        A00 = (gx * gx).sum(dim=-1) + lam
        A01 = (gx * gy).sum(dim=-1)
        A11 = (gy * gy).sum(dim=-1) + lam
        b0 = -(err * gx).sum(dim=-1)
        b1 = -(err * gy).sum(dim=-1)
        det = A00 * A11 - A01 * A01
        safe_det = torch.where(det.abs() > 1e-12, det, torch.ones_like(det))
        delta_u = (A11 * b0 - A01 * b1) / safe_det
        delta_v = (-A01 * b0 + A00 * b1) / safe_det

        u_new = (u + delta_u).clamp(1.0, float(W - 2))
        v_new = (v + delta_v).clamp(1.0, float(H - 2))
        val_new = sample(u_new, v_new)
        r_new = F.normalize(val_new[..., :3], dim=-1, eps=1e-8)
        err_new = r_new - pts_3d_norm
        new_cost = (err_new * err_new).sum(dim=-1)

        accept = (new_cost < cost) & (det.abs() > 1e-12)
        u = torch.where(accept, u_new, u)
        v = torch.where(accept, v_new, v)
        lam = torch.where(accept, lam * 0.1, lam * 10.0)
        conv = torch.where(accept, new_cost < cost_thresh, cost < cost_thresh)

    valid_z = torch.isfinite(pts_3d_norm).all(dim=-1) & (pts_3d_norm[..., 2] > 0.0)
    conv = conv & valid_z
    p_new = torch.stack((u, v), dim=-1)
    return p_new, conv


class PointmapMatcher:
    """Batched iterative projective pointmap matching as in MASt3R-SLAM."""

    def __init__(
        self,
        max_iter: int = 10,
        lambda_init: float = 1e-8,
        convergence_thresh: float = 1e-6,
        dist_thresh: float = 0.1,
        tau_conf: float = 0.10,
    ):
        self.max_iter = max_iter
        self.lambda_init = lambda_init
        self.convergence_thresh = convergence_thresh
        self.dist_thresh = dist_thresh
        self.tau_conf = tau_conf
        self._p_init_cache: dict[tuple[int, int, str], torch.Tensor] = {}

    def _get_identity_p_init(self, M: int, H: int, W: int, device: torch.device) -> torch.Tensor:
        key = (H, W, str(device))
        base = self._p_init_cache.get(key)
        if base is None:
            lin = torch.arange(H * W, device=device)
            u = (lin % W).float()
            v = (lin // W).float()
            base = torch.stack((u, v), dim=-1).unsqueeze(0).contiguous()  # (1, H*W, 2)
            self._p_init_cache[key] = base
        return base.expand(M, -1, -1).contiguous()

    @torch.inference_mode()
    def match_sources_to_target(
        self,
        P_target: torch.Tensor,
        P_sources_in_target: torch.Tensor,
        W_sources: torch.Tensor,
        rays_with_grad: Optional[torch.Tensor] = None,
    ) -> MatchBatchResult:
        """Match M source pointmaps (already transformed into target camera frame) to P_target.

        Args:
            P_target: (H, W, 3) float32 CUDA tensor
            P_sources_in_target: (M, H, W, 3) float32 CUDA tensor
            W_sources: (M, H, W) float32 CUDA tensor (source keyframe confidences)
            rays_with_grad: optional precomputed (1, H, W, 9) tensor for P_target
        """
        M, H, W, _ = P_sources_in_target.shape
        device = P_target.device
        num_pts = H * W

        if M == 0:
            return MatchBatchResult(
                p_matched=torch.zeros((0,), device=device),
                q_reached=torch.zeros((0,), device=device),
                a_conf=torch.zeros((0, num_pts), device=device),
                joint_coverage=0.0,
                best_pair=0.0,
                best_idx=-1,
            )

        if rays_with_grad is None:
            rays_with_grad = precompute_target_rays_and_grad(P_target)

        pts_flat = P_sources_in_target.reshape(M, num_pts, 3).float().contiguous()
        pts_norm = F.normalize(pts_flat, dim=-1, eps=1e-8).contiguous()
        p_init = self._get_identity_p_init(M, H, W, device)

        if HAS_CUDA_ITER_PROJ and P_target.is_cuda:
            p1, converged = _iter_proj_cuda.iter_proj(
                rays_with_grad,
                pts_norm,
                p_init,
                self.max_iter,
                self.lambda_init,
                self.convergence_thresh,
            )
        else:
            p1, converged = _iter_proj_pytorch_fallback(
                rays_with_grad,
                pts_norm,
                p_init,
                self.max_iter,
                self.lambda_init,
                self.convergence_thresh,
            )

        p1_long = p1.long()
        u_idx = p1_long[..., 0].clamp_(0, W - 1)
        v_idx = p1_long[..., 1].clamp_(0, H - 1)
        lin_idx = u_idx + W * v_idx  # (M, H*W)

        P_target_flat = P_target.reshape(num_pts, 3)
        matched_target_pts = P_target_flat[lin_idx]  # (M, H*W, 3)
        dists = torch.linalg.norm(matched_target_pts - pts_flat, dim=-1)  # (M, H*W)

        valid_dist = dists < self.dist_thresh

        w_flat = W_sources.reshape(M, num_pts).float()
        conf_mask = torch.isfinite(w_flat) & (w_flat >= self.tau_conf) & torch.isfinite(pts_flat).all(dim=-1)
        valid_match = conf_mask & converged & valid_dist & (pts_flat[..., 2] > 0.0)

        conf_counts = conf_mask.sum(dim=1).float().clamp(min=1.0)
        p_matched = valid_match.sum(dim=1).float() / conf_counts  # (M,)

        # Scatter highest positive confidence reaching each target pixel u
        w_valid = torch.where(valid_match, w_flat, torch.zeros_like(w_flat))
        a_conf = torch.zeros((M, num_pts), device=device, dtype=torch.float32)
        a_conf.scatter_reduce_(1, lin_idx, w_valid, reduce="amax", include_self=True)

        reached = a_conf > 0.0  # (M, H*W)
        q_reached = reached.float().mean(dim=1)  # (M,)

        coverage = reached.any(dim=0).float().mean()
        best_val, best_idx = torch.minimum(p_matched, q_reached).max(dim=0)
        coverage, best_val, best_idx = torch.stack((coverage, best_val, best_idx.float())).tolist()

        return MatchBatchResult(
            p_matched=p_matched,
            q_reached=q_reached,
            a_conf=a_conf,
            joint_coverage=coverage,
            best_pair=best_val,
            best_idx=int(best_idx),
        )
