from dataclasses import dataclass
from typing import Dict, List, Optional, Set

import numpy as np
import torch

from .geometry import Sim3Pose


@dataclass
class Keyframe:
    kf_id: int  # 0, 1, 2, ... sequential global keyframe ID
    frame_idx: int  # input video frame index
    timestamp: float
    pose: Sim3Pose  # S_i in Sim(3), camera-to-world
    pointmap: torch.Tensor  # (H, W, 3) float32 camera-frame stored pointmap P_i
    weight_acc: torch.Tensor  # (H, W) float32 accumulated confidence weight W_i
    obs_count: torch.Tensor  # (H, W) int32 number of accepted observations per pixel
    conf: torch.Tensor  # (H, W) float32 mean confidence w_i = W_i / N_i
    enc_tokens: torch.Tensor  # (1, 1, hw_patch, 1024) bfloat16 cached DINOv2 tokens
    rgb_uint8: Optional[np.ndarray] = None  # (H, W, 3) resized RGB uint8 for point cloud export

    def move_heavy_to_cpu(self) -> None:
        """Move tokens and pointmap of an inactive keyframe to CPU memory."""
        if self.enc_tokens.is_cuda:
            self.enc_tokens = self.enc_tokens.to("cpu")
        if self.pointmap.is_cuda:
            self.pointmap = self.pointmap.to("cpu")
            self.weight_acc = self.weight_acc.to("cpu")
            self.obs_count = self.obs_count.to("cpu")
            self.conf = self.conf.to("cpu")

    def ensure_on_device(self, device: torch.device) -> None:
        if self.pointmap.device != device:
            self.pointmap = self.pointmap.to(device, non_blocking=True)
            self.weight_acc = self.weight_acc.to(device, non_blocking=True)
            self.obs_count = self.obs_count.to(device, non_blocking=True)
            self.conf = self.conf.to(device, non_blocking=True)


class GlobalKeyframeMap:
    """Persistent global keyframe map storing keyframes, connectivity, and spatial search."""

    def __init__(self, device: torch.device, keep_tokens_on_gpu: bool = False):
        self.device = device
        self.keep_tokens_on_gpu = keep_tokens_on_gpu
        self.keyframes: List[Keyframe] = []
        self.adjacency: Dict[int, Set[int]] = {}  # kf_id -> set of connected kf_ids in factor graph

    def __len__(self) -> int:
        return len(self.keyframes)

    def __getitem__(self, kf_id: int) -> Keyframe:
        return self.keyframes[kf_id]

    def add_keyframe(self, kf: Keyframe) -> int:
        assert kf.kf_id == len(self.keyframes)
        self.keyframes.append(kf)
        self.adjacency[kf.kf_id] = set()
        return kf.kf_id

    def add_edge(self, i: int, j: int) -> None:
        self.adjacency.setdefault(i, set()).add(j)
        self.adjacency.setdefault(j, set()).add(i)

    def get_connected(self, i: int) -> Set[int]:
        return self.adjacency.get(i, set())

    def recent_keyframe_ids(self, k: int) -> List[int]:
        """Return up to k most recently committed keyframe IDs (newest first)."""
        n = len(self.keyframes)
        start = max(0, n - k)
        return list(range(n - 1, start - 1, -1))

    def spatial_search_ids(self, query_center: np.ndarray, radius: float) -> List[int]:
        """Return keyframe IDs whose world camera centres are within `radius` of `query_center`,
        sorted by ascending distance."""
        if not self.keyframes:
            return []
        centers = np.stack([kf.pose.t for kf in self.keyframes], axis=0)  # (N, 3)
        dists = np.linalg.norm(centers - query_center[None, :], axis=1)
        within = np.nonzero(dists <= radius)[0]
        if within.size == 0:
            return []
        order = within[np.argsort(dists[within])]
        return [int(i) for i in order.tolist()]

    def build_candidate_pool(
        self,
        active_ids: List[int],
        query_center: np.ndarray,
        k_budget: int,
        r_sp: float,
        n_pool: int,
    ) -> List[int]:
        """Form bounded candidate pool P_t subseteq A U R_t U S_t (active, recent, spatially close; Sec. 3.3)."""
        pool: List[int] = []
        seen: Set[int] = set()

        def _add_many(ids: List[int]) -> bool:
            for kid in ids:
                if kid not in seen:
                    seen.add(kid)
                    pool.append(kid)
                    if len(pool) >= n_pool:
                        return True
            return False

        if _add_many(active_ids):
            return pool
        if _add_many(self.recent_keyframe_ids(k_budget)):
            return pool
        _add_many(self.spatial_search_ids(query_center, r_sp))
        return pool

    def offload_inactive(self, keep_ids: Set[int]) -> None:
        if self.keep_tokens_on_gpu:
            return
        for kf in self.keyframes:
            if kf.kf_id not in keep_ids and kf.enc_tokens.is_cuda:
                kf.move_heavy_to_cpu()
